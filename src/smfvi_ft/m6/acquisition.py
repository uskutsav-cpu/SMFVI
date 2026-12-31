"""Local, checksum-pinned public downloads, strictly subsequent to the Git lock."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import subprocess
from urllib.parse import urlparse

from .common import CLINICAL, LOCK, PROVENANCE, ROOT, check, dump, sha
from .lock import require_commit


def utc():
    return datetime.now(timezone.utc).isoformat()


class Archive:
    """Every clinical cache read, including a replay, requires the signed discovery tree."""

    def __init__(self, commit):
        self.doc = require_commit(commit)
        self.commit = commit
        self.lock_sha = sha(LOCK)
        committed = subprocess.check_output(["git", "show", "-s", "--format=%cI", commit],
                                            cwd=ROOT, text=True).strip()
        frozen = datetime.fromisoformat(self.doc["frozen_utc"])
        self.boundary = max(datetime.fromisoformat(committed), frozen)
        CLINICAL.mkdir(parents=True, exist_ok=True)
        self.index = CLINICAL / "downloads.json"
        self.book = dict(lock_commit=commit, lock_file_sha256=self.lock_sha,
                         lock_sha256=self.doc["sha256"], locked_utc=self.doc["frozen_utc"],
                         downloads={}, unsuccessful_requests=[])
        if self.index.exists():
            book = json.loads(self.index.read_text())
            check(all(book[k] == self.book[k] for k in ("lock_commit", "lock_file_sha256", "lock_sha256")),
                  "cache was populated under a different signature lock")
            self.book = book
        self.expected = {}
        if PROVENANCE.exists():
            published = json.loads(PROVENANCE.read_text())
            check(all(published[k] == self.book[k] for k in
                      ("lock_file_sha256", "lock_sha256", "lock_commit", "locked_utc")), "wrong provenance")
            self.expected = published["downloads"]

    def get(self, name, url, *, optional=False, minimum=100, compressed=None):
        check(sha(LOCK) == self.lock_sha, "lock changed before download")
        check(name == Path(name).name and urlparse(url).scheme == "https", "public HTTPS only")
        target = CLINICAL / name
        if self.expected:
            check(name in self.expected and self.expected[name]["url"] == url, "URL changed since release")
        if target.exists():
            entry = self.book["downloads"].get(name) or self.expected.get(name)
            check(entry and entry["url"] == url and entry["sha256"] == sha(target), f"cache mismatch {name}")
            check(datetime.fromisoformat(entry["started_utc"]) > self.boundary, "pre-lock cache")
            if name in self.expected:
                check(sha(target) == self.expected[name]["sha256"], f"release mismatch {name}")
            if name not in self.book["downloads"]:
                self.book["downloads"][name] = entry
                dump(self.index, self.book)
            return target
        temp = target.with_name(name + f".{os.getpid()}.part")
        started = utc()
        check(datetime.fromisoformat(started) > self.boundary, "invalid lock timestamp")
        try:
            req = ["curl", "-q", "--http1.1", "-fLsS", "--proto", "=https", "--proto-redir", "=https",
                   "--connect-timeout", "25", "--max-time", "600", "--retry", "2",
                   "--user-agent", "SMFVI-M6/1.0", "--output", str(temp),
                   "--write-out", "%{http_code}\\n%{url_effective}", url]
            # GDC occasionally resets a transfer. Log every failed attempt and
            # retry the exact same public URL. Never accept a partial table.
            for attempt in range(6):
                run = subprocess.run(req, capture_output=True, text=True)
                code, _, effective = run.stdout.partition("\n")
                if run.returncode not in (18, 28, 35, 52, 55, 56, 92) or attempt == 5:
                    break
                self.book["unsuccessful_requests"].append(dict(url=url, started_utc=started,
                                                              http_code=code, reason=f"curl exit {run.returncode}"))
                dump(self.index, self.book)
                temp.unlink(missing_ok=True)
                started = utc()
            problem = ""
            if run.returncode:
                problem = f"curl exit {run.returncode}"
            elif temp.stat().st_size < minimum:
                problem = "short response"
            else:
                with temp.open("rb") as f:
                    head = f.read(512).lstrip().lower()
                if head.startswith((b"<!doctype html", b"<html", b"<?xml")):
                    problem = "markup response"
                validate_gzip = name.endswith(".gz") if compressed is None else compressed
                if validate_gzip:
                    try:
                        with gzip.open(temp, "rb") as stream:
                            while stream.read(1 << 20):
                                pass
                    except (OSError, EOFError):
                        problem = "invalid gzip stream"
            if problem:
                self.book["unsuccessful_requests"].append(dict(url=url, started_utc=started,
                                                              http_code=code, reason=problem))
                dump(self.index, self.book)
                if optional:
                    return None
                raise RuntimeError(f"{url} HTTP {code} {problem}")
            digest = sha(temp)
            if name in self.expected:
                check(digest == self.expected[name]["sha256"], f"source changed since release {name}")
            entry = dict(url=url, resolved_url=effective, started_utc=started, finished_utc=utc(),
                         http_code=int(code), bytes=temp.stat().st_size, sha256=digest)
            self.book["downloads"][name] = entry
            dump(self.index, self.book)
            temp.replace(target)
            return target
        finally:
            temp.unlink(missing_ok=True)

    def first(self, candidates, **kwargs):
        for name, url in candidates:
            path = self.get(name, url, optional=True, **kwargs)
            if path is not None:
                return path
        return None

    def verify(self):
        require_commit(self.commit)
        if self.expected:
            check(set(self.book["downloads"]) == set(self.expected), "incomplete pinned archive")
        for name, rec in self.book["downloads"].items():
            check(Path(name).name == name and urlparse(rec["url"]).scheme == "https", "unrecognized input")
            local = CLINICAL/name
            check(local.stat().st_size == rec["bytes"] > 0 and rec["http_code"] == 200 and
                  sha(local) == rec["sha256"], f"stale download {name}")
            if self.expected:
                check(all(self.expected[name][k] == rec[k] for k in ("sha256", "url", "bytes")),
                      f"release archive mismatch {name}")
            check(datetime.fromisoformat(rec["finished_utc"]) >= datetime.fromisoformat(rec["started_utc"])
                  > self.boundary, "pre-lock file detected")
        return self.book
