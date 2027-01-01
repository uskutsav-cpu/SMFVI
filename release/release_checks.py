#!/usr/bin/env python3
"""Verify the submitted readouts, record dependencies of each Lean result and replay the hashes.

This reads tracked evidence only. The separate pytest and wheel checks run the
numerical code. Use --write only after reproducing all release measurements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MANIFESTS = {
    "m4a/frozen.sha256": 198,
    "m5/SHA256SUMS": 27,
    "m5b/SHA256SUMS": 10,
    "m6/SHA256SUMS": 89,
}
LEAN = {"GaugeIdentifiability": 22, "IdentifiabilityResolution": 21}
ARCHIVE = "m4b_atlas_scaling_stats.json"
AUDIT = RES / "release_audit.json"


def sha(path):
    hasher = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def expect(test, explanation):
    if not test:
        raise ValueError(explanation)


def manifests():
    result = {}
    for name, count in MANIFESTS.items():
        path = RES / name
        lines = path.read_text().splitlines()
        expect(len(lines) == count, name)
        seen = set()
        for line in lines:
            digest, target = line.split(maxsplit=1)
            target = target.removeprefix("*")
            file = (ROOT / target).resolve()
            expect(
                file.is_relative_to(ROOT) and file not in seen and file.is_file(),
                target,
            )
            expect(sha(file) == digest, f"Digest mismatch in {name} for {target}")
            seen.add(file)
        result[name] = {"files": len(seen), "sha256": sha(path)}
    return result


def lean_audit():
    def command(*args):
        return subprocess.run(
            ["lean", *args],
            text=True,
            cwd=ROOT,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ).stdout

    version = command("--version")
    expect("version 4.15.0," in version, version)
    result = {"lean": "4.15.0", "warnings": 0, "sources": {}}
    for name, count in LEAN.items():
        file = ROOT / "formal" / (name + ".lean")
        decl = re.findall(r"^#print axioms (\S+)", file.read_text(), re.MULTILINE)
        out = command("-DwarningAsError=true", str(file))
        expect(not re.search("warning:|error:|sorryAx", out), out)
        items = {}
        for theorem, dependencies in re.findall(
            r"^'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]+)\])",
            out,
            re.MULTILINE,
        ):
            items[theorem] = sorted(
                x.strip() for x in dependencies.split(",") if x.strip()
            )
            expect(
                set(items[theorem]) <= {"propext", "Quot.sound", "Classical.choice"},
                theorem,
            )
        expect(
            len(items) == len(decl) == count
            and [k.split(".")[-1] for k in items] == [t.split(".")[-1] for t in decl],
            name,
        )
        result["sources"][file.name] = {"sha256": sha(file), "declarations": items}
    result["count"] = sum(len(v["declarations"]) for v in result["sources"].values())
    return result


def load(name):
    return json.loads((RES / name).read_text())


def check_rss(row):
    # All archived release measurements were made on Darwin. Do not infer
    # the units from the machine used to verify the archive.
    high = max(row.get("ru_maxrss_self", 0), row["ru_maxrss_wait4"])
    expect(row["peak_rss_gib"] == high / 2**30 and high > 0, "Darwin byte conversion")
    expect(
        row["parallel_contention_detected"]
        == (row["active_python_procs"] > 0 or row["loadavg_1m"] >= 8),
        "Load flag",
    )


def summarize(trials):
    classes = {"preflight": "G", "host_pressure": "P", "watchdog": "T"}
    counts = Counter()
    for t in trials:
        if t["status"] == "completed":
            counts["completed"] += 1
        else:
            expect(
                t["status"] in {"oom_guard", "timeout"} and t["reason"],
                "Unresolved cell",
            )
            expect((t["status"] == "timeout") == (t["guard"] == "watchdog"), "Timeout")
            counts[classes[t["guard"]]] += 1
    return {
        "outcomes": dict(counts),
        "flagged": sum(t["parallel_contention_detected"] for t in trials),
    }


def retime():
    pilot = load("m4b_gf_replay.json")
    prior = load(ARCHIVE)
    repeat = load("m4b_retime/" + ARCHIVE)
    replay = repeat["replay"]
    expect(
        pilot["rss_unit"] == prior["rss_unit"] == repeat["rss_unit"] == "bytes",
        "RSS units",
    )
    expect(
        repeat["hardware"]["platform"] == prior["hardware"]["platform"] == "darwin",
        "OS",
    )
    expect(repeat["hardware"]["cores"] == prior["hardware"]["cores"] == 8, "CPU count")
    expect(replay["protocol"]["reference_sha256"] == sha(RES / ARCHIVE), "M4b history")
    expect(
        replay["protocol"]["retime"] and replay["protocol"]["idle_seconds"] == 10,
        "Replay",
    )
    expect(
        replay["worker_sha256"]
        == pilot["worker_sha256"]
        == sha(ROOT / "m4b_atlas_worker.py"),
        "Worker was changed",
    )
    trials = repeat["trials"]
    attempts = replay["excluded_attempts"]
    all_selected = [*trials, replay["oracle"]]
    expect(
        len(trials) == 24
        and [(t["n"], t["method"]) for t in trials]
        == [(t["n"], t["method"]) for t in prior["trials"]],
        "Matrix shape",
    )
    for t in all_selected:
        expect(not t["parallel_contention_detected"], "Contested selection")
        if t["status"] == "completed":
            expect(
                t["threads"] == t["interop_threads"] == 1 and t["exit_code"] == 0,
                f"Thread count or process exit of {t['method']}",
            )
    for t in all_selected + attempts:
        expect(
            t["quiet_samples"] == 10 and t["max_prelaunch_cpu_percent"] <= 30,
            "Prelaunch quiet period",
        )
    for t in attempts:
        expect(
            t["parallel_contention_detected"] or t["status"] != "completed",
            "An unflagged completed observation was replaced",
        )
    # Every attempt has a unique launch and finish. Only permit rounding at
    # the microsecond boundary when checking for concurrent workers.
    timeline = sorted(
        (
            datetime.fromisoformat(t["launched_utc"]).timestamp(),
            t["process_wall_clock_sec"],
        )
        for t in all_selected + attempts
    )
    for (start, wall), (next_start, _) in itertools.pairwise(timeline):
        expect(next_start >= start + wall - 1e-5, "Concurrent workers")
    historical = [
        *prior["trials"],
        *pilot["trials"],
        *load("m4b_host_stops.json")["trials"],
        *pilot["external_trials_before_restart"],
    ]
    for t in all_selected + attempts + historical:
        check_rss(t)
    expect(repeat["hsic"] == prior["hsic"], "Exact-HSIC oracle mismatch")
    checks = (
        "input_sha256",
        "nnz",
        "embedding_shape",
        "embedding_sha256",
        "training",
        "hyperparams",
        "c1",
        "delta_id",
        "ph",
        "c2nl_rows",
        "c2nl_max_abs_error",
        "max_abs_technical_effect",
    )
    gf = []
    for n in repeat["sizes"]:
        old, first, new = [
            next(t for t in d["trials"] if t["method"] == "SMFVI_GF" and t["n"] == n)
            for d in (prior, pilot, repeat)
        ]
        for key in checks:
            expect(old[key] == first[key] == new[key], f"{n}, GF mismatch in {key}")
        expect(
            new["provenance"]["engine_sha256"]
            == sha(ROOT / "src/smfvi_ft/model_smfvi_gf.py"),
            "GF source",
        )
        expect(
            new["training"]["spot_visits"] == 20 * n and new["c2nl_rows"] == n,
            "Training coverage",
        )
        for t in prior["trials"] + trials + attempts:
            if (
                t["n"] == n
                and t["method"] != "HSIC_oracle"
                and (t["status"] == "completed" or "input_sha256" in t)
            ):
                expect(t["input_sha256"] == new["input_sha256"], "Input mismatch")
        gf.append(
            {
                k: new[k]
                for k in ("n", "input_sha256", "embedding_sha256", "c2nl_max_abs_error")
            }
        )
    with (RES / "m4b_retime/m4b_atlas_scaling_runs.csv").open(newline="") as fp:
        published = list(csv.DictReader(fp))
    for row, t in zip(published, trials, strict=True):
        for k in (
            "method",
            "n",
            "input_sha256",
            "status",
            "wall_clock_sec",
            "peak_rss_gib",
            "active_python_procs",
            "parallel_contention_detected",
            "guard",
            "reason",
        ):
            expect(row[k] == str(t.get(k, "")), f"CSV trace {k}")
    return {
        "historical_rss_checks": len(historical),
        "replay_rss_checks": len(all_selected) + len(attempts),
        "pilot": summarize(pilot["trials"]),
        "guarded": summarize(prior["trials"]),
        "replay": summarize(trials),
        "excluded": len(attempts),
        "guarded_engine_sha256": old["provenance"]["engine_sha256"],
        "replay_engine_sha256": new["provenance"]["engine_sha256"],
        "matched_gf_fields": list(checks),
        "gf": gf,
    }


def real_checks():
    logs = {}
    for path in sorted((RES / "real_gate").glob("*.json")):
        r = json.loads(path.read_text())
        check_rss(r)
        expect(
            r["script_sha256"] == sha(ROOT / "release/release_real_gate.py")
            and r["protocol_sha256"] == sha(ROOT / "docs/RELEASE_PROTOCOL.md"),
            path.name,
        )
        if r["status"] == "completed":
            expect(r["os"] == "Darwin" and r["rss_unit"] == "bytes", "Real RSS unit")
            expect(
                all(int(v) == 1 for v in r["threads"].values()), "Real thread limits"
            )
            fits = [r["fit"]] if "fit" in r else [s["fit"] for s in r["sections"]]
            for f in fits:
                expect(
                    f["training"]["spot_visits"] == 20 * f["n"]
                    and f["c2nl_rows"] == f["n"],
                    "Real fit coverage",
                )
                expect(f["passed"] == all(f["checks"].values()), "Real fit decision")
            passed = all(f["passed"] for f in fits)
            if r["mode"] == "protein":
                expect(
                    sum(f["n"] for f in fits) == 9177 and len(fits) == 4,
                    "Section count",
                )
                for s in r["sections"]:
                    a = s["alignment"]
                    expect(
                        len(a["shuffle_r"]) == 199
                        and len(a["folds"]) == 5
                        and a["channels"] == 282
                        and sum(h["query"] for h in a["folds"]) == s["fit"]["n"],
                        "Alignment coverage",
                    )
                    expect(
                        all(
                            h["guard"] > 0 and sum(h.values()) == s["fit"]["n"]
                            for h in a["folds"]
                        ),
                        "Protein folds",
                    )
                    # Linear interpolation at 0.95 * (199 - 1) = 188.1.
                    q = sorted(a["shuffle_r"])
                    p95 = 0.9 * q[188] + 0.1 * q[189]
                    expect(
                        abs(p95 - a["shuffle_p95"]) < 1e-12
                        and a["passed"] == (a["within_tile_r"]["gf"] > max(p95, 0)),
                        "Shuffle threshold",
                    )
                    passed = passed and a["passed"]
            elif r["mode"] == "xenium":
                expect(
                    [s["selected"] for s in r["sections"]] == [125000, 125000]
                    and r["fit"]["n"] == 250000
                    and r["fit"]["reference_levels"] == 2,
                    "Xenium sections",
                )
            else:
                raise ValueError("Unexpected real-data gate")
            expect(passed == r["passed"], "Real gate decision")
        else:
            expect(
                r["guard"] == "host_pressure" and r["reason"],
                "Unresolved real-data job",
            )
        logs[path.name] = {
            "sha256": sha(path),
            "status": r["status"],
            "passed": r.get("passed"),
            "load_flag": r["parallel_contention_detected"],
        }
    expect(
        {"xenium.json", "protein.json", "xenium_host_stop_01.json"} <= set(logs),
        "Real logs",
    )
    return logs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--write", action="store_true", help="Write the release evidence audit"
    )
    options.add_argument(
        "--core-only", action="store_true", help="Run just Lean and checksums"
    )
    args = parser.parse_args()
    core = {"lean": lean_audit(), "manifests": manifests()}
    print(
        f"Lean {core['lean']['lean']}: {core['lean']['count']} results, zero warnings"
    )
    print(
        "Checksums:",
        ", ".join(f"{k} {v['files']}" for k, v in core["manifests"].items()),
    )
    if args.core_only:
        return
    core["timing"] = retime()
    core["real"] = real_checks()
    audit = json.dumps(core, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if args.write:
        AUDIT.write_text(audit)
    else:
        expect(audit == AUDIT.read_text(), "Committed release audit differs")
    print("Verified release measurements, stops, thread counts and input hashes")


if __name__ == "__main__":
    main()
