"""One-way boundary between spatial discovery and the independent cohorts."""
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
from hashlib import sha256
import json
import subprocess

import numpy as np

from .common import (CACHE, CLINICAL, CONTROL, LOCK, METHODS, RESULT, ROOT, check, fingerprint, sha)

NAMES = (*METHODS, "Pseudobulk", "Proliferation")
PRIMARY_TEST = "TARGET-OS / SMFVI_GF / overall survival / univariate continuous Cox / two-sided Wald"
RULES = dict(primary=PRIMARY_TEST, risk="positive = lung-associated, never reverse",
             scaling="cohort gene z then fixed weighted sum then score z (sample SD)",
             minimum_arm_fraction=.5, minimum_mass=.5, cutpoints=[1/3, .5, 2/3],
             ties="Efron", permutations=1000, expression_bins=10, null_universe=401,
             seed="first 16 hex digits of SHA256 of M6|cohort|signature",
             alpha=.05, multiplicity="Holm within cohort, endpoint and specification")


def evidence():
    sources = [ROOT / "M6_PROTOCOL.md", ROOT / "data/gse293065_compact/manifest.json"]
    sources += sorted((ROOT / "data/gse293065_compact").glob("GSM*.npz"))
    sources += [ROOT / "results/m2/smoke_receipts.json"]
    sources += [ROOT / "src/smfvi_ft/m2" / (s+".py") for s in
                ("cache", "embedding", "native", "neighbors", "protocol", "variational")]
    sources += [ROOT / "scripts" / f"m6_{s}" for s in
                ("prepare.py", "field.py", "official.py", "official.sh", "domains.py",
                 "freeze.py", "cox.R", "confirm.py")]
    sources += [ROOT / "src/smfvi_ft/m6" / (s+".py") for s in
                ("__init__", "common", "lock", "field", "spatial_data", "smfvi_fast_ops", "spatial_eval", "states", "discovery",
                 "survival", "validation", "scoring", "sensitivity", "replay")]
    sources += [RESULT / f for f in ("engine.json", "runtime_recheck.json", "state_support.csv", "workspace_qc.csv",
                                     "pilot_diagnostics.csv", "discovery_provenance.json", "sections.csv",
                                     "graph_sensitivity.csv", "graph_sections.csv", "retired_graph_weights.json",
                                     "gene_panels.json", "input_manifest.csv", "fit_receipts.json",
                                     "centers.csv", "marker_stability.csv", "discovery_folds.json",
                                     "spatial_atlas.npz", "site_randomizations.npz", "site_tests.csv",
                                     "patient_site.csv", "section_fractions.csv", "state_contrasts.csv",
                                     "spatial_sections.csv", "readout_runs.csv", "readout_patients.csv",
                                     "readout_summary.csv")]
    return {str(f.relative_to(ROOT)): sha(f) for f in sources}


def vectors(weights):
    check(set(weights) == set(NAMES), "incomplete signature family")
    panel = json.loads((RESULT / "gene_panels.json").read_text())
    universe = set(panel["view_A"] + panel["view_B"])
    entries = {}
    for name in NAMES:
        mapping = weights[name]
        check(set(mapping) <= universe, "non-discovery gene")
        w = np.array(list(mapping.values()), dtype=float)
        check(np.isfinite(w).all() and np.isclose(abs(w).sum(), 1.), "weight mass")
        if name == "Proliferation":
            check(set(mapping) == set(CONTROL) and np.all(w == .125), "altered proliferation control")
        else:
            check(not set(CONTROL).intersection(mapping) and len(w) == 24 and
                  (w > 0).sum() == (w < 0).sum() == 12 and abs(w.sum()) < 1e-10, "arm imbalance")
        entries[name] = dict(weights=mapping, sha256=fingerprint(mapping))
    return entries


def envelope(weights):
    body = dict(schema=1, cohort="GSE293065", rules=RULES, signatures=vectors(weights),
                frozen_utc=datetime.now(timezone.utc).isoformat(), files=evidence())
    return dict(body, sha256=fingerprint(body))


def verify_document(doc, *, check_files=True):
    body = {k: v for k, v in doc.items() if k != "sha256"}
    check(fingerprint(body) == doc["sha256"], "signature lock digest mismatch")
    check(doc["schema"] == 1 and doc["cohort"] == "GSE293065" and doc["rules"] == RULES,
          "analysis protocol changed")
    weights = {k: v["weights"] for k, v in doc["signatures"].items()}
    check(vectors(weights) == doc["signatures"], "individual signature digest mismatch")
    if check_files:
        check(doc["files"] == evidence(), "locked discovery inputs changed")
    return weights


def read_lock():
    doc = json.loads(LOCK.read_text())
    verify_document(doc)
    return doc


def create_lock(weights):
    check(not LOCK.exists(), "immutable lock already present")
    check(not [p for p in CLINICAL.glob("*") if p.name != "GSE293065_series_matrix.txt.gz"],
          "clinical cache already populated")
    check(not (CACHE / "clinical").exists(), "existing validation files")
    doc = envelope(weights)
    verify_document(doc)
    with LOCK.open("x") as f:
        json.dump(doc, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    check(read_lock() == doc, "lock roundtrip")
    return doc


def require_commit(commit):
    """Called before network access, parsing or scoring, including on cache hits."""
    doc = read_lock()
    check(len(commit) == 40 and all(c in "0123456789abcdef" for c in commit), "need a full commit ID")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)
    git("merge-base", "--is-ancestor", commit, "HEAD")
    path = str(LOCK.relative_to(ROOT))
    added = git("diff-tree", "--root", "--no-commit-id", "--name-only", "--diff-filter=A",
                "-r", commit, "--", path).decode().splitlines()
    check(added == [path], "supply the first commit that added the signature lock")
    inventory = set(git("ls-tree", "-r", "--name-only", "-z", commit).decode().split("\0"))
    check(set(doc["files"]) <= inventory, "uncommitted evidence")
    git("diff", "--quiet", commit, "--", *doc["files"])
    # The engine is shared with subsequent milestones. Pin its discovery
    # revision in Git without requiring future releases to stop evolving.
    engine = json.loads((RESULT/"engine.json").read_text())
    for rel, digest in engine["canonical_sha256"].items():
        check(rel in inventory and sha256(git("show", commit + ":" + rel)).hexdigest() == digest,
              f"canonical source mismatch in the lock commit {rel}")
    stored = git("show", commit + ":" + path)
    check(stored == LOCK.read_bytes(), "lock differs from recorded Git object")
    return doc
