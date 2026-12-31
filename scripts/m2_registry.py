#!/usr/bin/env python3
"""Combine the unchanged M1 provenance records and verified M2 execution receipts."""
from __future__ import annotations

import ast
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smfvi_ft.m2.protocol import PARAMS, RESULTS, ROOT

SPECS = {
    "SpaMosaic": {
        "group": "SpaMosaic", "env": "spamosaic", "package": "spamosaic",
        "adapter": "native.fit_mosaic", "role": "native_missing_view",
        "notes": "Official WLGCN, modality-aware graphs, contrastive fit and impute on log expression.",
        "limits": "The query forms a separate mosaic batch with RNA set to None. Only observed companion views supply cross-batch neighbors.",
    },
    "SpatialGlue": {
        "group": "SpatialGlue", "env": "glue", "package": "SpatialGlue",
        "adapter": "embedding.fit_glue", "role": "integration_with_ridge_probe",
        "notes": "Official two-view dual attention. Joint cohorts use the integrated embedding.",
        "limits": "For RNA prediction only the observed-view encoder and attention run on query graphs. A fixed training-only ridge probe maps those features to RNA.",
    },
    "SpatialGlue_3M": {
        "group": "SpatialGlue", "env": "glue3", "package": "SpatialGlue_3M",
        "adapter": "embedding.fit_glue", "role": "integration_with_ridge_probe",
        "notes": "Official three-view encoder for RNA and both histone marks.",
        "limits": "Two query histone embeddings are concatenated for the same fixed ridge probe. No RNA graph is built for a query.",
    },
    "MISO": {
        "group": "MISO", "env": "miso", "package": "miso",
        "adapter": "embedding.fit_miso", "role": "integration_with_ridge_probe",
        "notes": "Official Miso.train with sparse affinities and the upstream interaction step.",
        "limits": "Joint integration uses full interactions. Prediction uses the observed branches of the fitted MLPs and the same ridge probe because the RNA interaction is unavailable at query sites.",
    },
    "totalVI": {
        "group": "scvi-tools", "env": "scvi", "package": "scvi",
        "adapter": "variational.fit_totalvi", "role": "reverse_direction_stress_test",
        "source": "https://github.com/scverse/scvi-tools", "dist": "scvi-tools",
        "documentation": "https://docs.scvi-tools.org/en/latest/user_guide/models/totalvi.html",
        "notes": "Official TOTALVI count model on paired support with a posterior expression readout.",
        "limits": "Native missingness concerns proteins. A zero-RNA protein-only query is a separate stress test outside that guarantee.",
    },
    "MultiVI": {
        "group": "scvi-tools", "env": "scvi", "package": "scvi",
        "adapter": "variational.fit_multivi", "role": "native_missing_view_assay_adaptation",
        "source": "https://github.com/scverse/scvi-tools", "dist": "scvi-tools",
        "documentation": "https://docs.scvi-tools.org/en/latest/user_guide/models/multivi.html",
        "notes": "Official MULTIVI with an RNA-missing query and 16 posterior draws.",
        "limits": "The two histone marks use distinct bin namespaces in the binary accessibility likelihood. The experiment does not measure ATAC-seq.",
    },
    "scVI": {
        "group": "scvi-tools", "env": "scvi", "package": "scvi",
        "adapter": "variational.fit_scvi", "role": "count_model_with_spatial_readout",
        "source": "https://github.com/scverse/scvi-tools", "dist": "scvi-tools",
        "documentation": "https://docs.scvi-tools.org/en/latest/user_guide/models/scvi.html",
        "notes": "Official SCVI fit to pooled support with section as the batch covariate.",
        "limits": "scVI takes counts as input. Predictions and latent vectors for unmeasured sites use within-section eight-neighbor inverse-square interpolation of the support posterior.",
    },
    "MEFISTO": {
        "group": "MEFISTO", "env": "mefisto", "package": "mofapy2",
        "adapter": "native.fit_mefisto", "role": "native_smooth_imputation_and_interpolation",
        "source": "https://github.com/bioFAM/mofapy2", "dist": "mofapy2",
        "notes": "Official smooth variational factor model with millimeter covariates and a sparse GP. Paired assays mask query RNA with NaNs. Patient sections use predict_factor on new coordinates.",
        "limits": "Paired imputation observes the companion at query positions. Patient interpolation fits each section on support alone. Joint embeddings offset unregistered sections along the first coordinate.",
    }
}


def read_json(path):
    return json.loads(path.read_text())


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def adapter_record(symbol, package, receipt):
    module, fn = symbol.split(".")
    path = ROOT / "src/smfvi_ft/m2" / (module + ".py")
    tree = ast.parse(path.read_text())
    func = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == fn)
    imported = {n.module.split(".")[0] for n in ast.walk(func) if isinstance(n, ast.ImportFrom) and n.module}
    if package not in imported or receipt["adapter_sha256"] != hash_file(path):
        raise ValueError(f"adapter import or digest mismatch {symbol}")
    return dict(source_file=path.relative_to(ROOT).as_posix(), symbol_name=fn, line_number=func.lineno,
                adapter_sha256=hash_file(path), implementation=receipt["implementation"],
                implementation_sha256=receipt["source_sha256"], environment_sha256=receipt["runtime_sha256"])


def build():
    old_path = ROOT / "results/m1/baseline_provenance_audit.json"
    old = read_json(old_path)
    # M3 appended its own audit. Preserve the frozen M1 digest and records.
    old.pop("m3_official_external_audit", None)
    m1_digest = sha256(json.dumps(old, indent=2).encode()).hexdigest()
    smoke = read_json(RESULTS / "smoke_receipts.json")
    installations = read_json(RESULTS / "installations.json")
    with (RESULTS / "artifact_index.csv").open(newline="") as f:
        artifacts = list(csv.DictReader(f))
    if len(artifacts) != 2085:
        raise ValueError("the full gauntlet must be scored before assigning official status")
    rows = old["records"].copy()
    for name, spec in SPECS.items():
        receipt = smoke[name]
        if spec.get("dist"):
            url, version = spec["source"], receipt["versions"][spec["dist"]]
        else:
            info = installations["checkouts"][spec["env"]]
            url, version = info["origin"], info["revision"]
        used = [r for r in artifacts if r["model"] == name]
        variants = [adapter_record(spec["adapter"], spec["package"], receipt)]
        checks = {}
        if name == "SpaMosaic":
            probe = receipt["annoy_probe_sha256"]
            if len(probe) != 64 or not all(r["annoy_probe_sha256"] == probe for r in used):
                raise ValueError("incomplete Annoy retrieval checks")
            checks["neighbor_search"] = {**installations["spamosaic_neighbors"], "probe_sha256": probe}
        if name == "MEFISTO":
            variants.append(adapter_record("interpolation.fit_gp", "mofapy2",
                                           smoke["MEFISTO_interpolation"]))
        if not used or any(r["source_sha256"] != receipt["source_sha256"] or
                           r["adapter_sha256"] not in {v["adapter_sha256"] for v in variants}
                           for r in used):
            raise ValueError(f"inconsistent installation evidence for {name}")
        rows.append(dict(baseline_id=name, display_name=name, milestone="M2",
                         provenance_tier="official_external_package", family=spec["group"],
                         official_package_name=spec["package"], official_package_installed=True,
                         actually_imports_official_package=True, source_url=url, version_or_commit=version,
                         environment=".venv/m2/" + spec["env"], protocol=spec["role"],
                         documentation=spec.get("documentation", url), implementation_notes=spec["notes"],
                         known_deviations_from_official=spec["limits"], parameters=PARAMS[name],
                         smoke_parameters=receipt["parameters"],
                         benchmarks_used=sorted({r["dataset"] for r in used}),
                         fits_by_task=dict(Counter(r["task"] for r in used)), verified_fits=len(used),
                         adapters=variants, **checks, **variants[0]))
    return dict(schema_version=2, milestone="M2", records=rows,
                retained_m1_sha256=m1_digest, artifact_index_sha256=hash_file(RESULTS / "artifact_index.csv"),
                summary=dict(official_method_families=len({s["group"] for s in SPECS.values()}),
                             official_models=len(SPECS), verified_fits=len(artifacts),
                             smoke_tests=len(smoke), tier_counts=dict(Counter(r["provenance_tier"] for r in rows))),
                scope="An official model can have an adapted readout. M1 classification and installation flags describe the M1 environment only.")


if __name__ == "__main__":
    registry = build()
    (ROOT / "baselines_registry.json").write_text(json.dumps(registry, indent=2, allow_nan=False) + "\n")
