#!/usr/bin/env python3
"""Resume / finish Cohort 4 Nicheformer embeddings and emit context-token CSVs from saved caches."""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))
sys.path.insert(0, str(PROJ_ROOT / "scripts"))

ATLAS_ROOT = Path("/Users/swethasunilkumar/Documents/Codex/2026-10-02/smfvi-scaling-atlas")
if "smfvi" not in sys.modules:
    _pkg = types.ModuleType("smfvi")
    _pkg.__path__ = [str(ATLAS_ROOT / "smfvi")]
    sys.modules["smfvi"] = _pkg

from smfvi.nuisance_synthetic import make_synthetic_nuisance_data
from m1_two_regime_confounding import make_nonlinear_synthetic_nuisance_data
from m3_nicheformer_audit import (
    CACHE_DIR,
    CONTEXT_CONFIGS,
    MODALITY_SPATIAL,
    OUT_DIR,
    SPECIES_HUMAN,
    TECH_TOKENS,
    embed_with_nicheformer,
    load_official_nicheformer_in_ram,
)
from smfvi_ft.blackbox_audit import audit_context_token_gauge_orbit


def main():
    # 1. Reconstruct complete context-token gauge CSVs from the 7 already-saved real-cohort caches!
    token_audit_rows = []
    token_summary_rows = []
    cohort_specs = [
        ("gse263333_nicheformer.npz", "GSE263333_E13_SpatialMux", "spatial_10x_3_v3"),
        ("humantonsil_nicheformer.npz", "HumanCITE_humantonsil", "spatial_CITE_seq"),
        ("humanspleen_nicheformer.npz", "HumanCITE_humanspleen", "spatial_CITE_seq"),
        ("humanthymus_nicheformer.npz", "HumanCITE_humanthymus", "spatial_CITE_seq"),
        ("humanskin_nicheformer.npz", "HumanCITE_humanskin", "spatial_CITE_seq"),
        ("gse293065_osteo14_nicheformer.npz", "GSE293065_Osteo14", "spatial_10x_3_v3"),
        ("dbit0713_nicheformer.npz", "DBiT_E10_dbit0713", "spatial_10x_3_v3"),
    ]
    for fname, cohort, base_tok in cohort_specs:
        z = np.load(CACHE_DIR / fname, allow_pickle=True)
        by_tok = {k: z[f"tok__{k}"] for k in CONTEXT_CONFIGS}
        res = audit_context_token_gauge_orbit(by_tok, baseline_token=base_tok, cohort=cohort)
        token_audit_rows.extend(res["pairwise_rows"])
        token_summary_rows.append({k: v for k, v in res.items() if k not in ("pairwise_rows", "canonical_embeddings")})

    pd.DataFrame(token_audit_rows).to_csv(OUT_DIR / "m3_nicheformer_context_token_gauge.csv", index=False)
    df_sum = pd.DataFrame(token_summary_rows)
    df_sum.to_csv(OUT_DIR / "m3_nicheformer_context_token_summary.csv", index=False)
    print("=== SAVED 7-COHORT NICHEFORMER CONTEXT-TOKEN COUNTERFACTUAL GAUGE SUMMARY ===", flush=True)
    print(df_sum[["cohort", "n_spots", "orbit_diameter_l2", "orbit_diameter_rmse", "mean_token_rms_dispersion", "canonical_c2nl_max_violation"]].to_string(index=False), flush=True)

    # 2. Run Cohort 4 ONLY (takes ~3 min on MPS!)
    sym2ensg = json.loads((OUT_DIR / "nicheformer_gene_map.json").read_text())
    model, vocab, prov, device = load_official_nicheformer_in_ram()
    (OUT_DIR / "m3_nicheformer_provenance.json").write_text(json.dumps(prov, indent=2))

    candidate_genes = [
        "ACTB", "GAPDH", "MALAT1", "B2M", "FTH1", "COL1A1", "VIM", "CD74",
        "IGKC", "IGHG1", "MS4A1", "CD3E", "KRT14", "S100A1", "MYH3", "MAP2",
        "NES", "RPLP0", "EEF1A1", "PTPRC", "FN1", "LUM", "CD3D", "CD4", "CD8A", "COL1A2", "COL3A1", "ACTA2",
    ]
    canon_genes = [g for g in candidate_genes if g in sym2ensg and sym2ensg[g] in vocab][:24]
    assert len(canon_genes) == 24, f"Expected 24 genes, got {len(canon_genes)}"
    canon_toks = np.asarray([int(vocab[sym2ensg[g]]) for g in canon_genes], dtype=np.int64)
    batch_tech_cycle = [
        TECH_TOKENS["10x_3_v3"], TECH_TOKENS["Xenium"], TECH_TOKENS["CosMx"], TECH_TOKENS["MERFISH"],
        TECH_TOKENS["CITE_seq"], TECH_TOKENS["10x_3_v3"], TECH_TOKENS["Xenium"], TECH_TOKENS["CosMx"],
    ]

    syn_cache = {}
    t0 = time.time()
    for reg_name, dgp_fn in (
        ("RegimeA_Linear", make_synthetic_nuisance_data),
        ("RegimeB_Nonlinear", make_nonlinear_synthetic_nuisance_data),
    ):
        for conf in ("independent", "partial", "strong"):
            d = dgp_fn(confounding=conf, seed=26092026)
            rng_s = np.random.default_rng(26092026)
            sel_idx = np.concatenate([
                np.sort(rng_s.choice(np.flatnonzero(d.batch == b), size=16, replace=False))
                for b in range(8)
            ])
            gx = d.coords[sel_idx, 0]
            gy = d.coords[sel_idx, 1]
            sp_ch = np.column_stack([
                gx, 1.0 - gx, gy, 1.0 - gy,
                0.5 + 0.5 * np.sin(2 * np.pi * gx), 0.5 + 0.5 * np.cos(2 * np.pi * gx),
                0.5 + 0.5 * np.sin(2 * np.pi * gy), 0.5 + 0.5 * np.cos(2 * np.pi * gy),
                0.5 + 0.5 * np.sin(2 * np.pi * (gx + gy)), 0.5 + 0.5 * np.cos(2 * np.pi * (gx - gy)),
                0.5 + 0.5 * np.sin(4 * np.pi * gx), 0.5 + 0.5 * np.cos(4 * np.pi * gy),
                np.exp(-((gx - 0.36) ** 2 + (gy - 0.44) ** 2) / 0.08),
                np.exp(-((gx - 0.74) ** 2 + (gy - 0.70) ** 2) / 0.08),
                np.exp(-((gx - 0.25) ** 2 + (gy - 0.75) ** 2) / 0.08),
                np.exp(-((gx - 0.75) ** 2 + (gy - 0.25) ** 2) / 0.08),
                np.exp(-((gx - 0.50) ** 2 + (gy - 0.50) ** 2) / 0.05),
                0.5 + 0.5 * np.sin(6 * np.pi * gx) * np.cos(4 * np.pi * gy),
                gx * gy, (1.0 - gx) * gy, gx * (1.0 - gy), (1.0 - gx) * (1.0 - gy),
                np.clip(d.continuous[sel_idx, 0] * 0.1 + 0.5, 0.01, 2.0),
                np.clip(d.continuous[sel_idx, 1] * 0.1 + 0.5, 0.01, 2.0),
            ]).astype(np.float32)
            sp_ch = np.maximum(sp_ch, 1e-3)

            n_sub = len(sel_idx)
            ids_s = np.zeros((n_sub, 1500), dtype=np.int64)
            ids_s[:, 0] = SPECIES_HUMAN
            ids_s[:, 1] = np.asarray([batch_tech_cycle[int(b) % len(batch_tech_cycle)] for b in d.batch[sel_idx]], dtype=np.int64)
            ids_s[:, 2] = MODALITY_SPATIAL
            for i in range(n_sub):
                order = np.argsort(-sp_ch[i])
                ids_s[i, 3 : 3 + len(canon_toks)] = canon_toks[order]
            ids_t = torch.from_numpy(ids_s)
            msk_t = (ids_t != 0)
            emb_s = embed_with_nicheformer(model, ids_t, msk_t, device)
            syn_cache[f"{reg_name}__{conf}__idx"] = sel_idx.astype(np.int32)
            syn_cache[f"{reg_name}__{conf}__emb"] = emb_s
            print(f"  Cohort 4 {reg_name} {conf} embedded: {emb_s.shape}", flush=True)

    np.savez_compressed(CACHE_DIR / "cohort4_synthetic_nicheformer.npz", **syn_cache)
    print(f"[DONE] Nicheformer Cohort 4 complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
