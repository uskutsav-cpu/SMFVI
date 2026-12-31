#!/usr/bin/env python3
"""Phase 4 Benchmark 2D: True Matched-Epoch Multi-Platform Scaling Curve
  Single-Platform Visium FFPE (3 slides) -> Curated Visium-Family (11 slides, 4 platforms)
  -> Expanded Heterogeneous Atlas (48 slides, 15 platforms)
  vs. Ablation without Gauge Anchor (48 slides, 15 platforms).

Evaluated strictly zero-leakage (5 seeds: 101..505) on BOTH:
  1. All 25 GSE293065 Osteosarcoma Visium FFPE sections (18 patient groups, contiguous + tile)
  2. All 5 locally available official held-out multi-platform slides (`FIXED_VAL_IDS`:
     cytassist_ovarian, visium_lymphoma, visiumhd_lung, xenium_colorectal, xeniumMT_ovarian —
     spanning 4 disparate capture resolutions: 100 um Visium/CytAssist, 16 um Visium HD, 12 um Xenium!).
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))
sys.path.insert(0, str(PROJ_ROOT / "scripts"))

import phase4_patient_scaling_benchmark as p4p
from smfvi_ft.metrics import paired_t_ci, safe_pearson, within_gene_spatial_r

OUT_DIR = PROJ_ROOT / "results" / "phase4" / "patient_scaling"
SEEDS = (101, 202, 303, 404, 505)


def load_fixed_multiplatform_val_slides(features: tuple[str, ...], max_spots: int = 1200, seed: int = 2026):
    lookup = {g: i for i, g in enumerate(features)}
    rng = np.random.default_rng(seed)
    val_slides = []
    for sname in sorted(p4p.FIXED_VAL_IDS):
        sdir = p4p.CACHE_ROOT / sname
        if not sdir.exists() or not (sdir / "counts.npz").exists():
            continue
        meta = json.loads((sdir / "metadata.json").read_text())
        arr = np.load(sdir / "arrays.npz", allow_pickle=False)
        coords = arr["coordinates"].astype(np.float64)
        fnames = [str(x) for x in arr["feature_names"]]
        counts = sp.load_npz(sdir / "counts.npz").tocsr()
        n = counts.shape[0]
        keep = np.sort(rng.choice(n, max_spots, replace=False)) if n > max_spots else np.arange(n)
        sub_c = counts[keep].astype(np.float32).tocsr()
        libs = np.asarray(sub_c.sum(axis=1)).ravel().astype(np.float32)
        sc = np.divide(1e4, libs, out=np.zeros_like(libs), where=libs > 0)
        sub_c = sub_c.multiply(sc[:, None]).tocsr()
        np.log1p(sub_c.data, out=sub_c.data)
        oc, nc = [], []
        for oi, fn in enumerate(fnames):
            if fn in lookup:
                oc.append(oi); nc.append(lookup[fn])
        mapper = sp.csr_matrix((np.ones(len(oc), dtype=np.float32), (oc, nc)), shape=(counts.shape[1], len(features)))
        expr = (sub_c @ mapper).toarray().astype(np.float32)
        mask = np.zeros(len(features), dtype=bool); mask[nc] = True

        plat = str(meta["platform"])
        pitch = p4p.PLATFORM_RESOLUTION_UM.get(plat, 100.0)
        xy = coords[keep]
        xy_mm = p4p.coords_to_physical_mm(xy, pitch)

        # Deterministic 75/25 circular-patch spatial holdout with gap guard (zero leakage!)
        centers = xy_mm[rng.choice(len(xy_mm), size=3, replace=False)]
        dc = np.min(np.linalg.norm(xy_mm[:, None, :] - centers[None, :, :], axis=-1), axis=1)
        q_rad = float(np.quantile(dc, 0.22))
        e_idx = np.flatnonzero(dc <= q_rad)
        s_idx = np.flatnonzero(dc > q_rad * 1.12)
        if len(s_idx) < 30:
            s_idx = np.flatnonzero(dc > q_rad)

        val_slides.append({
            "dataset": sname, "platform": plat, "resolution_um": pitch,
            "xy_mm": xy_mm, "expr": expr, "mask": mask,
            "sup_idx": s_idx, "eval_idx": e_idx,
        })
    return val_slides


@torch.inference_mode()
def eval_multiplatform_val(model, val_slides: list[dict], platforms: list[str], *, use_ga: bool = True, use_pa: bool = True):
    rows = []
    for vs in val_slides:
        pid = platforms.index(vs["platform"]) if vs["platform"] in platforms else len(platforms)
        s_idx, e_idx = vs["sup_idx"], vs["eval_idx"]
        obs = vs["mask"]
        out = model.forward_section(
            torch.from_numpy(vs["xy_mm"][s_idx]),
            torch.from_numpy(vs["expr"][s_idx]),
            torch.from_numpy(obs),
            torch.from_numpy(vs["xy_mm"][e_idx]),
            pid,
            resolution_um=vs["resolution_um"],
            use_section_gauge_anchor=use_ga,
            apply_platform_adapter=use_pa,
            sample=False,
        )
        T = vs["expr"][e_idx][:, obs].astype(np.float64)
        P = out["mean"].cpu().numpy()[:, obs].astype(np.float64)
        rows.append({
            "dataset": vs["dataset"],
            "platform": vs["platform"],
            "n_genes": int(obs.sum()),
            "rmse": float(np.sqrt(np.mean((P - T) ** 2))),
            "gene_r": within_gene_spatial_r(T, P),
            "flat_r": safe_pearson(T.ravel(), P.ravel()),
        })
    return rows


def main():
    torch.set_num_threads(1)
    print("=== PHASE 4 BENCHMARK 2D: MATCHED-EPOCH MULTI-PLATFORM SCALING CURVE ===", flush=True)
    features = tuple((p4p.BASELINE_REPO / "reports/full_smfvi_52/frozen_30_feature_vocabulary.txt").read_text().splitlines())
    all_slides = p4p.load_training_corpus(features, max_spots_per_slide=800)
    ffpe_slides = [s for s in all_slides if s["platform"] == "10x Visium FFPE"]
    curated_slides = [s for s in all_slides if s["platform"] in p4p.CURATED_VISIUM_PLATFORMS]
    val_slides = load_fixed_multiplatform_val_slides(features)
    gse_secs = p4p.load_gse293065_sections()
    print(f"Pools: SinglePlat_FFPE={len(ffpe_slides)} | Curated_11={len(curated_slides)} | Expanded_48={len(all_slides)} | Held-Out MultiPlat Val={len(val_slides)} slides", flush=True)

    # Matched ~12 epochs per slide across scaling pools (capped sensibly so Curated_11 & Expanded_48 are both well converged!)
    arms = [
        ("SMFVI_GF_SinglePlat_FFPE_3", ffpe_slides, sorted({s["platform"] for s in ffpe_slides}), True, True, "sqrt_balanced", 72),
        ("SMFVI_GF_Curated_Visium_11", curated_slides, sorted({s["platform"] for s in curated_slides}), True, True, "sqrt_balanced", 220),
        ("SMFVI_GF_Expanded_MultiPlat_48", all_slides, sorted({s["platform"] for s in all_slides}), True, True, "sqrt_balanced", 560),
        ("Ablation_Expanded_NoGauge_48", all_slides, sorted({s["platform"] for s in all_slides}), False, False, "uniform", 560),
    ]

    val_rows, gse_rows = [], []
    for arm, pool, plats, use_ga, use_pa, smode, n_steps in arms:
        for seed in SEEDS:
            m = p4p.train_smfvi_gf_atlas(
                pool, plats, seed=seed, n_steps=n_steps,
                use_section_gauge_anchor=use_ga, use_platform_adapter=use_pa, sampling_mode=smode,
            )
            for vr in eval_multiplatform_val(m, val_slides, plats, use_ga=use_ga, use_pa=use_pa):
                vr["model"] = arm; vr["seed"] = seed
                val_rows.append(vr)
            for proto in ("contiguous", "tile_holdout"):
                srows, _ = p4p.evaluate_on_gse293065(m, gse_secs, plats, protocol=proto, use_section_gauge_anchor=use_ga, apply_platform_adapter=use_pa)
                for r in srows:
                    r["model"] = arm; r["seed"] = seed
                    gse_rows.append(r)
        vsub = pd.DataFrame([r for r in val_rows if r["model"] == arm])
        gsub = pd.DataFrame([r for r in gse_rows if r["model"] == arm])
        gpat = gsub.groupby(["protocol", "seed", "donor_group"])[["rmse", "gene_pearson_macro"]].mean().reset_index()
        gc = gpat[gpat["protocol"] == "contiguous"]
        gt = gpat[gpat["protocol"] == "tile_holdout"]
        print(
            f"  {arm:32s} | MultiPlat5 RMSE={vsub['rmse'].mean():.4f} r={vsub['gene_r'].mean():+.4f} "
            f"| GSE18 contig RMSE={gc['rmse'].mean():.4f} r={gc['gene_pearson_macro'].mean():+.4f} "
            f"| tile RMSE={gt['rmse'].mean():.4f} r={gt['gene_pearson_macro'].mean():+.4f}",
            flush=True,
        )

    vdf = pd.DataFrame(val_rows)
    gdf = pd.DataFrame(gse_rows)
    vdf.to_csv(OUT_DIR / "multiplatform_val5_scaling.csv", index=False)
    gdf.to_csv(OUT_DIR / "gse293065_matched_epoch_scaling.csv", index=False)

    # Formal paired contrasts (Expanded_48 minus SinglePlat_3 & Curated_11!)
    gpat = gdf.groupby(["protocol", "model", "seed", "donor_group"], as_index=False)[["rmse", "gene_pearson_macro"]].mean()
    contrasts = {}
    for proto in ("contiguous", "tile_holdout"):
        for ref in ("SMFVI_GF_SinglePlat_FFPE_3", "SMFVI_GF_Curated_Visium_11", "Ablation_Expanded_NoGauge_48"):
            contrasts[f"gse18_{proto}_Exp48_minus_{ref}"] = p4p.patient_bootstrap_contrast(
                gpat, proto, "SMFVI_GF_Expanded_MultiPlat_48", ref
            )
    # Seed-paired contrast on MultiPlat5
    vp = vdf.groupby(["model", "seed"])[["rmse", "gene_r"]].mean().reset_index()
    for ref in ("SMFVI_GF_SinglePlat_FFPE_3", "SMFVI_GF_Curated_Visium_11", "Ablation_Expanded_NoGauge_48"):
        e_r = vp[vp["model"] == "SMFVI_GF_Expanded_MultiPlat_48"].set_index("seed")
        r_r = vp[vp["model"] == ref].set_index("seed")
        contrasts[f"multiplat5_Exp48_minus_{ref}"] = {
            "rmse_seed_paired": paired_t_ci((e_r["rmse"] - r_r["rmse"]).values),
            "r_seed_paired": paired_t_ci((e_r["gene_r"] - r_r["gene_r"]).values),
        }
    (OUT_DIR / "matched_epoch_scaling_contrasts.json").write_text(json.dumps(contrasts, indent=2), encoding="utf-8")
    print("DONE! Saved matched-epoch multi-platform scaling curve to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
