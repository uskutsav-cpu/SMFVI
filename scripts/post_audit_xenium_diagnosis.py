#!/usr/bin/env python3
"""Post-audit Diagnostic A: Root-cause instrumentation and single principled stabilization
of the 250,000 x 377 real breast Xenium alignment explosion.

Strictly post-audit: never alters locked release/real_gate/xenium.json or
results/xenium_loss_audit.json. All outputs live under
results/post_audit/xenium_diagnosis/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

for _v in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[_v] = "1"

import torch

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import anndata as ad
import numpy as np
from scipy import sparse
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from m4b_atlas_scaling_benchmark import mac_pressure
from smfvi_gf._engine import AnchoredField, RFFHSIC, Settings, infer, probe_gap, support_blocks
from smfvi_gf.anndata_api import _prepare

OUT = ROOT / "results/post_audit/xenium_diagnosis"
DEFAULT_ATLAS = Path(
    "/Users/swethasunilkumar/Documents/Codex/2026-09-20/"
    "you-are-taking-ownership-of-this/SMFVI-30-final/data/processed/full_smfvi_81"
)
SEED = 17
XENIUM = ("xenium_breast", "xeniumMT_breast")
PER_SECTION = 125_000


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest_arrays(*arrays) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a)
    return h.hexdigest()


def peak_rss_gib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(raw) / float(2**30 if sys.platform == "darwin" else 2**20)


def load_verified_xenium(atlas_dir: Path):
    """Load exact 250,000 x 377 breast Xenium AnnData matching results/real_gate/xenium.json."""
    manifest = json.loads((ROOT / "results/m5/input_manifest.json").read_text())["cross_platform"]
    for key in XENIUM:
        for fname, expected in manifest[key]["sha256"].items():
            actual = sha_file(atlas_dir / key / fname)
            if actual != expected:
                raise ValueError(f"Checksum mismatch for {key}/{fname}")

    rng = np.random.default_rng(SEED)
    sections = []
    for key in XENIUM:
        folder = atlas_dir / key
        with np.load(folder / "arrays.npz", allow_pickle=False) as z:
            genes = z["feature_names"].astype(str)
            observed = z["feature_observed"]
            xy = z["coordinates"]
            if len(set(genes)) != len(genes) or not observed.all():
                raise ValueError("Ambiguous or unmeasured genes in native cache")
            index = np.sort(rng.choice(len(xy), PER_SECTION, replace=False))
        counts = sparse.load_npz(folder / "counts.npz").tocsr()
        part = counts[index].astype(np.float32)
        local = xy[index].astype(np.float64)
        local -= local.min(0)
        sections.append((genes, part, local))
        del counts, xy

    shared = np.intersect1d(sections[0][0], sections[1][0])
    blocks = []
    for genes, counts, _ in sections:
        col = {g: i for i, g in enumerate(genes)}
        blocks.append(counts[:, [col[g] for g in shared]])
    data = ad.AnnData(sparse.vstack(blocks, format="csr"))
    data.var_names = shared
    margin = max(float(np.linalg.norm(np.ptp(part[2], axis=0))) for part in sections) + 1.0
    sections[1][2][:, 0] += sections[0][2][:, 0].max() + margin
    data.obsm["spatial"] = np.vstack([v[2] for v in sections])
    data.obs["section"] = np.repeat(XENIUM, PER_SECTION)
    del blocks
    input_sha = digest_arrays(
        data.X.data, data.X.indptr, data.X.indices, data.obsm["spatial"]
    )
    return data, input_sha


def run_instrumented_fit(
    data: ad.AnnData,
    input_sha: str,
    *,
    mode: str = "original",
) -> dict:
    """Run instrumented 20-epoch Xenium fit.

    Modes:
      - 'original': bit-for-bit identical math to locked smfvi_gf._engine.train,
                    logging full per-epoch decomposition, overlap weights, latent
                    branch norms, and pre-/post-clip gradient norms.
      - 'stabilized': single principled stabilization directly addressing the
                    diagnosed root cause (added only after inspecting 'original').
    """
    t0 = time.perf_counter()
    cfg = Settings(epochs=20, seed=SEED)
    inputs, target, params = _prepare(data, "spatial", "section", None, None, None, cfg)
    t_prep = time.perf_counter()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(cfg.seed))
        rng = np.random.default_rng(cfg.seed)
        blocks, c1 = support_blocks(inputs.focal.numpy(), inputs.labels.numpy(), cfg, rng)
        levels = int(inputs.labels.max()) + 1
        field = AnchoredField(inputs.focal.shape[1], target.shape[1], levels, cfg).float()
        rff = RFFHSIC(cfg.latent_dim, levels, cfg.rff_features, cfg.seed + 1)
        optimizer = torch.optim.AdamW(field.parameters(), lr=cfg.lr, weight_decay=1e-3)

        # Overlap weight summary across all blocks
        all_w = np.concatenate([b.weights.numpy() for b in blocks])
        all_valid = np.concatenate([(b.anchors >= 0).numpy().mean(axis=1) for b in blocks])
        overlap_stats = {
            "n_blocks": len(blocks),
            "min": float(all_w.min()),
            "p10": float(np.quantile(all_w, 0.10)),
            "median": float(np.median(all_w)),
            "mean": float(all_w.mean()),
            "p90": float(np.quantile(all_w, 0.90)),
            "max": float(all_w.max()),
            "frac_zero": float(np.mean(all_w == 0.0)),
            "frac_gt_035": float(np.mean(all_w > 0.35)),
            "frac_eq_1": float(np.mean(all_w >= 1.0 - 1e-7)),
            "mean_anchor_valid_frac": float(all_valid.mean()),
        }

        field.train()
        epoch_logs = []
        first_explosion_batches = []
        hsic_steps = 0
        visits = np.zeros(len(inputs.labels), dtype=np.int64)

        for epoch_idx in range(cfg.epochs):
            if mac_pressure() >= 4:
                raise RuntimeError("macOS critical host memory pressure detected")
            sums = {
                "mse": 0.0,
                "weighted_kl": 0.0,
                "raw_kl": 0.0,
                "anchor_loss": 0.0,
                "rff_hsic_loss": 0.0,
                "alignment": 0.0,
                "objective": 0.0,
                "z_norm_mean": 0.0,
                "center_norm_mean": 0.0,
                "z_diff_rms": 0.0,
                "grad_pre_sum": 0.0,
                "grad_post_sum": 0.0,
            }
            max_z_norm = 0.0
            max_grad_pre = 0.0
            max_grad_post = 0.0
            peak_batch = 0.0
            n_batches = 0
            n_seen = 0

            for step_in_ep, j in enumerate(rng.permutation(len(blocks))):
                block = blocks[j]
                ix = block.index
                batch = inputs.rows(ix)
                optimizer.zero_grad(set_to_none=True)

                prediction, _, z, kl, _ = field(*batch)

                # Explicit decomposition of block.alignment
                total_w = block.weights.sum()
                if total_w < 1:
                    anchor_term = z.sum() * 0.0
                    hsic_term = z.sum() * 0.0
                    center_norm_b = 0.0
                    z_diff_b = 0.0
                    used = False
                else:
                    valid = block.anchors >= 0
                    near = z.detach()[block.anchors.clamp_min(0)]
                    center = (near * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
                    if mode == "original":
                        anchor_term = 0.65 * (block.weights * (z - center).square().mean(1)).sum() / total_w
                    elif mode == "stabilized":
                        # Single principled stabilization directly addressing the diagnosed
                        # scale-unconstrained semi-gradient + LayerNorm radial blowup:
                        # (1) unit-norm scale-invariant semi-gradient anchor (zero radial push),
                        # (2) unit-scale N(0,I) latent anchor using the existing 0.005 KL weight.
                        z_unit = F.normalize(z, p=2, dim=-1, eps=1e-6)
                        c_unit = F.normalize(center, p=2, dim=-1, eps=1e-6)
                        anchor_term = (
                            0.65 * (block.weights * (z_unit - c_unit).square().mean(1)).sum() / total_w
                        )
                    else:
                        raise ValueError(f"Unknown mode: {mode}")

                    center_norm_b = float(center.detach().norm(dim=1).mean())
                    z_diff_b = float((z.detach() - center.detach()).square().mean().sqrt())
                    high = block.eligible
                    labels_b = batch[-1]
                    used = (
                        len(high) >= 32
                        and cfg.hsic_weight > 0
                        and torch.unique(labels_b[high]).numel() > 1
                    )
                    if used:
                        hsic_val = rff(z[high], field.reference[labels_b[high]], sigma_y=2**0.5)
                        hsic_term = cfg.hsic_weight * block.weights.mean() * hsic_val
                    else:
                        hsic_term = z.sum() * 0.0

                alignment = anchor_term + hsic_term
                mse_term = F.mse_loss(prediction, target.rows(ix))
                scale_prior = (0.005 * 0.5 * z.square().mean()) if mode == "stabilized" else (z.sum() * 0.0)
                wkl_term = 0.005 * kl + scale_prior
                loss = mse_term + wkl_term + alignment

                loss.backward()
                grad_pre = float(
                    nn.utils.clip_grad_norm_(field.parameters(), 3.0, error_if_nonfinite=True)
                )
                grad_post = float(
                    torch.sqrt(
                        sum(
                            p.grad.detach().square().sum()
                            for p in field.parameters()
                            if p.grad is not None
                        )
                    )
                )
                optimizer.step()

                bn = len(ix)
                obj_val = float(loss.detach())
                z_norms = z.detach().norm(dim=1)
                z_norm_mean_b = float(z_norms.mean())
                z_norm_max_b = float(z_norms.max())

                sums["mse"] += bn * float(mse_term.detach())
                sums["weighted_kl"] += bn * float(wkl_term.detach())
                sums["raw_kl"] += bn * float(kl.detach())
                sums["anchor_loss"] += bn * float(anchor_term.detach())
                sums["rff_hsic_loss"] += bn * float(hsic_term.detach())
                sums["alignment"] += bn * float(alignment.detach())
                sums["objective"] += bn * obj_val
                sums["z_norm_mean"] += bn * z_norm_mean_b
                sums["center_norm_mean"] += bn * center_norm_b
                sums["z_diff_rms"] += bn * z_diff_b
                sums["grad_pre_sum"] += grad_pre
                sums["grad_post_sum"] += grad_post
                max_z_norm = max(max_z_norm, z_norm_max_b)
                max_grad_pre = max(max_grad_pre, grad_pre)
                max_grad_post = max(max_grad_post, grad_post)
                peak_batch = max(peak_batch, obj_val)
                n_batches += 1
                n_seen += bn
                visits[ix] += 1
                hsic_steps += int(used)

                if mode == "original" and epoch_idx in (6, 7) and len(first_explosion_batches) < 60:
                    if obj_val > 2.0 or (epoch_idx == 7 and step_in_ep < 25):
                        first_explosion_batches.append(
                            {
                                "epoch": epoch_idx + 1,
                                "step": step_in_ep,
                                "mse": float(mse_term.detach()),
                                "weighted_kl": float(wkl_term.detach()),
                                "anchor_loss": float(anchor_term.detach()),
                                "rff_hsic_loss": float(hsic_term.detach()),
                                "objective": obj_val,
                                "z_norm_mean": z_norm_mean_b,
                                "z_norm_max": z_norm_max_b,
                                "grad_pre": grad_pre,
                                "grad_post": grad_post,
                            }
                        )

            # Inspect encoder branch outputs & radial forces on a fixed 1024-cell probe
            # inside fork_rng + eval() so training RNG and locked hashes are untouched.
            with torch.random.fork_rng(devices=[]):
                field.eval()
                with torch.no_grad():
                    probe_ix = np.arange(0, len(inputs.labels), len(inputs.labels) // 1024)[:1024]
                    pc_in, pf_in, pn_in, _ = inputs.rows(probe_ix)
                    cf = field.field._coord_features(pc_in)
                    pm, pv = field.field.field(cf).chunk(2, dim=-1)
                    fm, fv = field.field.enc_focal(pf_in).chunk(2, dim=-1)
                    cm, cv = field.field.enc_coupled(pn_in).chunk(2, dim=-1)
                    pv_c, fv_c, cv_c = pv.clamp(-5.0, 5.0), fv.clamp(-5.0, 5.0), cv.clamp(-5.0, 5.0)
                    pp, pf_p, pc_p = (-pv_c).exp(), (-fv_c).exp(), (-cv_c).exp()
                    prec = pp + pf_p + pc_p
                    mu_p = (pm * pp + fm * pf_p + cm * pc_p) / prec
                    dec_w0_norm = float(field.field.dec[0].weight.detach().norm())
                    enc_focal_wnorm = float(
                        torch.sqrt(sum(p.detach().square().sum() for p in field.field.enc_focal.parameters()))
                    )
                    enc_coupled_wnorm = float(
                        torch.sqrt(sum(p.detach().square().sum() for p in field.field.enc_coupled.parameters()))
                    )
                    prior_wnorm = float(
                        torch.sqrt(sum(p.detach().square().sum() for p in field.field.field.parameters()))
                    )

                # Radial gradient audit on block 0: negative <dL/dz, z_hat> pushes ||z|| outward
                b0 = blocks[0]
                b0_batch = inputs.rows(b0.index)
                pred0, _, z0, kl0, _ = field(*b0_batch)
                z0.retain_grad()
                z_hat0 = z0.detach() / z0.detach().norm(dim=1, keepdim=True).clamp_min(1e-8)

                def _radial_push(scalar_loss: torch.Tensor) -> float:
                    if not scalar_loss.requires_grad:
                        return 0.0
                    g = torch.autograd.grad(scalar_loss, z0, retain_graph=True, allow_unused=True)[0]
                    if g is None:
                        return 0.0
                    return float((-g * z_hat0).sum(dim=1).mean())

                mse0 = F.mse_loss(pred0, target.rows(b0.index))
                wkl0 = 0.005 * kl0
                val0 = b0.anchors >= 0
                near0 = z0.detach()[b0.anchors.clamp_min(0)]
                ctr0 = (near0 * val0[..., None]).sum(1) / val0.sum(1, keepdim=True).clamp_min(1)
                if mode == "original":
                    anc0 = 0.65 * (b0.weights * (z0 - ctr0).square().mean(1)).sum() / b0.weights.sum().clamp_min(1)
                else:
                    anc0 = 0.65 * (
                        b0.weights * (F.normalize(z0, dim=-1) - F.normalize(ctr0, dim=-1)).square().mean(1)
                    ).sum() / b0.weights.sum().clamp_min(1)
                hi0 = b0.eligible
                hsic0 = cfg.hsic_weight * b0.weights.mean() * rff(
                    z0[hi0], field.reference[b0_batch[-1][hi0]], sigma_y=2**0.5
                )
                radial_mse = _radial_push(mse0)
                radial_wkl = _radial_push(wkl0)
                radial_anc = _radial_push(anc0)
                radial_hsic = _radial_push(hsic0)
                field.train()

            epoch_logs.append(
                {
                    "epoch": epoch_idx + 1,
                    "n": n_seen,
                    "mse": sums["mse"] / n_seen,
                    "weighted_kl": sums["weighted_kl"] / n_seen,
                    "raw_kl": sums["raw_kl"] / n_seen,
                    "anchor_loss": sums["anchor_loss"] / n_seen,
                    "rff_hsic_loss": sums["rff_hsic_loss"] / n_seen,
                    "alignment": sums["alignment"] / n_seen,
                    "objective": sums["objective"] / n_seen,
                    "peak_batch": peak_batch,
                    "z_norm_mean": sums["z_norm_mean"] / n_seen,
                    "z_norm_max": max_z_norm,
                    "center_norm_mean": sums["center_norm_mean"] / n_seen,
                    "z_diff_rms": sums["z_diff_rms"] / n_seen,
                    "grad_norm_pre_mean": sums["grad_pre_sum"] / n_batches,
                    "grad_norm_pre_max": max_grad_pre,
                    "grad_norm_post_mean": sums["grad_post_sum"] / n_batches,
                    "grad_norm_post_max": max_grad_post,
                    "probe_pm_norm_mean": float(pm.norm(dim=1).mean()),
                    "probe_fm_norm_mean": float(fm.norm(dim=1).mean()),
                    "probe_cm_norm_mean": float(cm.norm(dim=1).mean()),
                    "probe_mu_norm_mean": float(mu_p.norm(dim=1).mean()),
                    "probe_pp_frac": float((pp / prec).mean()),
                    "probe_pf_frac": float((pf_p / prec).mean()),
                    "probe_pc_frac": float((pc_p / prec).mean()),
                    "probe_pv_min": float(pv_c.min()),
                    "probe_fv_min": float(fv_c.min()),
                    "probe_cv_min": float(cv_c.min()),
                    "dec_w0_norm": dec_w0_norm,
                    "enc_focal_wnorm": enc_focal_wnorm,
                    "enc_coupled_wnorm": enc_coupled_wnorm,
                    "prior_wnorm": prior_wnorm,
                    "radial_push_mse": radial_mse,
                    "radial_push_wkl": radial_wkl,
                    "radial_push_anchor": radial_anc,
                    "radial_push_hsic": radial_hsic,
                }
            )
            print(
                f"[{mode}] ep {epoch_idx + 1:02d} | obj={epoch_logs[-1]['objective']:.4f} "
                f"mse={epoch_logs[-1]['mse']:.4f} wkl={epoch_logs[-1]['weighted_kl']:.4f} "
                f"anchor={epoch_logs[-1]['anchor_loss']:.4f} hsic={epoch_logs[-1]['rff_hsic_loss']:.5f} "
                f"|z|={epoch_logs[-1]['z_norm_mean']:.2f} (pm={epoch_logs[-1]['probe_pm_norm_mean']:.2f} "
                f"fm={epoch_logs[-1]['probe_fm_norm_mean']:.2f} cm={epoch_logs[-1]['probe_cm_norm_mean']:.2f}) "
                f"push[m/k/a/h]={radial_mse:+.2e}/{radial_wkl:+.2e}/{radial_anc:+.2e}/{radial_hsic:+.2e}",
                flush=True,
            )

        t_train = time.perf_counter()
        field.eval()
        embedding, latent, _, audit = infer(field, inputs, target, cfg, c1, store_reconstructed=False)
        gap = probe_gap(field, inputs, target, cfg)
        t_end = time.perf_counter()

        # Evaluate final full-dataset reconstruction MSE cleanly in inference mode
        total_sq = 0.0
        total_el = 0
        with torch.inference_mode():
            for start in range(0, len(inputs.labels), cfg.batch_size):
                ix = slice(start, min(len(inputs.labels), start + cfg.batch_size))
                pred_b = field(*inputs.rows(ix))[0]
                tgt_b = target.rows(ix)
                total_sq += float((pred_b - tgt_b).square().sum())
                total_el += int(tgt_b.numel())
        eval_mse = total_sq / total_el

    rss_gib = peak_rss_gib()
    rec = {
        "status": "post_audit_diagnostic",
        "mode": mode,
        "os": platform.system(),
        "arch": platform.machine(),
        "rss_unit": "bytes" if sys.platform == "darwin" else "KiB",
        "ru_maxrss_self": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "peak_rss_gib": rss_gib,
        "wall_clock_sec": float(t_end - t0),
        "phase_seconds": {
            "graph_chebyshev": float(t_prep - t0),
            "training": float(t_train - t_prep),
            "inference_audit": float(t_end - t_train),
        },
        "n": int(data.n_obs),
        "genes": int(data.n_vars),
        "input_sha256": input_sha,
        "embedding_sha256": digest_arrays(embedding),
        "c1": c1,
        "overlap_weight_stats": overlap_stats,
        "training": {
            "epochs": cfg.epochs,
            "steps": len(blocks) * cfg.epochs,
            "rff_hsic_steps": hsic_steps,
            "spot_visits": int(visits.sum()),
            "loss_first": float(epoch_logs[0]["objective"]),
            "loss_last": float(epoch_logs[-1]["objective"]),
            "mse_first": float(epoch_logs[0]["mse"]),
            "mse_last": float(epoch_logs[-1]["mse"]),
            "eval_mse": float(eval_mse),
            "anchor_first": float(epoch_logs[0]["anchor_loss"]),
            "anchor_last": float(epoch_logs[-1]["anchor_loss"]),
            "rff_hsic_first": float(epoch_logs[0]["rff_hsic_loss"]),
            "rff_hsic_last": float(epoch_logs[-1]["rff_hsic_loss"]),
        },
        "c2nl_max_abs_error": float(audit["c2nl_max_abs_error"]),
        "c2nl_rows": int(audit["c2nl_rows"]),
        "max_abs_technical_effect": float(audit["max_abs_technical_effect"]),
        "delta_id": gap,
        "epoch_traces": epoch_logs,
        "explosion_onset_batches": first_explosion_batches,
    }
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--mode", choices=["original", "stabilized"], required=True)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    data, input_sha = load_verified_xenium(args.atlas)
    rec = run_instrumented_fit(data, input_sha, mode=args.mode)

    if args.mode == "original":
        locked = json.loads((ROOT / "results/real_gate/xenium.json").read_text())["fit"]
        rec["matches_locked_xenium"] = {
            "input_sha256": rec["input_sha256"] == locked["input_sha256"],
            "embedding_sha256": rec["embedding_sha256"] == locked["embedding_sha256"],
            "loss_first_close": abs(rec["training"]["loss_first"] - locked["training"]["loss_first"]) < 1e-6,
            "loss_last_close": abs(rec["training"]["loss_last"] - locked["training"]["loss_last"]) < 1e-2,
            "c2nl_match": abs(rec["c2nl_max_abs_error"] - locked["c2nl_max_abs_error"]) < 1e-12,
        }

    out_json = OUT / f"xenium_{args.mode}_trace.json"
    out_csv = OUT / f"xenium_{args.mode}_epochs.csv"
    out_json.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
    with out_csv.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rec["epoch_traces"][0].keys()))
        writer.writeheader()
        writer.writerows(rec["epoch_traces"])
    print(f"Wrote {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()
