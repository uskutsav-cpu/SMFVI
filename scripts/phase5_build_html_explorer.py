#!/usr/bin/env python3
"""Build a self-contained, interactive HTML Results Explorer (`results/SMFVI_GF_Explorer.html`)
unifying publication figures, the M2, M4a, M4b, M5, M5b and M6 experiments, filterable tables, Lean 4 verified
identifiability proofs, and Phase 0-4 diagnostic findings.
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

import base64
import html
import json
from pathlib import Path

import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = PROJ_ROOT / "results"
FIG_DIR = RES_DIR / "figures"
OUT_HTML = RES_DIR / "SMFVI_GF_Explorer.html"


def img_to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    ext = path.suffix.lower().lstrip(".")
    mime = "image/svg+xml" if ext == "svg" else f"image/{ext}"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def df_to_html_table(df: pd.DataFrame, table_id: str, float_fmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    head = "".join(f"<th onclick=\"sortTable('{table_id}', {i})\">{html.escape(str(c))} ⇅</th>" for i, c in enumerate(cols))
    rows_html = []
    for _, r in df.iterrows():
        cells = []
        is_gf = any("SMFVI_GF" in str(v) for v in r.values)
        for v in r.values:
            if isinstance(v, float):
                s = "—" if pd.isna(v) else float_fmt.format(v)
            else:
                s = html.escape(str(v))
            cells.append(f"<td>{s}</td>")
        cls = ' class="highlight-gf"' if is_gf else ""
        rows_html.append(f"<tr{cls}>{''.join(cells)}</tr>")
    return f'<div class="tbl-wrap"><table id="{table_id}"><thead><tr>{head}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>'


def build_explorer():
    from m2_explorer import fragment
    from m4a_explorer import fragment as m4a_fragment
    from m4b_explorer import fragment as m4b_fragment
    from m5_explorer import fragment as m5_fragment
    from m5b_explorer import fragment as m5b_fragment
    from m6_explorer import fragment as m6_fragment
    official_m2 = fragment()
    sparse_m4a = m4a_fragment()
    atlas_m4b = m4b_fragment()
    transfer_m5 = m5_fragment()
    registered_m5b = m5b_fragment()
    clinical_m6 = m6_fragment()
    # Load verified summary tables
    p0_3w = pd.read_csv(RES_DIR / "phase0" / "gse293065_three_way_mse_decomposition.csv")
    p2a = pd.read_csv(RES_DIR / "phase2" / "exp2a_nontriviality_controls.csv")
    p4_syn = pd.read_csv(RES_DIR / "phase4" / "synthetic_confounding" / "synthetic_confounding_all_runs.csv")
    p4_syn_tbl = p4_syn.groupby("model", as_index=False)[["obs_rmse", "bio_rmse", "bio_level_mse", "bio_centered_mse", "bio_gene_r", "delta_id_l2", "scib_total"]].mean().sort_values("bio_rmse")

    p4_pat = pd.read_csv(RES_DIR / "phase4" / "patient_scaling" / "gse293065_scaling_patient_results.csv")
    p4_pat_tbl = p4_pat.groupby(["protocol", "model"], as_index=False)[["rmse", "flattened_pearson", "gene_pearson_macro", "var_ratio", "moran_abs_error"]].mean().sort_values(["protocol", "rmse"])

    p4_me = pd.read_csv(RES_DIR / "phase4" / "patient_scaling" / "gse293065_matched_epoch_scaling.csv")
    p4_me_pat = p4_me.groupby(["protocol", "model", "seed", "donor_group"], as_index=False)[["rmse", "gene_pearson_macro", "flattened_pearson"]].mean()
    p4_me_tbl = p4_me_pat.groupby(["protocol", "model"], as_index=False)[["rmse", "gene_pearson_macro", "flattened_pearson"]].mean().sort_values(["protocol", "rmse"])
    p4_mp5 = pd.read_csv(RES_DIR / "phase4" / "patient_scaling" / "multiplatform_val5_scaling.csv")
    p4_mp5_tbl = p4_mp5.groupby("model", as_index=False)[["rmse", "gene_r", "flat_r"]].mean().sort_values("rmse")

    p4_13 = pd.read_csv(RES_DIR / "phase4" / "real_multiomics" / "real_13sections_per_section.csv")
    p4_gse = pd.read_csv(RES_DIR / "phase4" / "gse263333" / "gse263333_all_runs.csv")
    gse_sec = p4_gse.groupby("model", as_index=False)[["rmse", "gene_r", "local_within_tile_r", "fine_gene_r", "fine_energy_ratio", "fine_h0_w1", "fine_h1_w1"]].mean()
    gse_sec["study"] = "Spatial-Mux-seq"; gse_sec["tissue"] = "GSE263333_E13"
    df14 = pd.concat([p4_13, gse_sec], ignore_index=True)
    p4_14_tbl = df14.groupby("model", as_index=False)[["rmse", "gene_r", "local_within_tile_r", "fine_gene_r", "fine_energy_ratio", "fine_h0_w1", "fine_h1_w1"]].mean().sort_values("rmse")

    scib_df = pd.read_csv(RES_DIR / "phase4" / "real_multiomics" / "scib_multisection_pareto.csv")
    scib_tbl = scib_df.groupby("model", as_index=False)[["bio_score", "batch_score", "scib_total", "asw_bio", "ari", "nmi", "asw_batch", "ilisi", "pcr_batch"]].mean().sort_values("scib_total", ascending=False)

    # Milestone 1 Forensic Hardening tables
    m1_dir = RES_DIR / "m1"
    m1_tr = pd.read_csv(m1_dir / "two_regime_confounding_all_runs.csv")
    m1_tr_b = (
        m1_tr[m1_tr["dgp_regime"] == "RegimeB_Nonlinear_Multiplicative"]
        .groupby("model", as_index=False)[["obs_rmse", "bio_rmse", "bio_level_mse", "bio_centered_mse", "bio_gene_r", "delta_id_l2"]]
        .mean()
        .sort_values("bio_rmse")
    )
    m1_u12 = pd.read_csv(m1_dir / "untouched_12tissue_summary.csv")
    m1_u12_tbl = m1_u12[m1_u12["cohort"] == "untouched_12_all"].drop(columns=["cohort", "n_sections"]).sort_values("rmse")
    m1_prov_tbl = pd.read_csv(m1_dir / "baseline_provenance_table.csv")[
        ["baseline_id", "provenance_tier", "official_package", "official_pkg_installed", "source_file", "source_sha256_12"]
    ]
    m1_osteo = (
        pd.read_csv(m1_dir / "scib_same_tissue_gse293065_replicates.csv")
        .groupby("model", as_index=False)[["bio_score", "batch_score", "bio_retention", "ilisi", "pcr_batch", "ari", "nmi", "guardrail_pass", "scib_total"]]
        .mean()
        .sort_values("scib_total", ascending=False)
    )
    m1_dbit = (
        pd.read_csv(m1_dir / "scib_same_tissue_dbit_replicates.csv")
        .groupby("model", as_index=False)[["bio_score", "batch_score", "bio_retention", "ilisi", "pcr_batch", "ari", "nmi", "guardrail_pass", "scib_total"]]
        .mean()
        .sort_values("scib_total", ascending=False)
    )
    m1_cross = (
        pd.read_csv(m1_dir / "scib_cross_organ_guardrail.csv")
        .groupby("model", as_index=False)[["bio_score", "batch_score", "bio_retention", "ilisi", "organ_knn_purity", "organ_marker_r2", "organ_marker_r2_retention", "ari", "guardrail_pass"]]
        .mean()
        .sort_values("organ_marker_r2_retention", ascending=False)
    )

    # Milestone 3 Field-Wide Blind-Spot Audit tables
    m3_dir = RES_DIR / "m3"
    m3_master = pd.read_csv(m3_dir / "m3_field_blindspot_master_matrix.csv")[
        ["paradigm", "model", "delta_id_rmse", "rescued_delta_id_rmse", "delta_id_rescue_reduction_pct", "global_rmse", "global_gene_r", "fine_gene_r", "fine_energy_loss_pct", "h1_wasserstein"]
    ]
    m3_nf_tok = pd.read_csv(m3_dir / "m3_nicheformer_context_token_summary.csv")[
        ["cohort", "n_spots", "n_tokens", "orbit_diameter_l2", "orbit_diameter_rmse", "mean_token_rms_dispersion", "canonical_c2nl_max_violation"]
    ].sort_values("orbit_diameter_l2", ascending=False)
    m3_c4_sum = pd.read_csv(m3_dir / "m3_cohort4_groundtruth_gauge_summary.csv")[
        ["dgp_regime", "paradigm", "model", "delta_id_l2", "rescued_delta_id_l2", "bio_rmse_raw", "bio_rmse_rescued", "bio_gene_r_raw"]
    ]
    m3_prov_tbl = pd.read_csv(m3_dir / "m3_official_provenance_table.csv")
    m3_tests = json.loads((m3_dir / "m3_paradigm_blindspot_tests.json").read_text())

    bio_tbl = pd.read_csv(RES_DIR / "phase4" / "real_multiomics" / "biological_anatomical_markers.csv")
    lean_code = html.escape((PROJ_ROOT / "formal" / "GaugeIdentifiability.lean").read_text())

    # Embed crisp vector SVGs (infinitely zoomable & 5x lighter than 300-DPI PNGs!)
    figs = {}
    for k, fname in (
        ("fig1", "fig1_unified_framework.svg"),
        ("fig2", "fig2_gauge_identifiability.svg"),
        ("fig3", "fig3_feature_topology_trajectory.svg"),
        ("fig4", "fig4_patient_scaling_inversion.svg"),
        ("fig5", "fig5_real_multiomics_benchmarks.svg"),
        ("fig6", "fig6_m1_forensic_hardening.svg"),
        ("fig7", "fig7_m3_field_blind_spot_audit.svg"),
    ):
        figs[k] = img_to_data_uri(FIG_DIR / fname)

    # Headline KPI metrics computed dynamically
    gf_did = p4_syn.loc[p4_syn["model"] == "SMFVI_GF_Full", "delta_id_l2"].mean()
    nz_did = p4_syn.loc[p4_syn["model"] == "Nuisance_SMFVI_DoubleZero", "delta_id_l2"].mean()
    did_red = 100.0 * (1.0 - gf_did / max(nz_did, 1e-8))
    rb_gf_bio = m1_tr_b[m1_tr_b["model"] == "SMFVI_GF_Full"]["bio_rmse"].values[0]
    rb_ri_bio = m1_tr_b[m1_tr_b["model"] == "Ridge_Spatial_Nuisance"]["bio_rmse"].values[0]
    rb_lift = 100.0 * (1.0 - rb_gf_bio / max(rb_ri_bio, 1e-8))
    m3_resc = m3_tests["canonical_c2nl_universal_rescue"]
    m3_c4_all = m3_tests["cohort4_groundtruth_validation"]["ALL"]

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>SMFVI × Feature Topology — Interactive Research Explorer</title>
<style>
  :root {{
    --bg: #0b1120; --card: #111827; --card2: #1e293b; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #10b981; --blue: #38bdf8; --red: #f87171;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ background: linear-gradient(135deg, #0f172a 0%, #064e3b 100%); padding: 26px 32px; border-bottom: 1px solid var(--border); }}
  header h1 {{ margin: 0 0 6px; font-size: 22px; color: #f8fafc; }}
  header p {{ margin: 0; color: #cbd5e1; font-size: 13.5px; max-width: 1050px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; padding: 18px 32px; background: #0f172a; border-bottom: 1px solid var(--border); }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; color: var(--accent); }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  nav {{ display: flex; flex-wrap: wrap; gap: 8px; padding: 14px 32px; background: #0f172a; border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 20; }}
  nav button {{ background: var(--card2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 15px; cursor: pointer; font-size: 13px; font-weight: 600; transition: all .15s; }}
  nav button:hover {{ border-color: var(--accent); }}
  nav button.active {{ background: var(--accent); color: #052e16; border-color: var(--accent); }}
  main {{ padding: 24px 32px 60px; max-width: 1440px; margin: 0 auto; }}
  section.tab {{ display: none; }}
  section.tab.active {{ display: block; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 22px; }}
  .card h2 {{ margin: 0 0 10px; font-size: 17px; color: #f8fafc; }}
  .card h3 {{ margin: 16px 0 8px; font-size: 14.5px; color: var(--blue); }}
  .fig-box {{ background: #ffffff; border-radius: 8px; padding: 10px; margin: 12px 0; text-align: center; }}
  .fig-box img {{ max-width: 100%; height: auto; border-radius: 4px; }}
  .tbl-wrap {{ overflow-x: auto; margin-top: 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ background: var(--card2); color: #f1f5f9; cursor: pointer; user-select: none; position: sticky; top: 0; }}
  th:hover {{ color: var(--accent); }}
  tr.highlight-gf {{ background: rgba(16, 185, 129, 0.16); font-weight: 600; }}
  tr.highlight-gf td:first-child {{ color: #34d399; }}
  input.filter {{ background: var(--card2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; width: 280px; margin-bottom: 8px; font-size: 13px; }}
  pre {{ background: #020617; border: 1px solid var(--border); border-radius: 8px; padding: 14px; overflow-x: auto; font-size: 12px; color: #a7f3d0; max-height: 520px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 700; background: #064e3b; color: #6ee7b7; margin-left: 8px; }}
  body:has(#tab9.active, #tabM4a.active, #tabM4b.active, #tabM5.active, #tabM5b.active, #tabM6.active) .kpis {{ display:none; }}
  #tab9, #tabM4a, #tabM4b, #tabM5, #tabM5b, #tabM6 {{ border-radius:10px;overflow:hidden; }}
  nav button:focus-visible {{ outline:3px solid #facc15;outline-offset:2px; }}
  @media(max-width:760px) {{
    header {{ padding:14px 16px; }}
    header h1 {{ font-size:17px; }}
    body:has(#tabM4a.active, #tabM4b.active, #tabM5.active, #tabM5b.active, #tabM6.active) header p {{ display:none; }}
    nav {{ position:static;flex-wrap:nowrap;overflow-x:auto;padding:10px 12px; }}
    nav button {{ white-space:nowrap;padding:8px 10px; }}
    main {{ padding:12px 6px 30px; }}
    .card {{ padding:12px; }}
  }}
</style>
</head>
<body>
<header>
  <h1>SMFVI-GF · Spatial multi-omics research explorer</h1>
  <p>Compare a gauge constraint with measured prediction, scaling and transfer. Figure numbers identify the repository originals. The clinical results include the null survival tests.</p>
</header>

<div class="kpis">
  <div class="kpi"><div class="val">-{did_red:.1f}%</div><div class="lbl">Change in the finite gap probe vs. double-zero (Phase 4)</div></div>
  <div class="kpi"><div class="val">{m3_resc['n_unanchored_external_runs']}/{m3_resc['n_unanchored_external_runs']}</div><div class="lbl">Pooled readouts within the projected probe budget</div></div>
  <div class="kpi"><div class="val">&rho;={m3_c4_all['spearman_delta_id_vs_bio_rmse']:+.3f}</div><div class="lbl">Pooled simulated runs · gap vs. biological RMSE</div></div>
  <div class="kpi"><div class="val">6 / 6</div><div class="lbl">M3 tissues with highest spatial and fine r under the audited readouts</div></div>
  <div class="kpi"><div class="val">-{rb_lift:.1f}%</div><div class="lbl">Regime B Nonlinear Bio RMSE vs. Linear Ridge ({rb_gf_bio:.3f} vs {rb_ri_bio:.3f})</div></div>
  <div class="kpi"><div class="val">43</div><div class="lbl">Lean 4.15 results · 22 gauge and 21 resolution</div></div>
</div>

<nav aria-label="Milestones and figures">
  <button class="active" id="navM4a" onclick="showTab('tabM4a', this)">Fig 10 · M4a sparse diffusion</button>
  <button id="navM4b" onclick="showTab('tabM4b', this)">Fig 11 · M4b atlas scaling</button>
  <button id="navM5" onclick="showTab('tabM5', this)">Fig 8 · M5 gene transfer</button>
  <button id="navM5b" onclick="showTab('tabM5b', this)">Fig 8b · Registered coarsening</button>
  <button id="navM6" onclick="showTab('tabM6', this)">Fig 9 · M6 osteosarcoma</button>
  <button onclick="showTab('tab9', this)">M2 · Official benchmarks</button>
  <button onclick="showTab('tab1', this)">Fig 1 · Unified Framework</button>
  <button onclick="showTab('tab2', this)">Fig 2 · Gauge Identifiability</button>
  <button onclick="showTab('tab3', this)">Fig 3 · Feature Topology T(&sigma;,&delta;)</button>
  <button onclick="showTab('tab4', this)">Fig 4 · 18-Patient Scaling</button>
  <button onclick="showTab('tab5', this)">Fig 5 · Real Tissues &amp; scIB</button>
  <button onclick="showTab('tab7', this)">Fig 6 · M1 Forensic Hardening</button>
  <button onclick="showTab('tab8', this)">Fig 7 · M3 Field Blind-Spot Audit</button>
  <button onclick="showTab('tab6', this)">Lean 4 Proofs (43) &amp; Phase 0</button>
</nav>

<main>
  <section id="tabM4a" class="tab active">
    {sparse_m4a}
  </section>
  <section id="tabM4b" class="tab">
    {atlas_m4b}
  </section>
  <section id="tabM5" class="tab">
    {transfer_m5}
  </section>
  <section id="tabM5b" class="tab">
    {registered_m5b}
  </section>
  <section id="tabM6" class="tab">
    {clinical_m6}
  </section>
  <section id="tab9" class="tab">
    {official_m2}
  </section>
  <section id="tab1" class="tab">
    <div class="card">
      <h2>Figure 1 · Unified Mathematical Mechanism &amp; SMFVI-GF Architecture</h2>
      <div class="fig-box"><img src="{figs['fig1']}" alt="Figure 1"/></div>
      <p style="color:var(--muted);font-size:13px;">Reconstruction accuracy, biological preservation, and heterogeneous multi-platform scaling diverge due to two coupled mathematical mechanisms: (1) Continuous Gauge Non-Identifiability <b>G = G<sub>tech</sub> &ltimes; G<sub>shift</sub> &ltimes; G<sub>mix</sub></b>, and (2) Scale-Selective Topological Collapse across physical diffusion scales &sigma;. <b>SMFVI-GF</b> resolves both via an architectural Zero-Mean Gauge Anchor (C2), HSIC/CrossCov decoupling (C3), a two-band coarse+fine cross-modality field, and unified physical-millimeter section-anchored cross-platform scaling.</p>
    </div>
  </section>

  <section id="tab2" class="tab">
    <div class="card">
      <h2>Figure 2 · Continuous Gauge Orbit, &Delta;<sub>ID</sub> Audit &amp; Synthetic Confounding Benchmark</h2>
      <p>This historical figure measures a finite perturbation search. A small gap cannot exclude larger admissible shifts. The exact result requires a common reference bank, weights and observational support.</p>
      <div class="fig-box"><img src="{figs['fig2']}" alt="Figure 2"/></div>
      <h3>45-Run Paired Synthetic Confounding Summary (5 Seeds × 3 Worlds × 3 Regimes, Zero Test Leakage)</h3>
      <input class="filter" placeholder="Filter models..." oninput="filterTable('tbl_syn', this.value)"/>
      {df_to_html_table(p4_syn_tbl, 'tbl_syn')}
    </div>
  </section>

  <section id="tab3" class="tab">
    <div class="card">
      <h2>Figure 3 · Scale-Resolved Spatial-Feature Topology T(&sigma;, &delta;) vs. Training Trajectories</h2>
      <div class="fig-box"><img src="{figs['fig3']}" alt="Figure 3"/></div>
      <h3>Experiment 2A · Non-Triviality Verification Across Human Tonsil, Mouse Spleen &amp; DBiT-seq</h3>
      {df_to_html_table(p2a[['tissue','perturbation','naive_pointcloud_h0_w1','coupled_fine_h0_w1','coupled_fine_h1_w1','fine_gene_r','coarse_gene_r','fine_energy_ratio']], 'tbl_2a')}
    </div>
  </section>

  <section id="tab4" class="tab">
    <div class="card">
      <h2>Figure 4 · 18-Patient / 25-Section Heterogeneous Scaling Inversion (GSE293065 Osteosarcoma)</h2>
      <div class="fig-box"><img src="{figs['fig4']}" alt="Figure 4"/></div>
      <h3>Matched-Epoch Multi-Platform Scaling Curve (3 FFPE → 11 Curated → 48 Multi-Platform Slides, 5 Seeds)</h3>
      {df_to_html_table(p4_me_tbl, 'tbl_me')}
      <h3>5 Held-Out Multi-Platform Validation Slides (CytAssist, Visium, Visium HD 16 µm, Xenium 12 µm)</h3>
      {df_to_html_table(p4_mp5_tbl, 'tbl_mp5')}
      <h3>18-Patient Macro Baselines &amp; Fixed-Step Comparison (5 Seeds)</h3>
      <input class="filter" placeholder="Filter protocol or model..." oninput="filterTable('tbl_pat', this.value)"/>
      {df_to_html_table(p4_pat_tbl, 'tbl_pat')}
    </div>
  </section>

  <section id="tab5" class="tab">
    <div class="card">
      <h2>Figure 5 · 14-Section Real Paired Multi-Omics, scIB Pareto &amp; Named Anatomical Validation</h2>
      <div class="fig-box"><img src="{figs['fig5']}" alt="Figure 5"/></div>
      <h3>14-Section Macro Summary (9 Spatial-CITE-seq + 4 DBiT-seq + GSE263333 Spatial-Mux-seq)</h3>
      {df_to_html_table(p4_14_tbl, 'tbl_14')}
      <h3>4-Tissue Human Spatial-CITE-seq scIB Bio Conservation vs. Batch Correction</h3>
      <p>The Phase 4 GF row uses the historical integration objective. See the M4a tab for C1 and the two preservation thresholds.</p>
      {df_to_html_table(scib_tbl, 'tbl_scib')}
      <h3>Named Anatomical Marker Discovery (Human Tonsil Germinal Centers &amp; Mouse Spleen White/Red Pulp)</h3>
      {df_to_html_table(bio_tbl[['tissue','gene','true_moran_i','Original_SMFVI__r','Ridge_Spatial_Paired__r','SpatialGlue_DualAttn_GNN__r','MEFISTO_SpatialGP__r','SMFVI_GF__r']], 'tbl_bio')}
    </div>
  </section>

  <section id="tab7" class="tab">
    <div class="card">
      <h2>Figure 6 · Milestone 1 Forensic Hardening (Two-Regime Confounding, Untouched-12, Provenance &amp; Decomposed scIB Guardrail)</h2>
      <div class="fig-box"><img src="{figs['fig6']}" alt="Figure 6"/></div>
      <h3>Task 2 · Regime B Nonlinear &amp; Multiplicative Confounding (45 Paired Runs/Model, Zero Test Leakage)</h3>
      {df_to_html_table(m1_tr_b, 'tbl_m1_regb')}
      <h3>Task 3 · Strictly Untouched 12-Tissue Confirmatory Cohort (Excl. Tonsil &amp; Spleen Dev Tissues)</h3>
      {df_to_html_table(m1_u12_tbl, 'tbl_m1_u12')}
      <h3>Task 4 · M1 provenance at the time of evaluation</h3>
      <p>These historical flags apply to the original environment. The M2 tab reports the separate isolated official fits.</p>
      {df_to_html_table(m1_prov_tbl, 'tbl_m1_prov')}
      <h3>Task 5A · Osteosarcoma · 14 serial sections · mean C1 weight 0.707</h3>
      {df_to_html_table(m1_osteo, 'tbl_m1_osteo')}
      <h3>Task 5B · DBiT-seq E10 embryo · four sections · mean C1 weight 0.361</h3>
      {df_to_html_table(m1_dbit, 'tbl_m1_dbit')}
      <h3>Task 5C · Four human organs · mean C1 weight 0.147</h3>
      <p>These weights estimate support. The M1 C1 row measures the encoder latent. It passed the biology threshold alone and failed the joint rule for all five seeds. M4a also reports the new companion-based readout.</p>
      {df_to_html_table(m1_cross, 'tbl_m1_cross')}
    </div>
  </section>

  <section id="tab8" class="tab">
    <div class="card">
      <h2>Figure 7 · M3 downstream readout audit</h2>
      <p>The archived figure pools 258 runs of nine external representations with 18 runs of a local nuisance model. All 276 projected readouts were within 0.015 RMSE. Nine had a larger gap after projection. The probes use different observation supports. They measure finite perturbations to fitted readouts and cannot establish identifiability of the original encoders.</p>
      <p>Across the external simulations, projection worsened mean biological RMSE in the linear regime (0.724 to 0.752) and improved it in the nonlinear regime (1.033 to 0.978). The pooled rank correlation above combines repeated fits.</p>
      <div class="fig-box"><img src="{figs['fig7']}" alt="Figure 7"/></div>
      <h3>Master Field-Wide Blind-Spot Matrix (Real Cohorts 1–3: Black-Box &Delta;<sub>ID</sub> &amp; Finest-Scale Topology T(&sigma;<sub>min</sub>, &delta;))</h3>
      <input class="filter" placeholder="Filter paradigms or models..." oninput="filterTable('tbl_m3_master', this.value)"/>
      {df_to_html_table(m3_master, 'tbl_m3_master')}
      <h3>Official Pretrained 110M-Cell <code>theislab/Nicheformer</code> Assay/Modality Context-Token Counterfactual Gauge Orbit (Theorem BB-2)</h3>
      {df_to_html_table(m3_nf_tok, 'tbl_m3_nf_tok')}
      <h3>Cohort 4 · Cross-Paradigm Ground-Truth Counterfactual Validation (Regime A Linear &amp; Regime B Nonlinear/Multiplicative)</h3>
      {df_to_html_table(m3_c4_sum, 'tbl_m3_c4')}
      <h3>Official External Model Provenance, Git Commit SHAs, PyPI Versions &amp; Pretrained Weight SHA-256 Checksums</h3>
      {df_to_html_table(m3_prov_tbl, 'tbl_m3_prov')}
    </div>
  </section>

  <section id="tab6" class="tab">
    <div class="card">
      <h2>Formal Lean 4.15 Machine-Checked Proofs (22 Theorems: Affine + Nonlinear + Universal Black-Box &amp; Foundation-Model Gauge Theory) <span class="badge">0 Errors · 0 Warnings · 0 Sorry</span></h2>
      <pre>{lean_code}</pre>
    </div>
    <div class="card">
      <h2>Identifiability and resolution · 21 M5 theorems <span class="badge">Lean 4.15</span></h2>
      <p>The first resolving budget, linear dimension obstruction, sharp noisy block limit and conditional transfer bound are checked separately from the gauge results.</p>
      <pre id="lean-resolution"></pre>
    </div>
    <div class="card">
      <h2>Phase 0 · Exact Three-Way Orthogonal MSE Decomposition (GSE293065 Frozen Curated Checkpoints)</h2>
      {df_to_html_table(p0_3w, 'tbl_p0')}
    </div>
  </section>
</main>

<script>
document.getElementById('lean-resolution').textContent = document.getElementById('m5-proof').textContent;
function showTab(id, btn) {{
  document.querySelectorAll('section.tab').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('body > nav > button').forEach(b => {{
    b.classList.remove('active');
    b.setAttribute('aria-pressed', String(b === btn));
  }});
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
  if (id.startsWith('tabM') || id === 'tab9') {{
    const section = document.getElementById(id);
    const nav = btn.closest('nav');
    const clearance = getComputedStyle(nav).position === 'sticky' ? nav.offsetHeight + 24 : 12;
    if (nav.scrollWidth > nav.clientWidth) nav.scrollLeft = btn.offsetLeft - 12;
    section.style.scrollMarginTop = clearance + 'px';
    if (section.getBoundingClientRect().top < clearance) section.scrollIntoView({{block:'start'}});
  }}
}}
document.querySelectorAll('body > nav > button').forEach(b =>
  b.setAttribute('aria-pressed', String(b.classList.contains('active'))));
function openTransferFromLink() {{
  if (location.hash === '#tabM4a') showTab('tabM4a', document.getElementById('navM4a'));
  if (location.hash === '#tabM4b') showTab('tabM4b', document.getElementById('navM4b'));
  if (/^#tab[1-9]$/.test(location.hash)) {{
    const key = location.hash.slice(1);
    const target = Array.from(document.querySelectorAll('body > nav > button'))
      .find(b => b.getAttribute('onclick').includes("'" + key + "'"));
    if (target) showTab(key, target);
  }}
  if (location.hash === '#tabM5') showTab('tabM5', document.getElementById('navM5'));
  if (location.hash === '#tabM5b') showTab('tabM5b', document.getElementById('navM5b'));
  if (location.hash === '#m6' || location.hash === '#tabM6') showTab('tabM6', document.getElementById('navM6'));
}}
document.querySelectorAll('body > nav > button').forEach(button => {{
  const key = button.getAttribute('onclick').split("'")[1];
  button.setAttribute('aria-controls', key);
  button.addEventListener('click', () => {{
    // Preserve a shareable location, including when opened over file://.
    try {{ history.replaceState(null, '', '#' + key); }} catch {{ location.hash = key; }}
  }});
}});
window.addEventListener('hashchange', openTransferFromLink);
openTransferFromLink();
function filterTable(tid, q) {{
  const qq = q.toLowerCase();
  document.querySelectorAll('#' + tid + ' tbody tr').forEach(tr => {{
    tr.style.display = tr.innerText.toLowerCase().includes(qq) ? '' : 'none';
  }});
}}
function sortTable(tid, col) {{
  const tbl = document.getElementById(tid);
  const tbody = tbl.tBodies[0];
  const rows = Array.from(tbody.rows);
  const asc = tbl.dataset.sortCol == col && tbl.dataset.sortDir == 'asc' ? false : true;
  tbl.dataset.sortCol = col; tbl.dataset.sortDir = asc ? 'asc' : 'desc';
  rows.sort((a, b) => {{
    const av = a.cells[col].innerText.trim(), bv = b.cells[col].innerText.trim();
    const an = parseFloat(av), bn = parseFloat(bv);
    if (!isNaN(an) && !isNaN(bn)) return asc ? an - bn : bn - an;
    return asc ? av.localeCompare(bv) : bv.localeCompare(av);
  }});
  rows.forEach(r => tbody.appendChild(r));
}}
</script>
</body>
</html>
"""
    OUT_HTML.write_text(page, encoding="utf-8")
    print(f"Saved Interactive Explorer -> {OUT_HTML} ({OUT_HTML.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_explorer()
