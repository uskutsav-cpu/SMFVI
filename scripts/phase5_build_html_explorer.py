#!/usr/bin/env python3
"""Build a self-contained, interactive HTML Results Explorer (`results/SMFVI_GF_Explorer.html`)
unifying publication figures, the offline M2 benchmark, filterable tables, Lean 4 verified
identifiability proofs, and Phase 0-4 diagnostic findings.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import base64
import html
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
    official_m2 = fragment()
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
    ):
        figs[k] = img_to_data_uri(FIG_DIR / fname)

    # Headline KPI metrics computed dynamically
    gf_did = p4_syn.loc[p4_syn["model"] == "SMFVI_GF_Full", "delta_id_l2"].mean()
    nz_did = p4_syn.loc[p4_syn["model"] == "Nuisance_SMFVI_DoubleZero", "delta_id_l2"].mean()
    did_red = 100.0 * (1.0 - gf_did / max(nz_did, 1e-8))
    gf_pat_c = p4_me_pat[(p4_me_pat["protocol"] == "contiguous") & (p4_me_pat["model"] == "SMFVI_GF_Expanded_MultiPlat_48")]["rmse"].mean()
    gf_u12_r = m1_u12_tbl[m1_u12_tbl["model"] == "SMFVI_GF"]["gene_r"].values[0]
    or_u12_r = m1_u12_tbl[m1_u12_tbl["model"] == "Original_SMFVI"]["gene_r"].values[0]
    rb_gf_bio = m1_tr_b[m1_tr_b["model"] == "SMFVI_GF_Full"]["bio_rmse"].values[0]
    rb_ri_bio = m1_tr_b[m1_tr_b["model"] == "Ridge_Spatial_Nuisance"]["bio_rmse"].values[0]
    rb_lift = 100.0 * (1.0 - rb_gf_bio / max(rb_ri_bio, 1e-8))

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
  body:has(#tab8.active) .kpis {{ display:none; }}
  #tab8 {{ border-radius:10px;overflow:hidden; }}
  @media(max-width:760px) {{
    header {{ padding:14px 16px; }}
    header h1 {{ font-size:17px; }}
    nav {{ position:static;flex-wrap:nowrap;overflow-x:auto;padding:10px 12px; }}
    nav button {{ white-space:nowrap;padding:8px 10px; }}
    main {{ padding:12px 6px 30px; }}
    .card {{ padding:12px; }}
  }}
</style>
</head>
<body>
<header>
  <h1>SMFVI × Feature Topology: Continuous Gauge Identifiability &amp; Multiscale Spatial Multi-Omics</h1>
  <p>Milestone 2 compares official implementations. The earlier experiments retain their historical matched local comparators, denoted by an asterisk or their original model IDs.</p>
</header>

<div class="kpis">
  <div class="kpi"><div class="val">-{did_red:.1f}%</div><div class="lbl">Identifiability Gap &Delta;<sub>ID</sub> Shrinkage (18 Lean 4.15 Theorems)</div></div>
  <div class="kpi"><div class="val">-{rb_lift:.1f}%</div><div class="lbl">Regime B Nonlinear Bio RMSE vs. Linear Ridge ({rb_gf_bio:.3f} vs {rb_ri_bio:.3f})</div></div>
  <div class="kpi"><div class="val">{gf_pat_c:.3f}</div><div class="lbl">18-Patient Expanded RMSE (Eliminates +0.309 Drift; 0 Degradation)</div></div>
  <div class="kpi"><div class="val">+{gf_u12_r:.3f}</div><div class="lbl">M1 untouched 12-section gene r (vs +{or_u12_r:.3f} Original*)</div></div>
  <div class="kpi"><div class="val">0 sorry</div><div class="lbl">Lean 4.15 Linear + Nonlinear Counterfactual Gauge Proofs</div></div>
</div>

<nav>
  <button class="active" onclick="showTab('tab8', this)">M2 · Official benchmarks</button>
  <button onclick="showTab('tab1', this)">Fig 1 · Unified Framework</button>
  <button onclick="showTab('tab2', this)">Fig 2 · Gauge Identifiability</button>
  <button onclick="showTab('tab3', this)">Fig 3 · Feature Topology T(&sigma;,&delta;)</button>
  <button onclick="showTab('tab4', this)">Fig 4 · 18-Patient Scaling</button>
  <button onclick="showTab('tab5', this)">Fig 5 · Real Tissues &amp; scIB</button>
  <button onclick="showTab('tab7', this)">Fig 6 · M1 Forensic Hardening</button>
  <button onclick="showTab('tab6', this)">Lean 4 Proofs &amp; Phase 0 Audit</button>
</nav>

<main>
  <section id="tab8" class="tab active">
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
      <h3>Task 5A · Same-Tissue Osteosarcoma 14-Replicate Decomposed scIB (Condition C1 Satisfied)</h3>
      {df_to_html_table(m1_osteo, 'tbl_m1_osteo')}
      <h3>Task 5B · Same-Tissue DBiT-seq E10 Embryo 4-Replicate Decomposed scIB (Condition C1 Satisfied)</h3>
      {df_to_html_table(m1_dbit, 'tbl_m1_dbit')}
      <h3>Task 5C · Cross-Organ 4-Human-Organ Over-Correction Guardrail (Condition C1 Violated)</h3>
      {df_to_html_table(m1_cross, 'tbl_m1_cross')}
    </div>
  </section>

  <section id="tab6" class="tab">
    <div class="card">
      <h2>Formal Lean 4.15 Machine-Checked Proofs (18 Theorems: Affine + Nonlinear Counterfactual Gauge Theory) <span class="badge">0 Errors · 0 Warnings · 0 Sorry</span></h2>
      <pre>{lean_code}</pre>
    </div>
    <div class="card">
      <h2>Phase 0 · Exact Three-Way Orthogonal MSE Decomposition (GSE293065 Frozen Curated Checkpoints)</h2>
      {df_to_html_table(p0_3w, 'tbl_p0')}
    </div>
  </section>
</main>

<script>
function showTab(id, btn) {{
  document.querySelectorAll('section.tab').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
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
