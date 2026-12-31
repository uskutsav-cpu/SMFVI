(() => {
  "use strict";
  const root = document.getElementById("m4a");
  const data = JSON.parse(document.getElementById("m4a-data").textContent);
  const el = name => document.getElementById("m4a-" + name);
  const fmt = (x, n=3) => x == null ? "—" : x.toFixed(n).replace(/^-/, "−");
  const int = n => n.toLocaleString("en-US");
  const pct = x => x == null ? "—" : fmt(x * 100, 1) + "%";
  const sci = x => x === 0 ? "0" : x.toExponential(2).replace("e-", "e−");
  const mean = (rows, key) => rows.reduce((sum, row) => sum + row[key], 0) / rows.length;
  const med = (rows, key) => rows.map(r => r[key]).sort((a,b) => a-b)[Math.floor(rows.length/2)];
  const esc = x => String(x).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
  const labels = {
    SMFVI_GF:"Canonical GF", M1_C1_latent:"M1 C1 latent", SMFVI_GF_GlobalHSIC_0_35:"Global HSIC (0.35)",
    global_plus_readout:"Global HSIC + readout", companion_pca:"Protein PCA", api_defaults:"API defaults",
    SMFVI_GF_Laplacian:"GF + Laplacian", SpaMosaic:"SpaMosaic (M2)"
  };
  const models = ["SMFVI_GF", "M1_C1_latent", "SMFVI_GF_GlobalHSIC_0.35"];
  const modelLabel = name => labels[name.replace(".", "_")];
  const metricLabels = {
    rmse:"RMSE ↓", gene_r:"Spatial r ↑", local_within_tile_r:"Within-tile r ↑",
    fine_gene_r:"Fine r ↑", fine_h1_w1:"H₁ distance ↓", fine_energy_ratio:"Fine energy"
  };
  const metrics = Object.keys(metricLabels);
  const state = {
    view:"scaling", axis:"spots", value:100000, response:"core_wall_s", seed:59, time:2, rho:.8,
    dataset:"HumanCITE", section:"untouched", metric:"rmse"
  };
  const initialFile = {scaling:"scaling_runs", accuracy:"equivalence", c1:"integration_runs",
                       paired:"paired_tests", figure:"scaling_summary"};
  const names = {HumanCITE:"Human CITE · four organs", DBiT:"DBiT · four replicates", Osteo:"Osteosarcoma · 14 serial sections"};
  function select(id, title, items) {
    return `<label>${title}<select id="m4a-${id}" data-setting="${id}">` +
      items.map(([value,text]) => `<option value="${esc(value)}"${value === state[id] ? " selected" : ""}>${esc(text)}</option>`).join("") +
      "</select></label>";
  }
  function toolbar(title, intro, controls) {
    return `<div class="toolbar"><div><h3>${title}</h3><p>${intro}</p></div><div class="row">${controls}</div></div>`;
  }
  function table(id, name, cols, rows, chosen=-1) {
    return `<div class="grid" tabindex="0" role="region" aria-label="${esc(name)}"><table id="m4a-${id}" aria-label="${esc(name)}">
      <thead><tr>${cols.map(x => `<th scope="col">${x}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((row,i) => `<tr${i === chosen ? ' class="chosen"' : ''}>${row.map(cell => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody>
      </table></div>`;
  }
  const block = (title, content, caption="") => `<div class="block"><h4>${title}</h4>${content}<p class="caption">${caption}</p></div>`;
  const note = (text, warn=false) => `<div class="aside${warn ? " warn" : ""}">${text}</div>`;
  const list = rows => "<dl>" + rows.map(([k,v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("") + "</dl>";
  const pass = ok => ok ? '<span class="pass">Pass</span>' : '<span class="fail">Miss</span>';

  // The same measured rows feed the plot, its accessible table and the selection details.
  function plot({points, title, xLabel, yLabel, logX=false, selected, ref=false, threshold=null, ticks}) {
    const X = logX ? Math.log10 : x => x;
    const x = v => 70 + (X(v)-X(points[0].x)) / (X(points.at(-1).x)-X(points[0].x)) * 460;
    const last = points.at(-1);
    const reference = p => last.y * p.x / last.x;
    const all = points.flatMap(p => [p.y, p.low || p.y, p.high || p.y, ref ? reference(p) : p.y]);
    const lower = Math.floor(Math.log10(Math.min(...all)));
    const upper = Math.ceil(Math.log10(Math.max(...all)));
    const y = v => 245 - 207 * (Math.log10(v)-lower) / (upper-lower || 1);
    const line = (u,v,a,b,style) => `<line x1="${u}" y1="${v}" x2="${a}" y2="${b}" ${style}/>`;
    let svg = `<svg viewBox="0 0 568 303" role="${ref ? "group" : "img"}" aria-label="${esc(title)}" font-family="system-ui,sans-serif" fill="#425f66" font-size="13">
      <title>${esc(title)}</title><text x="70" y="23" font-size="13" font-weight="600">${esc(yLabel)} · log scale</text>`;
    for(let i=lower; i<=upper; i+=Math.max(1, Math.ceil((upper-lower)/6))){
      const pos = y(10**i);
      svg += line(70,pos,530,pos,'stroke="#d7e2e2"') +
        `<text x="60" y="${pos+4}" text-anchor="end">${i < -3 ? "1e"+i : Math.pow(10,i)}</text>`;
    }
    if(ref) svg += line(70,y(reference(points[0])),530,y(last.y),'stroke="#a34420" stroke-width="2" stroke-dasharray="6 5"');
    if(threshold) {
      svg += line(70,y(threshold),530,y(threshold),'stroke="#a34420" stroke-width="1.6" stroke-dasharray="6 5"') +
        `<text x="530" y="${y(threshold)-8}" text-anchor="end" fill="#913c23">10⁻¹⁰</text>`;
    }
    if(points[0].low) {
      const band = [...points.map(p => [x(p.x),y(p.high)]), ...points.slice().reverse().map(p => [x(p.x),y(p.low)])];
      svg += `<polygon points="${band.join(" ")}" fill="#006856" opacity=".17"/>`;
    }
    svg += `<polyline points="${points.map(p => [x(p.x), y(p.y)]).join(" ")}" fill="none" stroke="#006856" stroke-width="2.8"/>`;
    for(const p of points){
      if(!ticks || ticks.includes(p.x)) svg += `<text x="${x(p.x)}" y="268" text-anchor="middle">${p.label}</text>`;
      if(ref) svg += `<g id="m4a-point-${p.x}" data-point="${p.x}" role="button" tabindex="0" aria-current="${p.x===selected}" aria-label="Inspect ${esc(p.tip)}">
        <title>${esc(p.tip)}</title><circle class="target" cx="${x(p.x)}" cy="${y(p.y)}" r="14" fill="transparent"/>`;
      if(p.x === selected) svg += `<circle cx="${x(p.x)}" cy="${y(p.y)}" r="10" fill="none" stroke="#006856" stroke-width="1.6"/>`;
      svg += `<circle cx="${x(p.x)}" cy="${y(p.y)}" r="5" fill="${p.x === selected ? "#142f38" : "#006856"}" stroke="white" stroke-width="1.5"><title>${esc(p.tip)}</title></circle>`;
      if(ref) svg += "</g>";
    }
    return svg + `<text x="294" y="295" text-anchor="middle" font-weight="600">${esc(xLabel)}</text></svg>`;
  }

  function scaling(){
    const byN = state.axis === "spots";
    const grid = data.scaling_summary.filter(r => byN ? r.k === 20 : r.spots === 25000);
    const selected = grid.find(r => r[state.axis] === state.value);
    const raw = data.scaling_runs.filter(r => r.k === selected.k && r.spots === selected.spots);
    const labels = {core_wall_s:"Build + heat (s)", heat_wall_s:"Heat only (s)", total_wall_s:"Five stages (s)",
      core_cpu_s:"Build + heat CPU (s)", graph_bytes:"Graph storage (MiB)", peak_rss_mib:"Peak process RSS (MiB)"};
    const k = state.response;
    const fit = data.scaling_fits.find(r => r.axis === state.axis && r.metric === k);
    const scale = k === "graph_bytes" ? 2**20 : 1;
    const unit = k.endsWith("_s") ? "s" : "MiB";
    const measure = v => fmt(v / scale, unit === "s" ? 4 : 2) + " " + unit;
    const points = grid.map(r => ({
      x:r[state.axis], y:r[k]/scale, label:byN ? r.spots/1000 : r.k,
      low:r[k+"_p25"] ? r[k+"_p25"]/scale : undefined, high:r[k+"_p75"] ? r[k+"_p75"]/scale : undefined,
      tip:`${int(r.spots)} spots, k = ${r.k} · ${measure(r[k])}`
    }));
    const controls = select("axis", "Vary", [["spots","Spots at k = 20"],["k","k at 25,000 spots"]]) +
      select("response", "Measure", Object.entries(labels)) +
      select("value", byN ? "Spots" : "Neighbors", grid.map(r => [r[state.axis],int(r[state.axis])]));
    const title = int(selected.spots) + " spots · k = " + selected.k;
    const chart = plot({points,title:labels[k] + " by " + state.axis,xLabel:byN ? "Spots (thousands, log scale)" : "Neighbors per spot",
      yLabel:labels[k],logX:byN,selected:state.value,ref:true,ticks:byN ? [1000,2500,5000,10000,25000,50000,100000] : null});
    return toolbar("Measured scaling", "55 fresh processes · five seeds at each setting", controls) +
      `<div class="split"><div class="sheet"><h4>${labels[k]}</h4>${chart}
        <p>Choose a point to inspect its five runs. The green line shows medians${points[0].low ? " and the band spans the middle 50%" : ""}. The dashed line is proportional to ${byN ? "N" : "k"} through the final median.</p></div>
        <div class="sheet readings"><div><h4>${title}</h4><div class="big" id="m4a-reading">${measure(selected[k])}</div>
        <p>Median · ${labels[k]}</p></div>
        ${list([["Stored entries",int(selected.nnz)],["CSR + degrees",fmt(selected.graph_bytes/2**20,2)+" MiB"],
          ["Peak process RSS",fmt(selected.peak_rss_mib,1)+" MiB"],["Max heat error",sci(Math.max(...raw.map(r=>r.oracle_max_abs)))],
          ["Max gradient error",sci(Math.max(...raw.map(r=>r.gradient_max_abs)))],
          ["Log–log slope",fmt(fit.exponent)],["Linear fit R²",fmt(fit.linear_r2,4)]])}
        <p>Both fits use all ${fit.points} medians with a free intercept. The peak includes the interpreter and model. Graph storage counts arrays directly.</p></div></div>` +
      block(title + " · individual runs",table("timings", "Time and memory by seed",
        ["Seed","Build (s)","Heat (s)","Forward (s)","Trace (s)","Adjoint (s)","Sum (s)","Peak (MiB)"],
        raw.map(r => [r.seed, ...["build","heat","readout","trace","adjoint","total"].map(p=>fmt(r[p+"_wall_s"],4)),fmt(r.peak_rss_mib,1)])),
        "Sum and peak exclude the final independent matrix exponential check on all 24 channels. Times also exclude startup, data synthesis and warm-up. Wall time can vary with system load.") +
      note("The operator acts on every spot. The run includes k-nearest-neighbor search, degree-24 heat at t = 2 on 24 channels, a fixed-weight GF forward pass, nine trace estimates and a four-channel gradient check. Training, C1 overlap search and persistent homology are outside these timings.") +
      block("Return probability by diffusion scale",table("returns","Trace estimates at the selected size",
        ["τ","Median return","Median probe SE","Median spectral dimension"],
        [...new Set(data.scaling_returns.map(r=>r.tau))].map(t=>{
          const rows = data.scaling_returns.filter(r=>r.spots===selected.spots && r.k===selected.k && r.tau===t);
          return [t,fmt(med(rows,"return_prob"),6),fmt(med(rows,"return_se"),6),fmt(med(rows,"spectral_dim"),4)];
        })),"The clipped lazy walk uses ρ = 0.8 and 32 probes at degree 64. SE estimates only sampling noise in the return probability.");
  }

  function accuracy(){
    const graphs = [...new Map(data.equivalence.map(r=>[r.seed,r.graph+" · "+int(r.spots)])).entries()];
    const times = [...new Set(data.equivalence.map(r=>r.time))];
    const controls = select("seed","Graph · spots",graphs) + select("time","Heat time",times.map(t=>[t,t])) +
      select("rho","Lazy walk ρ",[[.8,"0.8 · clipped"],[.5,"0.5 · polynomial"]]);
    const rows = data.convergence.filter(r=>r.seed===state.seed && r.time===state.time);
    const item = data.equivalence.find(r=>r.seed===state.seed && r.time===state.time);
    const estimates = data.spectral_accuracy.filter(r=>r.seed===state.seed && r.rho===state.rho);
    const points = rows.map(r=>({x:r.order,y:r.relative_fro,label:r.order,tip:`Degree ${r.order} · ${sci(r.relative_fro)}`}));
    const chart = plot({points,title:"Heat error versus polynomial degree",xLabel:"Chebyshev polynomial degree",
      yLabel:"Relative Frobenius error",threshold:1e-10,selected:32});
    return toolbar("Numerical agreement","Five small graphs and an independent walk on 100,000 spots",controls) +
      `<div class="split"><div class="sheet"><h4>Heat convergence at t = ${state.time}</h4>${chart}
      <p>Errors use the dense output norm as the denominator. The dashed line marks the 10⁻¹⁰ tolerance at degree 32.</p></div>
      <div class="sheet readings"><div><h4>Degree 32 · ${esc(item.graph)} · ${item.spots} spots</h4>
      <div class="big" id="m4a-reading">${sci(item.heat_relative_fro)}</div><p>Relative Frobenius error against the matrix exponential</p></div>
      ${list([["Normalized heat",sci(item.heat_max_abs)],["Random-walk heat",sci(item.walk_max_abs)],
        ["Directed one-step",sci(item.one_step_max_abs)],["Torch forward",sci(item.torch_max_abs)],
        ["Signal gradient",sci(item.gradient_max_abs)],["GF decoder",sci(item.decoder_max_abs)]])}
      <p>Values below the headline are maximum absolute differences. The decoder uses float32 and a 10⁻⁶ tolerance.</p></div></div>` +
      block("Heat truncation by degree",table("convergence","Chebyshev approximation and tail",
        ["Degree","Error / output norm","Error / input norm","Coefficient tail"],
        rows.map(r=>[r.order,sci(r.relative_fro),sci(r.input_relative),sci(r.coefficient_tail)]),rows.length-1),
        "The coefficient tail bounds the error divided by the input norm, up to roundoff. A displayed zero can reflect floating-point rounding.") +
      block("100,000 spots · independent random walk",table("walk","Full-size errors by heat time",
        ["Time","Max error","Relative error","Constant error","Weighted mean error","Float32 expert error"],
        data.full_heat.map(r=>[r.time,sci(r.walk_max_abs),sci(r.walk_relative_fro),sci(r.constant_max_abs),
          sci(r.stationary_mean_max_abs),sci(r.api_max_abs)]),data.full_heat.findIndex(r=>r.time===state.time)),
        "This separate grid uses seed 7, k = 20 and all 24 channels. The reference rebuilds the graph and applies a row-normalized matrix exponential. Degree-32 heat preserves constants and the degree-weighted mean up to roundoff. The public expert casts its output to float32.") +
      block("Spectral dimension · ρ = "+state.rho,table("spectrum","Dense and estimated spectral observables",
        ["τ","Exact return","Estimated return","Probe SE","Exact Dₛ","Full-basis Dₛ","32-probe Dₛ"],
        estimates.map(r=>[r.tau,fmt(r.exact_return,6),fmt(r.estimated_return,6),fmt(r.return_se,6),
                           fmt(r.exact_ds,5),fmt(r.polynomial_ds,5),fmt(r.estimated_ds,5)])),
        "The walk uses τ as its time variable, independently of the heat time above. The exact column uses dense eigenvalues. The full-basis column isolates polynomial error at degree 64.") +
      note("A clipped lazy-walk trace is a separate observable. At ρ = 0.8, clipping adds approximation error. Random probes add sampling error at either ρ. Probe SE applies to the estimated return probability alone.",true);
  }

  function c1(){
    const human = state.dataset === "HumanCITE";
    const summary = models.map(m=>data.integration_summary.find(r=>r.dataset===state.dataset && r.model===m));
    const active = summary[0];
    const measurements = data.integration_runs.filter(r=>r.dataset===state.dataset);
    const controls = select("dataset","Fully observed cohort", Object.entries(names));
    const columns = ["Embedding",human ? "Joint passes" : "Passes","Biology retained",...(human?["Marker R² retained"]:[]),
                     "Batch score","iLISI","ARI","NMI"];
    const row = r => [modelLabel(r.model),r.passes+"/5",pct(r.bio_retention),
      ...(human ? [pct(r.organ_marker_r2_retention)] : []),fmt(r.batch_score),fmt(r.ilisi),fmt(r.ari),fmt(r.nmi)];
    const heading = human ? "Each seed needs ≥90% shared biology and ≥85% marker R²." :
      "Each seed needs ≥90% shared biology. This cohort has no organ marker gate.";
    const small = human ? "Protein PCs enter the canonical readout in proportion to the unsupported fraction. The M1 latent already cleared the biology threshold, but missed the marker threshold for every seed. The new readout reduces batch mixing, ARI and NMI relative to that latent." :
      state.dataset==="Osteo" ? "One of the five seeds misses the preservation threshold. These data cover serial sections from seven donors." :
      "These four replicate sections have more shared support than the four human organs. Increased preservation coincides with a lower batch score.";
    const variants = human ? ["api_defaults","global_plus_readout","companion_pca"] : ["api_defaults"];
    const other = variants.map(name=>{
      const entries=data.integration_controls.filter(r=>r.dataset===state.dataset && r.control===name);
      const avg = {model:name,passes:entries.filter(r=>r.guardrail_pass).length};
      for(const k of ["bio_retention","batch_score","ilisi","ari","nmi"]) avg[k]=mean(entries,k);
      if(human) avg.organ_marker_r2_retention=mean(entries,"organ_marker_r2_retention");
      return row(avg);
    });
    const extra = block(human ? "What does the readout contribute?" : "Public API defaults",
      table("controls","Additional integration comparisons",columns,other),
      "The public constructor uses 64 hidden units and estimates overlap from its encoder inputs." +
      (human ? " A global-HSIC latent with the same readout misses the biology cutoff. Protein PCA alone passes both thresholds. A pass does not establish superior integration." : ""));
    return toolbar("C1 integration",heading,controls) +
      `<div class="split"><div class="sheet readings"><div><h4>Canonical GF · ${names[state.dataset]}</h4>
      <div class="big" id="m4a-reading">${active.passes} / 5 seeds pass</div><p>Each embedding has 16 dimensions and uses the same ${int(measurements[0].spots)} spots.</p></div>
      ${list([["Mean C1 overlap",fmt(active.mean_c1_overlap)],["Biology retained",pct(active.bio_retention)],
          ...(human ? [["Marker R² retained",pct(active.organ_marker_r2_retention)]] : []),["Batch score",fmt(active.batch_score)]])}</div>
      <div class="sheet"><h4>How to read the comparison</h4><p>${small}</p>
      <p>Each ratio uses unintegrated PCA on the same rows. Crossing 100% means the measure exceeds that reference. Biology uses six data-derived cluster labels.</p>
      <p>Canonical GF and the M1 latent share the same 96-unit encoder. The canonical row adds the companion-based readout. Global HSIC requires <code>c1_guardrail=False</code>.</p></div></div>` +
      block("Five-seed means",table("joint","C1 and global controls",columns,summary.map(row),0),
        "Pass counts apply the rule to individual seeds. Higher iLISI and batch scores indicate more mixing, which can remove organ differences.") +
      block("Canonical GF by seed",table("seeds","Preservation by seed",
        ["Seed","Result","Biology retained",...(human ? ["Marker R² retained","Organ purity"] : []),"Batch score","ARI","NMI"],
        measurements.filter(r=>r.model===models[0]).map(r=>[r.seed,pass(r.guardrail_pass),pct(r.bio_retention),
          ...(human ? [pct(r.organ_marker_r2_retention),fmt(r.organ_knn_purity)] : []),fmt(r.batch_score),fmt(r.ari),fmt(r.nmi)]))) +
      extra + note("The integration fit sees RNA and the measured companion. The readout uses no cluster labels or marker identities."+
        (human ? " The readout was designed after observing the marker failure here. Marker R² measures preservation on these same spots." : ""),true);
  }

  function paired(){
    const sections = [...new Map(data.paired_sections.map(r=>[r.tissue, r.tissue+" · "+r.set])).entries()];
    const groups = [["untouched","12 untouched sections"],["development","2 development sections"]];
    const grouped = groups.some(([id])=>id===state.section);
    const stratum = grouped ? state.section : data.paired_sections.find(r=>r.tissue===state.section).set;
    const controls = select("section","Ablation cohort or tissue",[...groups,...sections]) +
      select("metric","Primary endpoint",metrics.slice(0,4).map(k=>[k,metricLabels[k]]));
    const selectRows = r=>grouped ? r.set===state.section : r.tissue===state.section;
    const arms = (grouped ? data.paired_summary : data.paired_sections).filter(selectRows);
    const spa = data.spa.filter(selectRows);
    const ref = {model:"SpaMosaic"};
    for(const k of metrics) ref[k] = mean(spa,k);
    const keys = ["rmse","fine_gene_r","fine_h1_w1"];
    const delta = k=>arms.find(r=>r.model==="SMFVI_GF_Laplacian")[k]-arms.find(r=>r.model===models[0])[k];
    const signed = (x,n=6) => (x > 0 ? "+" : "") + fmt(x,n);
    const controlsTitle = grouped ? groups.find(([k])=>k===stratum)[1] : esc(state.section)+" · "+stratum;
    const tests = data.paired_tests.filter(r=>r.metric===state.metric);
    const drift = Math.max(...data.replay_errors.filter(r=>metrics.slice(0,4).includes(r.metric)).map(r=>r.archive_max_abs));
    const contrasts = data.laplacian_contrasts.filter(r=>r.set===stratum);
    const count = key=>contrasts.find(r=>r.metric===key).paired_runs;
    const tile = model=>data.patients.find(r=>r.protocol==="tile_holdout" && r.model===model).rmse;
    return toolbar("Paired reconstruction","142 matched runs per arm · 70 folds · two development sections kept separate",controls) +
      block(controlsTitle,table("arms","Default and Laplacian endpoints",["Model",...Object.values(metricLabels)],
        [...arms,ref].map(r=>[modelLabel(r.model),...metrics.map(k=>k==="fine_energy_ratio" ? pct(r[k]) : fmt(r[k],k==="fine_h1_w1" ? 4 : 6))]),0),
        "Arrows show the preferred direction. Lower H₁ Wasserstein distance indicates closer topology. Fine energy is relative to measured energy. Section means receive equal weight.") +
      note(`Adding 0.02 times the training-only Laplacian penalty changed ${keys.map(k=>metricLabels[k].slice(0,-2)+" by <b>"+signed(delta(k))+"</b>").join(", ")}. The default weight remains zero.`) +
      block((stratum==="untouched"?"Untouched":"Development")+" cohort · Laplacian minus default",
        table("contrasts","Section bootstrap contrasts",["Endpoint","Matched runs","Sections","Mean change","95% interval","Higher","Lower"],
          contrasts.map(r=>[metricLabels[r.metric],r.paired_runs,r.sections,signed(r.laplacian_minus_default),
            signed(r.ci95_low)+" to "+signed(r.ci95_high),r.higher,r.lower])),
        `Intervals use 10,000 section resamples. H₁ uses ${count("fine_h1_w1")} scheduled keys versus ${count("rmse")} for RMSE. These exploratory contrasts are separate from the Holm family.${stratum==="development" ? " Only two sections contribute here." : ""}`) +
      block("12 untouched sections · "+metricLabels[state.metric],table("comparisons","Paired comparisons with official models",
        ["Official family","Matched runs","GF","External","GF minus external","GF wins","Holm p"],
        tests.map(r=>[esc(r.family),r.paired_runs,fmt(r.gf_mean,5),fmt(r.external_mean,5),signed(r.gf_minus_method,5),r.gf_wins+"/12",fmt(r.p_holm,5)])),
        "These comparisons always use the 12 untouched sections. M4a replays GF against frozen M2 official fits. Undefined correlations are omitted pairwise. The family contains four endpoints × five families.") +
      note("All 142 default predictions match refits of the pre-M4a code. On E13 fold 3 both versions differ slightly from the archived scores. The largest change on a primary endpoint was "+sci(drift)+". All five seeds remain in the analysis.") +
      note(`SpaMosaic had a smaller H₁ distance on all 12 untouched sections. In the separate patient task, MEFISTO had lower within-slide tile RMSE (${fmt(tile("MEFISTO_GP"),4)}) than GF (${fmt(tile("SMFVI_GF_Expanded_MultiPlat_48"),4)}). See the official M2 benchmark for the full patient results.`,true);
  }

  function figure(){
    return toolbar("Figure 10","Save the original vector figure for full-resolution inspection.",
      '<button id="m4a-zoom" aria-expanded="false" aria-controls="m4a-figure">Enlarge</button><button class="action" data-format="svg">Save SVG</button><button class="action" data-format="pdf">Save PDF</button>') +
      `<div class="paper-frame" id="m4a-figure" role="region" aria-label="Zoomable Figure 10" tabindex="0">
        <img class="paper" width="1410" height="960" alt="Scaling in time, peak memory and graph storage, heat convergence and the joint cross-organ preservation rule" src="data:image/svg+xml;base64,${data.figure.svg}"></div>` +
      note("Panels A–D show time and storage on synthetic spatial grids. Panel E compares heat with a dense reference. Panel F shows all five seeds per model at the M1 settings and the region that passes both thresholds.");
  }

  const views = {scaling,accuracy,c1,paired,figure};
  const tableSize = new ResizeObserver(entries=>{
    for(const {target} of entries) target.classList.toggle("wide", target.scrollWidth > target.clientWidth + 1);
  });
  function render(restore){
    tableSize.disconnect();
    el("view").innerHTML = views[state.view]();
    root.querySelectorAll(".grid").forEach(grid=>tableSize.observe(grid));
    if(restore) document.getElementById(restore).focus({preventScroll:true});
  }
  function save(bytes,name,mime){
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([bytes],{type:mime}));
    link.download = name;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(()=>URL.revokeObjectURL(link.href),30000);
  }
  function changePoint(point,keyboard){
    state.value = Number(point.dataset.point);
    render(keyboard ? point.id : null);
  }
  root.addEventListener("keydown", event=>{
    const point = event.target.closest("[data-point]");
    if(point && (event.key==="Enter" || event.key===" ")){
      event.preventDefault();
      changePoint(point,true);
    }
  });
  root.addEventListener("click",event=>{
    const point = event.target.closest("[data-point]");
    if(point) return changePoint(point,false);
    const button=event.target.closest("button");
    if(!button) return;
    if(button.dataset.view){
      state.view = button.dataset.view;
      root.querySelectorAll("[data-view]").forEach(b=>b.setAttribute("aria-pressed",String(b===button)));
      el("file").value = initialFile[state.view]+".csv";
      render();
    } else if(button.id==="m4a-zoom"){
      const zoom = el("figure").classList.toggle("zoom");
      button.setAttribute("aria-expanded",String(zoom));
      button.textContent=zoom ? "Fit to width" : "Enlarge";
    } else if(button.dataset.format){
      const ext = button.dataset.format;
      const bytes = Uint8Array.from(atob(data.figure[ext]), c=>c.charCodeAt(0));
      save(bytes,"fig10_m4a_sparse_scaling."+ext,ext==="pdf"?"application/pdf":"image/svg+xml");
    } else if(button.id==="m4a-download"){
      const name = el("file").value;
      save(data.files[name],name,name.endsWith(".csv")?"text/csv;charset=utf-8":"application/json");
    }
  });
  root.addEventListener("change",event=>{
    const key=event.target.dataset.setting;
    if(!key) return;
    state[key] = typeof state[key] === "number" ? Number(event.target.value) : event.target.value;
    if(key==="axis") state.value = state.axis==="spots" ? 100000 : 20;
    render(event.target.id);
  });
  el("environment").textContent=data.env.cpu+"  ·  Single-thread CPU  ·  Offline results";
  for(const name of Object.keys(data.files)) el("file").add(new Option(name,name));
  el("file").value = initialFile.scaling+".csv";
  render();
})();
