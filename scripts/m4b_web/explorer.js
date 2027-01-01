(function offline(){
  "use strict";
  const $ = id => document.getElementById(id);
  const data = JSON.parse($("m4b-data").textContent);
  const body = $("atlas-body");
  const read = file => JSON.parse(data.files[file]);
  const pilot = read("m4b_gf_replay.json");
  const reference = read("m4b_atlas_scaling_stats.json");
  const replay = read("m4b_retime/m4b_atlas_scaling_stats.json");
  const key = "SMFVI_GF";
  const methods = [...new Set(reference.trials.map(r => r.method))];
  const names = {SMFVI_GF:"SMFVI-GF", Original_SMFVI:"Original SMFVI"};
  const method = name => names[name] || name;
  const clock = r => r.wall_clock_sec.toFixed(3);
  const memory = r => r.peak_rss_gib.toFixed(3);
  const load = r => `${r.loadavg_1m.toFixed(2)} / ${r.active_python_procs}`;
  const flag = r => r.parallel_contention_detected ? "Flagged" : "Clear";
  const tag = r => r.status === "completed" ? "" : r.status === "timeout" ? "T" :
    ({preflight:"G", host_pressure:"P", watchdog:"R"})[r.guard] || "F";
  const cell = (s,name,n) => s.trials.find(r => r.method === name && r.n === n);
  const table = (titles, rows) => `<table><thead><tr>${titles.map(x=>`<th scope="col">${x}</th>`).join("")}</tr></thead><tbody>` +
    rows.map(row=>`<tr>${row.map(x=>`<td>${x}</td>`).join("")}</tr>`).join("") + "</tbody></table>";
  const list = rows => "<dl>"+rows.map(([k,v])=>`<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")+"</dl>";
  const series = [replay, reference];
  let current = 0, m = key, size = 250000;
  function detail(){
    const r = cell(series[current],m,size);
    const complete = r.status === "completed";
    const phase = r.phase_seconds || {};
    $("atlas-detail").innerHTML = `<div class="eyebrow">${method(m)} &nbsp; / &nbsp; ${size/1000}k</div>
      <div class="number">${complete ? clock(r)+" s" : "Stop "+tag(r)}</div>
      <p>${complete ? "Fit wall time excludes imports and synthetic generation." : r.reason}</p>`+
      list([["Process wall",r.process_wall_clock_sec.toFixed(3)+" s"],["Peak RSS",memory(r)+" GiB"],
        ["Launch load / other Python",load(r)],["Contention",flag(r)],
        ["Intra / inter-op",`${r.threads ?? "–"} / ${r.interop_threads ?? "–"}`],
        ...(r.required_gib ? [["Allocation floor",r.required_gib.toFixed(2)+" GiB"]] : []),
        ...(r.watchdog_stop_sec ? [["Stop signal",r.watchdog_stop_sec.toFixed(3)+" s"]] : []),
        ...(r.training ? [["Training",phase.training.toFixed(3)+" s"], ["Spot visits",r.training.spot_visits.toLocaleString("en-US")],
            ["C2-NL maximum",r.c2nl_max_abs_error.toExponential(3)],["Finite H₀ / H₁",`${r.ph.h0_finite} / ${r.ph.h1_finite}`]]:[])])+
        `<p class="foot">Input SHA-256</p><code>${r.input_sha256 || "Stopped before input hashing"}</code>`;
    body.querySelectorAll("[data-trial]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.trial===m && +b.dataset.size===size)));
  }
  function scaling(){
    const s = series[current];
    const rows = [pilot,reference,replay].map((d,i)=>{
      const r=cell(d,key,250000);
      return [["Pilot","Guarded","Replay"][i],clock(r),memory(r),load(r),flag(r)];
    });
    const product = methods.map(name=>`<span class="rowhead">${method(name)}</span>`+
      s.sizes.map(n=>{
        const r=cell(s,name,n), stopped=tag(r);
        const label=stopped || clock(r)+" s";
        const sub=stopped ? "stop" : memory(r);
        return `<button data-trial="${name}" data-size="${n}" class="${stopped?"stop":""}"
          aria-label="${method(name)}, ${n} spots, ${label}${stopped?" stopped":", "+sub+" GiB"}, ${flag(r)}">
          <strong>${label}${r.parallel_contention_detected?"†":""}</strong><small>${sub}</small></button>`;
      }).join("")).join("");
    body.innerHTML = `<div class="atlas-controls"><div><h3>Six methods on identical synthetic inputs</h3>
        <p>One worker at a time. Each completed cell shows fit seconds above peak GiB.</p></div>
        <label>Measurement series<select id="atlas-series"><option value="0">Idle-gated replay</option>
        <option value="1">Original guarded trials</option></select></label></div>
      <div class="paired"><div class="sheet">
        <div class="matrix"><span>Spots</span>${s.sizes.map(n=>`<span>${n/1000}k</span>`).join("")}${product}</div>
        <p class="foot"><b>G</b> &nbsp;Known allocation above 8 GiB &nbsp; · &nbsp; <b>P</b> &nbsp;Host memory pressure &nbsp; · &nbsp; <b>T</b> &nbsp;180 s process deadline</p>
        <p class="foot">R denotes the sampled RSS cap. F denotes worker failure. † marks contention. A preflight bound is never a measured peak. Stopped trials have no completed fit time.</p>
        <p class="foot">${s.trials.filter(r=>r.status==="completed").length} of 24 fits completed. Methods used different training budgets. Compare feasibility only.</p>
      </div><div id="atlas-detail" class="sheet tint" aria-live="polite"></div></div>
      <div class="sheet wide"><h3>SMFVI-GF at 250,000 synthetic spots</h3>
      ${table(["Series","Fit (s)","RSS (GiB)","Load / Python","Flag"],rows)}
      <p class="foot">Load is the one-minute average at launch. Python counts the peak number of other active Python processes. The flag trips at a launch load of ${s.hardware.cores} or any detected active peer. A clear flag does not guarantee exclusive hardware.</p>
      <p class="foot">The replay kept the first unflagged attempt for each cell. The source JSON also records ${replay.replay.excluded_attempts.length} excluded attempts. The first SpaMosaic 250k pilot was manually stopped. Earlier host stops are available below.</p></div>`;
    $("atlas-series").value=String(current);
    $("atlas-series").onchange=e=>{current=+e.target.value;scaling();$("atlas-series").focus();};
    body.querySelectorAll("[data-trial]").forEach(b=>b.onclick=()=>{m=b.dataset.trial;size=+b.dataset.size;detail();});
    detail();
  }
  function real(){
    const x = read("real_gate/xenium.json"), p = read("real_gate/protein.json"), f = x.fit;
    const stops = Object.keys(data.files).filter(k=>k.startsWith("real_gate/xenium_host_stop"));
    const rows = p.sections.map(s=>{
      const a=s.alignment, r=a.within_tile_r;
      return [s.section.slice(5),r.gf.toFixed(3),r.pca.toFixed(3),r.coordinates_depth.toFixed(3),a.shuffle_p95.toFixed(3)];
    });
    body.innerHTML=`<div class="paired"><div class="sheet">
      <div class="eyebrow">RNA only &nbsp; / &nbsp; ${p.passed?"alignment criterion passed":"alignment criterion failed"}</div>
      <h3>Can the embedding predict unseen protein measurements?</h3>
      <p>Mean within-tile correlation across ${p.sections[0].alignment.channels} channels. A ridge readout trained on spatially separate protein labels. GF and PCA saw RNA across the full section.</p>
      ${table(["Tissue","GF","PCA","Position + depth","Shuffle 95%"],rows)}
      <p>Each section required positive GF correlation above the 95th percentile of ${p.shuffles} local shuffles. The position and depth control and PCA both exceeded GF in spleen and tonsil. These reused sections cannot establish generalization to new donors.</p>
      <p class="foot">Protein check ${clock(p)} s / ${memory(p)} GiB · ${flag(p)}. A single section gives a trivially zero C2-NL residual.</p>
      </div><div class="sheet tint"><div class="eyebrow">Xenium &amp; Xenium MT &nbsp; / &nbsp; ${x.passed?"passed":"failed"}</div>
      <div class="number">${f.n.toLocaleString("en-US")} cells</div>
      <p>Two breast datasets, equal sampling and separate coordinate frames. Section identity defines the two reference levels.</p>
      ${list([["Shared genes",f.genes],["Fit wall",clock(f)+" s"],["Audit job",clock(x)+" s"],
        ["Peak RSS",memory(x)+" GiB"],["Contention",flag(x)],["C2-NL maximum",f.c2nl_max_abs_error.toExponential(3)],
        ["Visits",f.training.spot_visits.toLocaleString("en-US")]])}
      <p><strong>Unstable training.</strong> The mean objective rose from ${f.training.loss_first.toFixed(3)} to ${Math.round(f.training.loss_last).toLocaleString("en-US")}. The alignment term rose sharply in epoch 8 and dominated the final loss in an exact repeat. The pass covers execution and centring only.</p>
      <p class="foot">The residual checks decoder centering. Section identity can include biology. ${stops.length} earlier host-pressure stop(s) retained in the source files.</p></div></div>`;
  }
  function save(blob,filename){
    const a=document.createElement("a");
    a.href=URL.createObjectURL(blob);a.download=filename;
    document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(a.href),1500);
  }
  function figure(){
    body.innerHTML=`<div class="atlas-controls"><h3>Figure 11 · Scaling and real-data checks</h3>
        <div><button class="atlas-save" data-export="pdf">Save PDF</button> <button class="atlas-save" data-export="svg">Save SVG</button></div></div>
        <img src="data:image/svg+xml;base64,${data.figure.svg}" alt="Synthetic GF fit time and memory, competitor outcomes, Xenium and held-protein results"/>`;
    body.querySelectorAll("[data-export]").forEach(b=>b.onclick=()=>{
      const ext=b.dataset.export;
      const bytes=Uint8Array.from(atob(data.figure[ext]),c=>c.charCodeAt(0));
      save(new Blob([bytes],{type:ext==="pdf"?"application/pdf":"image/svg+xml"}),"fig11_m4b_atlas_scaling."+ext);
    });
  }
  const nav=document.querySelectorAll("#m4b [data-atlas]");
  nav.forEach(b=>b.onclick=()=>{
    nav.forEach(other=>other.setAttribute("aria-pressed",String(other===b)));
    ({scaling,real,figure})[b.dataset.atlas]();
  });
  for(const filename of Object.keys(data.files)) $("atlas-source").add(new Option(filename,filename));
  $("atlas-download").onclick=()=>{
    const source=$("atlas-source").value;
    save(new Blob([data.files[source]],{type:source.endsWith(".csv")?"text/csv":"application/json"}),source.replaceAll("/","_"));
  };
  scaling();
})();
