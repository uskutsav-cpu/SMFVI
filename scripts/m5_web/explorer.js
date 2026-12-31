(() => {
  "use strict";
  const root = document.getElementById("m5");
  const el = id => document.getElementById("m5-" + id);
  const data = JSON.parse(el("data").textContent);
  const fmt = (x, d = 3) => Number(x).toFixed(d);
  const integer = x => x.toLocaleString("en-US");
  const set = (id, value) => { el(id).textContent = value; };
  const value = id => el(id).value;
  const num = id => Number(value(id));
  const listen = (names, fn, event = "change") =>
    names.split(" ").forEach(id => el(id).addEventListener(event, fn));
  const tag = (type, text) => {
    const x = document.createElement(type);
    if (text !== undefined) x.textContent = text;
    return x;
  };
  function options(id, choices, selected) {
    const select = el(id);
    select.replaceChildren();
    choices.forEach(item => {
      const [key, text] = Array.isArray(item) ? item : [item, item];
      select.add(new Option(text, key));
    });
    if (selected != null && [...select.options].some(o => o.value === String(selected))) {
      select.value = selected;
    }
    select.disabled = select.options.length === 1;
  }
  function facts(id, entries) {
    el(id).replaceChildren(...entries.flatMap(([a,b]) => [tag("dt", a), tag("dd", b)]));
  }
  function table(id, headers, rows) {
    const zone = el(id), t = tag("table"), head = t.createTHead().insertRow();
    t.setAttribute("aria-label", zone.closest("details").querySelector("summary").textContent);
    headers.forEach(name => {
      const th = tag("th", name); th.scope = "col"; head.append(th);
    });
    const body = t.createTBody();
    rows.forEach(row => {
      const tr = body.insertRow();
      row.forEach(value => { tr.insertCell().textContent = value; });
    });
    zone.tabIndex = 0;
    zone.replaceChildren(t);
  }
  const gf = "SMFVI_GF", ridge = "Panel_ridge";
  const names = {
    measured: "Measured", SMFVI_GF: "SMFVI-GF", Panel_ridge: "Panel ridge", SpaMosaic: "SpaMosaic",
    Certified_design_TSVD: "Truncated SVD", GF_no_graph: "GF without graph",
    Overlap_depth: "Overlap depth", Shuffled_source: "Shuffled source", Mean: "Constant mean"
  };
  const pretty = name => name.replace("GSE263333_E13", "E13 embryo").replace("humantonsil", "Human tonsil")
    .replace("humanspleen", "Human spleen").replace("xeniumMT_", "Xenium MT · ")
    .replace("xenium5K_", "Xenium 5K · ").replace("xenium_", "Xenium · ")
    .replace("visiumhd_", "Visium HD · ").replace("cytassist_", "CytAssist · ")
    .replace("visium_", "Visium · ").replace("STUDY_DONOR_", "Donor ").replace(/^./, c => c.toUpperCase());
  const switchers = [...root.querySelectorAll(".m5-switch button")];
  switchers.forEach(b => b.addEventListener("click", () => {
    switchers.forEach(other => {
      other.setAttribute("aria-pressed", String(other === b));
      document.getElementById(other.getAttribute("aria-controls")).hidden = other !== b;
    });
    if (b.getAttribute("aria-controls") === "m5-evidence") el("figure").src = "data:image/png;base64," + data.png;
  }));
  function save(name, content, mime) {
    const link = tag("a");
    link.download = name;
    link.href = URL.createObjectURL(new Blob([content], {type: mime}));
    root.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  root.querySelectorAll("[data-file]").forEach(button => button.addEventListener("click", () => {
    const key = button.dataset.file;
    if (key === "pdf") {
      save("fig8_m5_identifiability_resolution.pdf", Uint8Array.from(atob(data.pdf), c => c.charCodeAt(0)), "application/pdf");
    } else {
      save(key, data.files[key], key.endsWith(".csv") ? "text/csv" : "text/plain;charset=utf-8");
    }
  }));
  set("proof", data.files["IdentifiabilityResolution.lean"]);

  // Native sites are drawn directly, without interpolation or target-dependent crops.
  const palette = ["440154","472d7b","3b528b","2c728e","21918c","28ae80","5ec962","addc30","fde725"]
    .map(code => code.match(/../g).map(channel => parseInt(channel, 16)));
  const colors = Array.from({length: 257}, (_, i) => {
    const u = i / 32, j = Math.min(7, Math.floor(u)), a = u - j;
    return "rgb(" + palette[j].map((x, k) => Math.round((1-a)*x + a*palette[j+1][k])).join(",") + ")";
  });
  function correlation(x, y, rows) {
    const mean = a => rows.reduce((s,i) => s + a[i], 0) / rows.length;
    const a = mean(x), b = mean(y);
    let vx = 0, vy = 0, cov = 0;
    for (const i of rows) {
      vx += (x[i]-a)**2; vy += (y[i]-b)**2; cov += (x[i]-a)*(y[i]-b);
    }
    return vx*vy > 1e-18 ? fmt(cov / Math.sqrt(vx*vy)) : "constant";
  }
  const markerKeys = ["visiumhd_lung/VCAN", "xeniumMT_ovarian/MZB1", "xenium_colorectal/MS4A1",
    "GSE263333_E13/Myh3", "humantonsil/IGKC", "humantonsil/IGHG1", "humantonsil/CD74", "humanspleen/CD74"];
  options("marker", markerKeys.map(k => {
    const item = data.markers[k]; return [k, item.gene + " · " + pretty(item.slide)];
  }));
  let current;
  const compact = window.matchMedia("(max-width:680px)");
  function inspectSite() {
    const {item, rows, layers, points} = current;
    const j = num("position") - 1, index = rows[j], xy = item.xy[index];
    const texts = layers.map(layer => {
      const ctx = layer.canvas.getContext("2d");
      ctx.drawImage(layer.bg, 0, 0);
      ctx.beginPath(); ctx.arc(...points[j], 14, 0, 2*Math.PI);
      ctx.lineWidth = 8; ctx.strokeStyle = "#102633"; ctx.stroke();
      ctx.lineWidth = 4; ctx.strokeStyle = "white"; ctx.stroke();
      return names[layer.key] + " " + fmt(item.series[layer.key][index], 2);
    });
    const values = el("triptych").querySelector(".m5-site-values");
    values.replaceChildren(...layers.map(layer => {
      const pair = tag("div", names[layer.key]);
      pair.append(tag("b", fmt(item.series[layer.key][index], 2)));
      return pair;
    }));
    set("location", "#" + (index+1) + "  ·  (" + xy.map(v => fmt(v, 1)).join(", ") + ") µm" +
      (compact.matches ? "" : "   ·   " + texts.join("   ·   ")));
  }
  function renderMaps() {
    const item = data.markers[value("marker")];
    const rows = value("crop") === "local" ? item.crop : item.xy.map((_, i) => i);
    const dims = [0,1].map(k => {
      const v = rows.map(i => item.xy[i][k]);
      return [Math.min(...v), Math.max(...v)];
    });
    const span = Math.max(...dims.map(([low,high]) => high - low)) + 2 * item.pitch_um;
    const mid = dims.map(([low,high]) => (low + high) / 2);
    const scale = 730 / span;
    const points = rows.map(i => item.xy[i].map((v,k) => (v - mid[k]) * scale + (k ? 375 : 400)));
    const side = Math.max(1, scale * item.pitch_um);
    const length = [1000,500,200,100,50,20,10].find(v => v / span <= .29);
    const holder = el("triptych"), layers = [];
    holder.replaceChildren();
    const keys = ["measured", gf, value("reference")];
    set("map-title", item.gene + " · " + pretty(item.slide));
    set("map-note", integer(rows.length) + " positions  /  " + item.pitch_um + " µm  /  " + item.width + " shared genes");
    for (const key of keys) {
      const values = item.series[key];
      const box = tag("figure"), caption = tag("figcaption", names[key]);
      const sub = key === "measured" ? "Hidden during fit" : "View r = " + correlation(values, item.series.measured, rows);
      caption.append(tag("span", sub));
      const bg = tag("canvas"), canvas = tag("canvas");
      bg.width = canvas.width = bg.height = canvas.height = 800;
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", item.gene + ", " + names[key] + ", " + sub + ". Use the position slider below.");
      const ctx = bg.getContext("2d");
      ctx.fillStyle = "#edf1f2"; ctx.fillRect(0,0,800,800);
      rows.forEach((i, j) => {
        const [x,y] = points[j];
        const c = Math.max(0, Math.min(256, Math.round((values[i]+1.5)*256/3)));
        ctx.fillStyle = colors[c];
        const a = Math.round(x-side/2), b = Math.round(y-side/2);
        ctx.fillRect(a, b, Math.max(1,Math.round(x+side/2)-a), Math.max(1,Math.round(y+side/2)-b));
      });
      ctx.fillStyle = "#173541"; ctx.font = compact.matches ? "600 44px sans-serif" : "600 25px sans-serif";
      ctx.fillRect(30, 767, scale*length, 5);
      ctx.fillText(length + " µm", 45 + length*scale, compact.matches ? 785 : 778);
      canvas.addEventListener("click", event => {
        const rect = canvas.getBoundingClientRect();
        const x = (event.clientX - rect.left)*800/rect.width, y = (event.clientY - rect.top)*800/rect.height;
        let best = Infinity, choice = 0;
        points.forEach(([a,b],i) => {
          const d = (a-x)**2 + (b-y)**2;
          if (d < best) { best = d; choice = i; }
        });
        el("position").value = choice + 1;
        inspectSite();
      });
      layers.push({bg,canvas,key});
      box.append(caption,canvas); holder.append(box);
    }
    const values = tag("div"); values.className = "m5-site-values"; holder.append(values);
    const saved = current && current.item === item ? rows.indexOf(current.rows[num("position") - 1]) : -1;
    current = {item, rows, layers, points};
    el("position").max = rows.length;
    el("position").value = (saved >= 0 ? saved : Math.floor(rows.length/2)) + 1;
    inspectSite();
    const caption = item.study === "cross"
      ? "The target gene was masked before normalization, graph construction and training. The two assays share a specimen, with no pixel registration. Regions use only positions. All maps use 256 overlap genes and seed 101."
      : "These held-out query positions come from five guarded spatial folds. Training labels are exact sums from other 2 × 2 blocks. Each fold standardizes its own held-out truth only for scoring.";
    set("map-caption", caption + " View r compares the displayed positions only. The Real assays tab averages over the complete experiment.");
  }
  function changeMarker() {
    const item = data.markers[value("marker")];
    options("reference", Object.keys(item.series).filter(k => !["measured",gf].includes(k))
      .map(k => [k,names[k]]), value("reference") || ridge);
    options("crop", item.crop ? [["local","1,024-site region"],["full","All four regions"]] : [["full","All five folds"]]);
    renderMaps();
  }
  listen("marker", changeMarker);
  listen("reference crop", renderMaps);
  compact.addEventListener("change", renderMaps);
  listen("position", inspectSite, "input");
  el("export-map").addEventListener("click", () => {
    const {item,rows} = current, keys = Object.keys(item.series);
    const csv = [["site","fold","x_um","y_um",...keys].join(",")];
    rows.forEach(i => csv.push([i+1,item.fold[i],...item.xy[i],...keys.map(k => item.series[k][i])].join(",")));
    save([item.slide, item.gene, value("crop")].join("_") + ".csv", csv.join("\n") + "\n", "text/csv");
  });
  changeMarker();

  const metrics = {
    r:["Pearson r","Spatial correlation on log1p target counts, averaged over variable genes."],
    partial_r:["Depth-adjusted r","Both truth and prediction are residualized against log overlap depth."],
    within_r:["Within-block r","Local means are removed in 55 µm squares for cross-assay data, source blocks for coarsening and 200 µm squares in the donor control."],
    fine_r:["Fine r","A Jackson-damped filter isolates high graph frequencies above 0.5 on the coordinate-only Laplacian."],
    coarse_r:["Coarse r","A heat filter with time 4 emphasizes broad structure on the coordinate-only graph."],
    rmse_z:["Standardized RMSE","Lower is better. A prediction is never recalibrated using the target labels."],
    fine_amplitude:["Fine amplitude","Predicted high-pass norm divided by the observed norm. A value near 1 can still have the wrong spatial pattern."]
  };
  const studyNotes = {
    cross:"We evaluate four coordinate-selected regions in each of 15 fine assays. Five panel draws per assay are averaged within assay, then within each of six specimens. SpaMosaic was fit at width 256.",
    whole:"The three earlier fine-platform holdouts are rescored on all occupied positions, including sites with no observed panel counts. These sections overlap the main experiment.",
    coarsen:"E13 embryo, human tonsil and spleen use exact sums over training blocks. No query block contributes to the source. The five guarded folds are averaged within tissue.",
    donor:"In 25 sections from 18 donor groups, every section of the target donor is excluded from training. All 151 target genes are hidden across the entire section. This control uses the same spatial pitch on both sides."
  };
  options("metric", Object.entries(metrics).map(([k,v]) => [k,v[0]]));
  function results() {
    const study = value("study"), cut = num("width"), unit = value("unit"), metric = value("metric");
    const pooled = unit === "*";
    const view = (pooled ? data.summary : data.units).filter(row => row.study === study &&
      (study === "coarsen" ? row.factor : row.width) === cut && (pooled || row.unit === unit));
    const methods = [gf, ridge, "SpaMosaic", "Certified_design_TSVD", "GF_no_graph", "Overlap_depth",
      "Shuffled_source", "Mean"].filter(method => view.some(row => row.method === method));
    if (!view.length) return;
    const stats = view.find(r => r.method === gf);
    const lo = Math.min(0, ...view.map(row => row[metric]));
    const hi = Math.max(.02, ...view.map(row => row[metric]));
    const pad = (hi - lo) * .045, low = lo - pad, high = hi + pad;
    const x = n => (n-low)*100/(high-low);
    const intervals = pooled && (metric + "_lo") in stats;
    const unitLabel = study === "donor" ? "donors" : (study === "coarsen" ? "tissues" : "specimens");
    set("count", (pooled ? stats.n_units + " " + unitLabel : pretty(unit)) + "  /  " +
        stats.n_assays + (stats.n_assays === 1 ? " assay" : " assays") + "  /  " + stats.n_designs + " designs");
    set("result-title", metrics[metric][0] + " by method");
    const holder = el("rates");
    holder.replaceChildren();
    const header = tag("div"); header.className = "m5-rate";
    const scale = tag("span"); scale.className = "m5-key";
    scale.append(tag("span",fmt(low,2)),tag("span",fmt(high,2)));
    header.append(tag("span","Method"),scale,tag("span","Score"),tag("span",intervals ? "95% interval" : ""));
    holder.append(header);
    for (const method of methods) {
      const record = view.find(row => row.method === method);
      const score = record[metric], row = tag("div");
      row.className = "m5-rate";
      const track = tag("div"); track.className = "m5-track"; track.setAttribute("aria-hidden","true");
      const bar = tag("i"); bar.style.left = x(Math.min(0, score)) + "%";
      bar.style.width = Math.abs(x(score)-x(0)) + "%";
      bar.style.background = ({SMFVI_GF:"#00695f", Panel_ridge:"#3058a0", SpaMosaic:"#ab4724"})[method] || "#788e9b";
      const zero = tag("b"); zero.style.left = x(0)+"%"; track.append(bar, zero);
      const ci = intervals ? "[" + fmt(record[metric+"_lo"]) + ", " + fmt(record[metric+"_hi"]) + "]" : "";
      row.append(tag(method === gf ? "strong" : "span", names[method]), track, tag("span",fmt(score)), tag("span",ci));
      holder.append(row);
    }
    const delta = stats[metric] - view.find(r => r.method === ridge)[metric];
    set("reading","SMFVI-GF minus panel ridge is " + (delta>0 ? "+" : "") + fmt(delta) + " for this view. " +
      (intervals ? "Intervals resample " + unitLabel + " as whole units. Seeds and positions do not count as independent replicates." :
        "The primary paired analysis below is fixed to the six-specimen comparison at 256 shared genes."));
    set("study-note",studyNotes[study]);
    set("score-note",metrics[metric][1] + " A constant prediction receives zero correlation. Genes constant on the query rows are excluded for every method.");
  }
  function setStudy() {
    const study = value("study");
    const rows = data.units.filter(row => row.study === study);
    const factors = study === "coarsen";
    set("width-label",factors ? "Block side" : "Shared genes");
    const levels = [...new Set(rows.map(row => factors ? row.factor : row.width))].sort((a,b) => a-b);
    options("width", levels.map(n => [n, factors ? n + "×" : String(n)]), factors ? levels[0] : levels.at(-1));
    const units = [...new Set(rows.map(row => row.unit))].sort();
    options("unit", [["*","Equal-weight mean"], ...units.map(k => [k,pretty(k)])]);
    results();
  }
  setStudy();
  listen("study", setStudy);
  listen("width unit metric", results);
  table("tests", ["Baseline","Endpoint","Wins","Mean difference","95% interval","Exact p","Holm p"],
    data.paired_tests.map(row => [names[row.baseline],metrics[row.endpoint][0],row.wins+"/6",fmt(row.difference),
      "[" + fmt(row.ci_low) + ", " + fmt(row.ci_high) + "]",fmt(row.p_exact,5),fmt(row.p_holm,5)]));

  const patterns = {
    independent:"Each new row reveals a different independent contrast until the entire block is known. The threshold is q² − 1.",
    duplicated:"Each new contrast is read twice. The first copy can add information. Its duplicate can reduce noise, but contributes no new dimension.",
    attenuated:"All independent contrasts can be present while the last is attenuated by a factor of 50. The inverse amplifies noise.",
    blind:"After all but the final contrast have been seen, measurements repeat. That final contrast can vary without changing the data."
  };
  options("q",[1,2,3,4,5,6,7,8],4);
  function phase() {
    const q = num("q"), m = num("m"), family = value("family");
    const rows = data.phase[family + "/" + value("noise")];
    const [rank, exact, ok, gain, bound, error, minimax] = rows[(q-1)*65 + m];
    const start = rows.slice((q-1)*65,q*65).findIndex(v => v[1]);
    set("m-val",m);
    const cell = (i,j) => "x='" + (50+j*9) + "' y='" + (8+(8-i)*29) + "'";
    const grid = ["<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 652 292' role='img' aria-label='Block recovery, q from one to eight by zero to 64 additional measurements. Use the controls above to inspect cells.'>"];
    for (let i=1; i<=8; i++) {
      grid.push("<text x='39' y='" + (27+(8-i)*29) + "' font-size='14' text-anchor='end' fill='#304d5d'>" + i + "</text>");
      for(let j=0; j<=64; j++) {
        const [,identified,pass] = rows[(i-1)*65+j];
        const color = pass ? "#087669" : identified ? "#f0b665" : "#e4ebf0";
        grid.push("<rect " + cell(i,j) + " width='9.1' height='28' fill='" + color + "' data-q='" + i + "' data-m='" + j + "'><title>q = " +
                  i + ", m = " + j + " · " + (pass ? "Within tolerance" : identified ? "Identifiable only" : "Unresolved") + "</title></rect>");
      }
    }
    for (let j=0; j<=64; j+=8) {
      grid.push("<text x='" + (54.5+j*9) + "' y='258' text-anchor='middle' font-size='13' fill='#304d5d'>" + j + "</text>");
    }
    grid.push("<rect " + cell(q,m) + " width='9' height='28' fill='none' stroke='white' stroke-width='5' pointer-events='none'/>",
      "<rect " + cell(q,m) + " width='9' height='28' fill='none' stroke='#122e3c' stroke-width='2.5' pointer-events='none'/>",
      "<text x='343' y='284' text-anchor='middle' font-size='14' fill='#304d5d'>Extra scalar measurements</text>",
      "<text transform='translate(15 125) rotate(-90)' text-anchor='middle' font-size='14' fill='#304d5d'>Block side q</text></svg>");
    el("grid").innerHTML = grid.join("");
    set("state",ok ? "Within tolerance" : exact ? "Identifiable, high gain" : "Unresolved contrast");
    el("state").classList.toggle("warn",!ok);
    facts("facts", [["Rank",rank + " / " + q*q], ["Noise gain",fmt(gain,2)], ["Inverse bound",fmt(bound)],
      ["Minimax error",fmt(minimax)], ["Observed RMS error",fmt(error)]]);
    set("boundary",start < 0 ? "No identifying width in this sweep." :
        "First identifying width for a " + q + " × " + q + " block is " + start + ".");
    el("jump").disabled = start < 0;
    el("jump").onclick = () => { if (start >= 0) { el("m").value = start; phase(); } };
    set("family-note",patterns[family]);
  }
  el("grid").addEventListener("click",e => {
    const cell = e.target.closest("[data-q]");
    if (!cell) return;
    el("q").value = cell.dataset.q; el("m").value = cell.dataset.m; phase();
  });
  listen("family noise q",phase); listen("m",phase,"input"); phase();
  el("export-grid").addEventListener("click", () => {
    const family = value("family"), noise = num("noise");
    const cells = data.phase[family + "/" + noise];
    const csv = ["family,noise,q,extra_rows,rank,identifiable,certified,noise_gain,inverse_bound,observed_rms,minimax_error"];
    cells.forEach((r,i) => csv.push([family,noise,1+Math.floor(i/65),i%65,...r].join(",")));
    save("phase_" + family + "_" + noise + ".csv", csv.join("\n") + "\n", "text/csv");
  });
  function simulation() {
    const selected = data.physical.filter(r => r.pitch === num("pitch") && r.depth === num("exposure"));
    table("physical",["Shared genes","All programs r","Four invisible r","All programs fine r","Four invisible fine r"],
      [4,8,16,32,64].map(m => {
        const row = condition => selected.find(d => d.overlap === m && d.condition === condition);
        return [m,fmt(row("shared").r),fmt(row("blind").r),fmt(row("shared").fine_r),fmt(row("blind").fine_r)];
      }));
  }
  listen("pitch exposure",simulation); simulation();

  options("assay", [...new Set(data.designs.map(row => row.slide))].sort().map(s => [s,pretty(s)]),"visiumhd_lung");
  options("genes", [16,32,64,128,256],256);
  options("seed", [101,202,303,404,505],101);
  let check;
  function geneChecks() {
    if (!el("gene-detail").open) return;
    const yes = v => v ? "Yes" : "No";
    const sorted = [...check.source_check].sort((a,b) => a.minimum_noise - b.minimum_noise);
    table("gene-checks", ["A gene","Minimum noise","Compatible bound","A feasible","Both"],
      sorted.map(r => [r.gene,fmt(r.minimum_noise,4),fmt(r.least_compatible_bound,4),
                      yes(r.feasible),yes(r.operator_and_source)]));
  }
  el("gene-detail").addEventListener("toggle",geneChecks);
  el("export-check").addEventListener("click", () => {
    save(check.run + "_certificate.json", JSON.stringify(check,null,2), "application/json");
  });
  function preflight() {
    const row = data.designs.find(r => r.slide === value("assay") && r.width === num("genes") && r.seed === num("seed"));
    const noise = num("eps"), drift = num("drift"), tol = num("tolerance");
    for (const k of ["eps","drift","tolerance"]) set(k+"-val",fmt(num(k),2));
    const bound = row.defect + noise*row.noise_gain + drift;
    const fine = row.fine_defect + noise*row.fine_gain + drift;
    const pass = bound <= tol, feasible = row.noise_floor.filter(x => x <= noise + 1e-10).length;
    const {noise_floor, hidden, ...operator} = row;
    check = {...operator, radius:1, noise, drift, tolerance:tol, error_bound:bound, certified:pass,
      fine_bound:fine, fine_certified:fine <= tol,
      interpretation:"Conditional linear inverse only. Target drift is assumed.",
      source_check:hidden.map((gene,i) => {
        const minimum_noise = noise_floor[i], fits = minimum_noise <= noise + 1e-10;
        return {gene, minimum_noise, least_compatible_bound:row.defect + drift + row.noise_gain*minimum_noise,
                feasible:fits, operator_and_source:pass && fits};
      })};
    geneChecks();
    set("budget-result",!pass ? "Operator bound is inconclusive" :
      feasible ? "Conditional bound within tolerance" : "No gene meets the noise assumption");
    el("budget-result").classList.toggle("warn",!pass || !feasible);
    facts("design",[["Whole-field bound",fmt(bound)],["High-pass bound",fmt(fine)],
      ["Rank / retained",row.rank+" / "+row.retained_rank], ["Defect × radius",fmt(row.defect)],
      ["Gain × noise",fmt(row.noise_gain*noise)], ["Compatible A genes", feasible+" / "+row.noise_floor.length],
      ["Lowest A residual",fmt(Math.min(...row.noise_floor))],
      ["Lowest compatible bound",fmt(row.defect + drift + row.noise_gain*Math.min(...row.noise_floor))]]);
    const count = pass ? feasible : 0;
    const text = [pretty(row.source) + " → " + pretty(row.slide) + ".",
      count + " of " + row.noise_floor.length + " genes pass both the operator and source checks at this setting.",
      "The target drift is an assumption. The certificate uses only permitted measurements."];
    set("verdict",text.join(" "));
  }
  listen("assay genes seed", preflight);
  listen("eps drift tolerance", preflight,"input");
  el("reset").addEventListener("click", () => {
    el("eps").value = .05; el("drift").value = 0; el("tolerance").value = .25; preflight();
  });
  preflight();
  function programs() {
    const found = data.program_summary.filter(row => row.programs === num("rank"));
    table("programs",["Genes","Exact","Bound ≤ 0.25","Data fit","Both checks","Mean r","Fine r"],
      found.map(r => [r.width,r.identifiable+"/"+r.n,r.operator_pass+"/"+r.n,
        r.feasible+"/"+r.n,r.both+"/"+r.n,fmt(r.r),fmt(r.fine_r)]));
  }
  listen("rank",programs); programs();
})();
