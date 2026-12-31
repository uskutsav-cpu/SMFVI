(() => {
  "use strict";
  const root = document.getElementById("m5b");
  const el = id => document.getElementById("m5b-" + id);
  const value = id => el(id).value;
  const data = JSON.parse(el("data").textContent);
  const stats = JSON.parse(data.files["m5b_registered_superres_stats.json"]);
  const labels = ["Coarse only", "Panel ridge", "Original SMFVI", "GF SuperRes"];
  const fmt = (n, d = 3) => Number(n).toFixed(d).replace("-", "−");
  const sign = n => (n > 0 ? "+" : "") + fmt(n);
  const count = n => Number(n).toLocaleString("en-US");
  const bytes = s => Uint8Array.from(atob(s), ch => ch.charCodeAt(0));
  const tag = (type, text) => {
    const node = document.createElement(type);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  function options(id, values) {
    const old = value(id);
    el(id).replaceChildren(...Object.entries(values).map(([k, v]) => new Option(v, k)));
    if (Object.hasOwn(values, old)) el(id).value = old;
  }
  function table(id, title, headers, rows) {
    const t = tag("table");
    t.setAttribute("aria-label", title);
    const top = t.createTHead().insertRow();
    for (const text of headers) {
      const th = tag("th", text);
      th.scope = "col";
      top.append(th);
    }
    const body = t.createTBody();
    for (const row of rows) {
      const line = body.insertRow();
      row.forEach((text, i) => {
        const cell = line.insertCell();
        cell.dataset.label = headers[i];
        cell.textContent = text;
      });
    }
    el(id).replaceChildren(t);
  }
  function save(name, content, type) {
    const a = tag("a");
    a.href = URL.createObjectURL(new Blob([content], {type}));
    a.download = name;
    root.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  root.querySelectorAll("[data-rb-file]").forEach(btn => btn.addEventListener("click", () => {
    const key = btn.dataset.rbFile;
    if (key in data.figure) {
      save("fig8b_m5b_registered_superres." + key, bytes(data.figure[key]),
           key === "pdf" ? "application/pdf" : "image/png");
    } else {
      save(key, data.files[key], key.endsWith("json") ? "application/json" : "text/csv");
    }
  }));
  const tissue = () => value("tissue");
  const factor = () => Number(value("factor"));
  const genes = () => stats.markers[tissue()];
  const marks = ["Native truth", ...labels];
  const slider = el("position");
  let view = "maps", maps, rows, tiles, plots;
  function meanFoldR(model) {
    let total = 0;
    for (let f = 0; f < 5; f++) {
      let n = 0, x = 0, y = 0, xx = 0, yy = 0, xy = 0;
      rows.forEach((row, i) => {
        if (maps.folds[i] !== f) return;
        const a = row[0], b = row[model];
        n++;
        x += a; y += b; xx += a*a; yy += b*b; xy += a*b;
      });
      const den = Math.sqrt((n*xx-x*x)*(n*yy-y*y));
      if (den > 0) total += (n*xy-x*y)/den;
    }
    return total/5;
  }
  function locate(index) {
    const tile = maps.ids[index], x = tile % 50, y = Math.floor(tile/50);
    slider.value = index;
    el("coordinate").textContent = "Fold " + (1 + maps.folds[index]) + " / 5   ·   (" +
      (x+.5)*maps.pitch + ", " + (y+.5)*maps.pitch + ") µm";
    plots.forEach(({ctx, paint, caption}, j) => {
      ctx.drawImage(paint, 0, 0);
      ctx.beginPath();
      ctx.arc(x*10+5, y*10+5, 11, 0, 2*Math.PI);
      ctx.strokeStyle = "#102e3b"; ctx.lineWidth = 8; ctx.stroke();
      ctx.strokeStyle = "white"; ctx.lineWidth = 4; ctx.stroke();
      caption.textContent = "z " + sign(rows[index][j]);
    });
  }
  function mapPanel(j) {
    const wrapper = tag("figure");
    const name = marks[j];
    const canvas = tag("canvas"), paint = tag("canvas");
    canvas.width = canvas.height = paint.width = paint.height = 500;
    canvas.setAttribute("aria-label", name + " expression for " + value("gene"));
    const ctx = paint.getContext("2d");
    ctx.fillStyle = "#e6ecee"; ctx.fillRect(0, 0, 500, 500);
    maps.ids.forEach((tile, i) => {
      const bin = Math.floor((rows[i][j]+1.5)*256/3);
      ctx.fillStyle = data.palette[Math.max(0, Math.min(255, bin))];
      ctx.fillRect((tile % 50)*10, Math.floor(tile/50)*10, 10, 10);
    });
    canvas.addEventListener("click", e => {
      const box = canvas.getBoundingClientRect();
      const a = Math.floor(50*(e.clientX-box.left)/box.width);
      const b = Math.floor(50*(e.clientY-box.top)/box.height);
      const i = tiles.get(a+50*b);
      if (i !== undefined) locate(i);
    });
    const caption = tag("output");
    const score = j ? "Mean r " + fmt(meanFoldR(j)) : "Measured RNA";
    wrapper.append(tag("figcaption", name), canvas, tag("small", score), caption);
    el("fields").append(wrapper);
    return {ctx: canvas.getContext("2d"), paint, caption};
  }
  function showMaps() {
    const prev = maps, key = tissue()+"_q"+factor()+"_m"+value("width");
    maps = data.maps[key];
    tiles = new Map(maps.ids.map((id,i) => [id,i]));
    const numbers = new Float32Array(bytes(maps.values).buffer);
    const gene = genes().indexOf(value("gene"));
    rows = maps.ids.map((_, i) => {
      const offset = (i*genes().length + gene)*marks.length;
      return numbers.subarray(offset, offset+marks.length);
    });
    el("map-title").textContent = value("gene")+" · "+data.titles[tissue()];
    el("map-meta").textContent = count(rows.length)+" spots   ·   "+maps.pitch*factor()+" → "+
      maps.pitch+" µm   ·   seed 101";
    el("fields").replaceChildren();
    plots = marks.map((_, j) => mapPanel(j));
    slider.max = rows.length - 1;
    locate(prev && prev.ids.length === rows.length ? Number(slider.value) : Math.floor(rows.length/2));
  }
  slider.addEventListener("input", () => locate(Number(slider.value)));
  el("map-csv").addEventListener("click", () => {
    const lines = [["x_um","y_um","fold_zero_based","measured",...stats.models].join(",")];
    maps.ids.forEach((id, i) => lines.push([((id%50)+.5)*maps.pitch,
      (Math.floor(id/50)+.5)*maps.pitch, maps.folds[i], ...rows[i]].join(",")));
    save([tissue(),value("gene"),"q"+factor(),"m"+value("width"),"s101.csv"].join("_"),
         lines.join("\n")+"\n", "text/csv");
  });
  const endpoints = {spatial_r:"Spatial r", rmse:"z RMSE", rho_fine:"Fine energy ρ", energy_error:"|ρ − 1|",
    h0_w1:"H₀ W₁", h1_w1:"H₁ W₁", fine_r:"Fine r", partial_r:"Depth-adjusted r",
    within_r:"Within-bin r", common_r:"Common 120 genes · r"};
  function scores() {
    const w = el("pool").checked ? 0 : Number(value("width"));
    const group = stats.groups.find(g => g.tissue === tissue() && g.factor === factor() && g.width === w);
    el("scores-title").textContent = data.titles[tissue()]+" · "+group.designs+" designs";
    const metric = value("endpoint");
    const keys = ["rmse", "spatial_r", "rho_fine", "fine_r", "h0_w1", "h1_w1", "partial_r"];
    if (!keys.includes(metric)) keys.push(metric);
    const heading = k => k.startsWith("marker_") ? k.slice(7)+" r" : endpoints[k];
    const values = stats.models.map((model, i) => {
      const m = group.models[model];
      return [labels[i], ...keys.map(k => fmt(k.startsWith("marker_") ? m.marker_r[k.slice(7)] : m[k]))];
    });
    table("scores","Mean benchmark scores",["Model",...keys.map(heading)],values);
    const tests = group.paired.filter(t => t.endpoint === metric);
    const adjusted = tests.every(t => "p_holm_36" in t);
    const titles = ["Baseline", "Difference", "95% interval", "Signed-rank p", "Holm p"];
    if (adjusted) titles.push("Holm p · 36");
    table("pairs", "Paired contrasts", titles, tests.map(t => {
      const cells = [labels[stats.models.indexOf(t.baseline)],sign(t.difference),
        sign(t.ci_low)+" to "+sign(t.ci_high),fmt(t.p_wilcoxon,4),fmt(t.p_holm,4)];
      if (adjusted) cells.push(fmt(t.p_holm_36,4));
      return cells;
    }));
    const smaller = ["rmse", "h0_w1", "h1_w1", "energy_error"].includes(metric);
    const direction = smaller ? "Negative differences favor SuperRes." : metric === "rho_fine" ?
      "The target is 1. Compare |ρ − 1| for absolute error." : "Positive differences favor SuperRes.";
    const suffix = adjusted ? " The last column adjusts across all 36 spatial r comparisons." : "";
    const extra = metric.startsWith("marker_") ? " SuperRes marker r is "+
      fmt(group.models[stats.models[3]].marker_r[metric.slice(7)])+"." : "";
    el("pair-note").textContent = direction + extra + suffix;
  }
  function checks() {
    const selected = data.certificate.filter((r,i) => i === 0 ||
      (r.tissue === "all" && r.certificate_panel === "40/80"));
    const name = r => r.study === "M5_unregistered" ? "M5 unregistered" : "M5b "+r.factor+"×"+r.factor;
    el("conclusion").textContent = "The bridge exceeded ridge on average in the registered study. "+
      "No gene passed both checks in either study. The spleen averaged lower spatial r for the bridge than for ridge.";
    table("contrast", "Measured correlations and certificate passes",
      ["Design","Ridge r","GF r","GF − ridge","Operator passes","Both checks"],
      selected.map(r => [name(r),fmt(r.ridge_r),fmt(r.gf_r),sign(+r.gf_minus_ridge),
        count(r.operator_pass)+" / "+count(r.designs),count(r.certified)+" / "+count(r.gene_designs)]));
    table("bounds","Linear inverse diagnostics",
      ["Design", "Median bound", "Min. source residual", "Min. compatible bound", "Median inverse RMSE"],
      selected.map(r => [name(r),fmt(r.median_bound),fmt(r.min_source_noise),
        fmt(r.min_compatible_bound),fmt(r.median_inverse_rmse)]));
  }
  function display() {
    el("controls").hidden = !["results","maps"].includes(view);
    el("gene-control").hidden = view !== "maps";
    el("width").disabled = view === "results" && el("pool").checked;
    if (view === "maps") showMaps();
    else if (view === "results") scores();
    else if (view === "check") checks();
    else if (!el("figure").hasAttribute("src")) el("figure").src = "data:image/png;base64,"+data.figure.png;
  }
  function changeTissue() {
    options("gene",Object.fromEntries(genes().map(g => [g,g])));
    options("endpoint",{...endpoints,...Object.fromEntries(genes().map(g => ["marker_"+g,g+" · r"]))});
    display();
  }
  const buttons = [...root.querySelectorAll(".rb-menu button")];
  buttons.forEach(btn => btn.addEventListener("click", () => {
    view = btn.getAttribute("aria-controls").slice(4);
    buttons.forEach(other => {
      other.setAttribute("aria-pressed",String(btn === other));
      document.getElementById(other.getAttribute("aria-controls")).hidden = other !== btn;
    });
    display();
  }));
  el("historical").addEventListener("click", () => document.getElementById("navM5").click());
  el("ramp").style.background = "linear-gradient(90deg,"+data.palette.join(",")+")";
  options("tissue", data.titles);
  el("tissue").value = "humantonsil";
  el("tissue").addEventListener("change", changeTissue);
  ["factor","width","gene","endpoint","pool"].forEach(id => el(id).addEventListener("change",display));
  changeTissue();
})();
