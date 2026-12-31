(() => {
  'use strict';
  const D = JSON.parse(document.getElementById('m2-data').textContent);
  const root = document.getElementById('m2');
  const one = id => document.getElementById('m2-' + id);
  const view = one('view'), controls = one('controls');
  const GF = 'SMFVI_GF', orig = 'Original_SMFVI', ridge = 'Ridge_Spatial_Paired';
  const GFint = 'SMFVI_GF_C1_Guardrailed', GFpat = 'SMFVI_GF_Expanded_MultiPlat_48';
  const names = {
    SMFVI_GF:'SMFVI-GF', Original_SMFVI:'Original SMFVI*', Ridge_Spatial_Paired:'Spatial ridge',
    Unintegrated_PCA:'Unintegrated PCA', SMFVI_GF_C1_Guardrailed:'SMFVI-GF · C1',
    SMFVI_GF_Expanded_MultiPlat_48:'SMFVI-GF · 48 slides', SpatialGlue_3M:'SpatialGlue 3M',
    scVI_IDW8:'scVI + IDW8', MEFISTO_GP:'MEFISTO GP', Support_Gene_Mean:'Support mean',
    Support_Spatial_IDW8:'Support IDW8', Support_Spatial_Ridge:'Support ridge',
  };
  const titles = {
    humantonsil:'Human tonsil', mousespleen:'Mouse spleen', humanspleen:'Human spleen',
    humanthymus:'Human thymus', humanskin:'Human skin', humanGBM:'Human GBM',
    mousecolon:'Mouse colon', mouseintestine:'Mouse intestine', mousekidney:'Mouse kidney',
    dbit0702:'DBiT 0702', dbit0713:'DBiT 0713', dbit0719:'DBiT 0719', dbit0725:'DBiT 0725',
    GSE263333_E13:'E13 embryo'
  };
  const cohorts = {
    untouched_12_all:'12 untouched sections', touched_2_dev:'2 development tissues',
    full_14_all:'All 14 sections', untouched_8_highplex:'8 untouched high-plex sections',
    untouched_4_dbit:'4 DBiT sections', untouched_11_protein:'11 untouched RNA + protein',
    all_13_protein:'All 13 RNA + protein', mux_only:'GSE263333 · E13 embryo'
  };
  const metrics = {rmse:'RMSE', gene_r:'Spatial r', local_within_tile_r:'Within-tile r',
                   fine_gene_r:'Fine r', fine_h1_w1:'Coupled H₁ W₁'};
  const pMetrics = {rmse:'RMSE', gene_pearson_macro:'Spatial r'};
  const patientProtocols = {contiguous:'Contiguous holdout',tile_holdout:'Tile holdout'};
  const integr = {DBiT:'DBiT · 4 sections', Osteo:'Osteosarcoma · 14 sections', HumanCITE:'Human CITE · 4 organs'};
  const state = {page:'paired', cohort:'untouched_12_all', family:'SpaMosaic', metric:'rmse',
    weighting:'matched', marker:0, comparison:'SpaMosaic', scale:'p99', group:'DBiT',
    protocol:'contiguous', method:'scVI_IDW8', pm:'rmse', figure:0, size:'fit'};
  const esc = v => String(v).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt = (v,d=4) => Number.isFinite(v) ? v.toFixed(d) : '—';
  const signed = v => Number.isFinite(v) ? (v>0?'+':'') + fmt(v) : '—';
  const pct = v => Number.isFinite(v) ? (v*100).toFixed(1) + '%' : '—';
  const name = v => esc(names[v] || v);
  const lower = v => v==='rmse' || v==='fine_h1_w1';
  const dir = v => lower(v) ? ' ↓' : ' ↑';
  const lead = (h,p) => '<div class="m2-lead"><h2>'+h+'</h2><p>'+p+'</p></div>';
  const card = (title,p,content) => '<div class="m2-block"><h3>'+title+'</h3><p>'+p+'</p>'+content+'</div>';
  const note = html => '<div class="m2-note">'+html+'</div>';
  const grid = (a,b) => '<div class="m2-grid">'+a+b+'</div>';
  const pick = (label,key,options) => '<label>'+label+'<select id="m2-'+key+'" data-key="'+key+'">'+
      Object.entries(options).map(([val,text])=>'<option value="'+esc(val)+'"'+
      (String(state[key])===val?' selected':'')+'>'+esc(text)+'</option>').join('')+'</select></label>';
  const csvButton = '<button type="button" class="m2-download" id="m2-download">Export table ↓</button>';
  let exportRows = [];
  const rowButton = (key,val,text) => '<button type="button" data-choose="'+key+'" data-val="'+
      esc(val)+'" class="m2-rowbtn">'+text+'</button>';
  function table(headers, rows, caption) {
    return '<div class="m2-scroll"><table aria-label="'+esc(caption)+'"><thead><tr>'+
      headers.map(([txt,sel])=>'<th scope="col" class="'+(sel?'m2-sel':'')+'">'+txt+'</th>').join('')+
      '</tr></thead><tbody>'+rows.map(row=>'<tr data-id="'+row.kind+'">'+row.cells.map((v,i)=>
      '<td class="'+(headers[i][1]?'m2-sel':'')+'">'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
  }
  function bars(data, label, metric, test) {
    const n = data.filter(r=>Number.isFinite(r.d));
    const positive = n.filter(r=>r.d>0).length;
    const max = Math.max(1e-10,...n.map(r=>Math.abs(r.d)));
    const intro = '<div class="m2-axis"><span class="m2-bad">← '+label+' better</span>'+
                  '<span class="m2-good">GF better →</span></div>';
    const chart = data.map(r=>{
      const d = r.d, pct = Math.abs(d)/max*50;
      const tip = r.tissue+' · GF '+fmt(r.gf)+' · comparison '+fmt(r.alt);
      return '<div class="m2-barrow" title="'+esc(tip)+'"><span class="'+(r.dev?'m2-dev':'')+'">'+esc(r.tissue)+'</span>'+
        '<div class="m2-track">'+(!Number.isFinite(d)||d===0?'':'<div class="m2-bar '+(d<0?'neg':'')+
        '" style="width:'+pct+'%;left:'+(d<0?50-pct:50)+'%"></div>')+'</div>'+
        '<span class="m2-num">'+signed(d)+'</span></div>';
    }).join('');
    let stats = n.length ? 'GF leads on <b>'+positive+' of '+n.length+'</b> '+(state.page==='patient'?'donors':'sections')+'.' :
      'A spatially constant prediction has no within-gene correlation. No paired contrast is available.';
    if(test) {
      const lo = lower(metric) ? -test.ci95_high : test.ci95_low;
      const hi = lower(metric) ? -test.ci95_low : test.ci95_high;
      stats += ' Mean advantage <b>'+signed(lower(metric)?-test.gf_minus_method:test.gf_minus_method)+
        '</b> with a 95% bootstrap interval of ['+signed(lo)+', '+signed(hi)+']. Holm-adjusted <i>p</i> = '+fmt(test.p_holm)+'.';
    }
    return intro+'<div class="m2-bars">'+chart+'</div><div class="m2-stat">'+stats+'</div>';
  }
  const diff = (a,b,k) => Number.isFinite(a)&&Number.isFinite(b) ? (lower(k)?b-a:a-b) : null;
  const sorted = (rows,key) => rows.slice().sort((a,b)=>!Number.isFinite(a[key])?1:
    (!Number.isFinite(b[key])?-1:(a[key]-b[key])*(lower(key)?1:-1)));
  const weights = {matched:'Matched GF keys',seed17:'Five folds · seed 17',rotations:'All seeds · external only'};

  function rotations(s) {
    const allowed = Object.fromEntries(Object.entries(metrics).filter(([k])=>k!=='fine_h1_w1'));
    if (!allowed[s.metric]) s.metric='rmse';
    const rows = D.rotations.filter(r=>D.scopes[s.cohort].includes(r.tissue));
    const methods = [...new Set(rows.map(r=>r.family))];
    const namesFor = family => {
      const routed = [...new Set(rows.filter(r=>r.family===family).map(r=>r.model))];
      return name(routed.length===1 ? routed[0] : family);
    };
    if(!methods.includes(s.family)) s.family='SpaMosaic';
    controls.innerHTML = pick('Sections','cohort',cohorts)+pick('Metric','metric',allowed)+
      pick('Inspect method','family',Object.fromEntries(methods.map(m=>[m,namesFor(m)])))+
      pick('Weighting','weighting',weights)+csvButton;
    const seeds = [...new Set(rows.map(r=>r.seed))].sort((a,b)=>a-b);
    const mean = a => a.reduce((acc,v)=>acc+v,0)/a.length;
    const values = data => {
      const perSeed=seeds.map(seed=>mean(data.filter(d=>d.seed===seed).map(d=>d[s.metric])));
      return {value:mean(perSeed), fields:[fmt(mean(perSeed)),...perSeed.map(v=>fmt(v))]};
    };
    const byMethod = methods.map(m=>({m,...values(rows.filter(r=>r.family===m))}))
                            .sort((a,b)=>(a.value-b.value)*(lower(s.metric)?1:-1));
    const bySection = D.scopes[s.cohort].map(t=>({t,...values(rows.filter(r=>r.family===s.family && r.tissue===t))}));
    const headers = key=>[[key],['Mean',true],...seeds.map(seed=>[String(seed)])];
    const methodRows = byMethod.map(r=>({kind:r.m===s.family?'selected':'other',
      cells:[rowButton('family',r.m,namesFor(r.m)),...r.fields]}));
    const sectionRows = bySection.map(r=>({kind:'other', cells:[titles[r.t],...r.fields]}));
    exportRows = rows;
    view.innerHTML = lead('Five complete rotations per external method',
      cohorts[s.cohort]+' · '+metrics[s.metric]+dir(s.metric)+'. Each column averages five folds per section. Each section has the same weight.')+
      grid(card('All external methods','Select a method for a section breakdown. Columns are random seeds.',
          table(headers('Method'),methodRows,'Mean by method and seed')),
          card(namesFor(s.family)+' by section','Every seed covers all held-out spots. Each value averages the five fold scores.',
          table(headers('Section'),sectionRows,'Mean by section and seed')))+
      note('The frozen GF results cover fewer fold and seed combinations. Choose <b>Matched GF keys</b> to compare with GF. Use these complete rotations to inspect variation across initializations. Seeds are repeated fits of the same tissue.')+
      '<p class="m2-minor">The CSV includes each method, section, seed and fold count. Three MEFISTO fits on human spleen are constant. They count toward RMSE. Correlations cannot be calculated for constant predictions. SpatialGlue and MISO use a training-only ridge readout. totalVI tests the reverse missing-view direction. The embryo uses SpatialGlue 3M and MultiVI.</p>';
  }

  function benchmark() {
    const s = state;
    if(s.weighting==='rotations')return rotations(s);
    const summary = D.summary.filter(r=>r.cohort===s.cohort && r.weighting===s.weighting);
    const order = sorted(summary, s.metric);
    const short = r => name(r.models.includes(' + ') ? r.family : r.models);
    const other = summary.filter(r=>r.family!==GF);
    const label = short(other.find(r=>r.family===s.family));
    const options = Object.fromEntries(other.map(r=>[r.family,short(r)]));
    controls.innerHTML = pick('Sections','cohort',cohorts)+pick('Metric','metric',metrics)+
      pick('Compare with GF','family',options)+pick('Weighting','weighting',weights)+csvButton;
    exportRows = order;
    const ref = order.find(r=>r.family===GF);
    const title = short(order[0])+' has the '+(lower(s.metric)?'lowest ':'highest ')+metrics[s.metric]+' ('+fmt(order[0][s.metric])+')';
    const part = D[s.weighting].filter(r=>D.scopes[s.cohort].includes(r.tissue));
    // A constant human-spleen prediction affects every subgroup containing that tissue.
    const pairs = s.weighting==='matched' ?
      D.pairedDeltas.filter(r=>r.metric===s.metric && r.family===s.family && D.scopes[s.cohort].includes(r.tissue)) : [];
    const by = D.scopes[s.cohort].map(t=>{
      const pair=pairs.find(r=>r.tissue===t);
      const a = pair ? pair.gf : part.find(r=>r.tissue===t && r.family===GF)[s.metric];
      const b = pair ? pair.external : part.find(r=>r.tissue===t && r.family===s.family)[s.metric];
      return {tissue:titles[t],gf:a,alt:b,d:diff(a,b,s.metric),dev:D.scopes.touched_2_dev.includes(t)};
    });
    const test = s.cohort==='untouched_12_all' && s.weighting==='matched' ?
      D.tests.find(r=>r.metric===s.metric && r.family===s.family):null;
    const cols = Object.keys(metrics);
    const headers = [['Method']].concat(cols.map(k=>[rowButton('metric',k,metrics[k]+dir(k)),k===s.metric]));
    headers.push(['Fine energy']);
    const rows = order.map(r=>({kind:r.family===GF?'gf':r.family===s.family?'selected':'other',
      cells:[r.family===GF?short(r):rowButton('family',r.family,short(r)),...cols.map(k=>fmt(r[k])),fmt(r.fine_energy_ratio)]}));
    const tableView = card('Section means','Choose a column to sort or a method to compare. The energy ratio is one at equal energy.',
      table(headers,rows,'Reconstruction scores')+
      '<p>* Original SMFVI is the matched local reference. Both reference models and spatial ridge are frozen. The section sets determine the assay-specific model.</p>');
    const dropped = pairs.some(r=>r.n_runs < (r.tissue==='GSE263333_E13'?25:9));
    const chart = card('GF advantage over '+label,metrics[s.metric]+' · '+
      (lower(s.metric)?'Comparator minus GF.':'GF minus comparator.')+' Each bar covers one section.',
      bars(by,label,s.metric,test)+(dropped?
        '<p>One prediction was spatially constant. The bars omit that run for both methods. The table uses all defined results.</p>':''));
    const explanation = s.metric==='fine_h1_w1' ?
      (s.weighting==='matched' ? 'The distance uses fold 0 of each protein section and all five embryo folds at seeds 7, 17 and 29.' :
       'At seed 17 the distance uses fold 0 of each protein section and all five embryo folds.')+
       ' This is a descriptive endpoint. Sections carry equal weight.' :
      s.weighting==='matched' ?
      'The cached GF schedule contributes nine rows per protein section and 25 rows for the E13 embryo. Each section gets equal weight.':
      'Seed 17 covers all five held-out folds for every section. Each fold and each section gets equal weight.';
    const notches = s.cohort==='full_14_all'||s.cohort==='touched_2_dev'?
      ' Development tissues are italicized. These comparisons are descriptive.':'';
    view.innerHTML = lead(title,cohorts[s.cohort]+' · SMFVI-GF '+fmt(ref[s.metric])+'. '+explanation+notches)+
      grid(tableView,chart)+note('<b>How to read these results.</b> Spatial <i>r</i> averages correlations across genes. Within-tile <i>r</i> removes tile means. Fine <i>r</i> uses high-pass expression in 16 training PCs. Coupled H₁ measures differences in loop structure on the archived subset. Intervals resample the 12 untouched sections for RMSE and the three correlations on matched runs. The exact sign-flip tests share a 20-comparison Holm correction.')+
      '<p class="m2-minor">SpatialGlue and MISO use a ridge readout. totalVI is a reverse-direction stress test. The embryo uses SpatialGlue 3M and MultiVI. See Provenance for the observations available to each fit.</p>';
  }

  function preservation() {
    const group = state.group;
    const cross = group==='HumanCITE';
    const rows = D.joint.filter(r=>r.dataset===group).sort((a,b)=>b.bio_score-a.bio_score);
    controls.innerHTML = pick('Fully observed cohort','group',integr)+csvButton;
    exportRows = rows;
    const header = [['Embedding'],['Biology ↑'],['Batch ↑'],['Composite'],['Bio retained']];
    if(cross) header.push(['Marker R² retained'],['Organ purity']);
    header.push(['Passes']);
    const values = rows.map(r=>({kind:r.model===GFint?'gf':'other',cells:[
      name(r.model),fmt(r.bio_score),fmt(r.batch_score),fmt(r.scib_total),pct(r.bio_retention),
      ...(cross?[pct(r.organ_marker_r2_retention),pct(r.organ_knn_purity)]:[]),
      '<b class="'+(r.guardrail_passes===5?'m2-good':'m2-bad')+'">'+r.guardrail_passes+'/5</b>'
    ]}));
    const details = ['asw_bio','ari','nmi','clisi','asw_batch','ilisi','pcr_batch'];
    const parts = rows.map(r=>({kind:r.model===GFint?'gf':'other',cells:[name(r.model),...details.map(k=>fmt(r[k]))]}));
    const n = rows.filter(r=>r.guardrail_passes===5&&r.source==='M2 official').length;
    const policy = D.policy.filter(r=>r.dataset===group);
    const policyNote='The main table uses the same GF C1 variant across cohorts. At a support overlap of '+fmt(policy[0].overlap,3)+
      ', the earlier M1 rule gives '+policy.map(r=>r.setting+' ('+pct(r.bio_retention)+' biology retained'+
        (cross?', '+pct(r.organ_marker_r2_retention)+' marker R² retained':'')+', '+r.guardrail_passes+'/5 passes)').join(' and ')+'.';
    const descr = group==='Osteo' ? '2,100 spots from seven donors with two sections each. Integration uses complementary panels of 501 shared RNA genes.':
      cross?'1,400 spots from human tonsil, thymus, spleen and skin. Organ identity and technical batch are confounded.':
      '1,400 spots from four embryonic sections. Shared RNA and protein features are fully observed.';
    view.innerHTML = lead(n+' of 5 external methods pass on all seeds',descr+
      ' These fits are independent of the spatial prediction experiments.')+
      card('Biology and batch correction','Mean of five seeds. Each seed must retain at least 90% of the PCA biology score.'+
        (cross?' The additional cross-organ threshold is 85% of the PCA marker R².':''),
        table(header,values,'Integration outcomes'))+
      '<div class="m2-gap">'+card('Component metrics','The local scIB-style composite weights biology at 60% and batch correction at 40%.',
        table([['Embedding'],['Bio ASW'],['ARI'],['NMI'],['cLISI'],['Batch ASW'],['iLISI'],['PCR']],parts,'Component scores'))+'</div>'+
      note('<b>M1 overlap rule.</b> '+policyNote)+
      '<p class="m2-minor">Biology labels come from six clusters of within-section standardized measurements. They are data-derived surrogates. Stronger batch mixing can remove true organ differences. * Original SMFVI uses the frozen local implementation.</p>';
  }
  function patient() {
    const s = state;
    const rows = sorted(D.patient.filter(r=>r.protocol===s.protocol),s.pm);
    const methods = rows.filter(r=>r.model!==GFpat);
    controls.innerHTML = pick('Protocol','protocol',patientProtocols)+pick('Metric','pm',pMetrics)+
      pick('Compare with GF','method',Object.fromEntries(methods.map(r=>[r.model,name(r.model)])))+csvButton;
    exportRows = rows;
    const headers = [['Method'],['RMSE ↓',s.pm==='rmse'],['Spatial r ↑',s.pm==='gene_pearson_macro'],['Donors for r'],['Pooled r'],['Var. ratio']];
    const cells = rows.map(r=>({kind:r.model===GFpat?'gf':r.model===s.method?'selected':'other',
      cells:[r.model===GFpat?name(r.model):rowButton('method',r.model,name(r.model)),fmt(r.rmse),fmt(r.gene_pearson_macro),r.n_donors_r,fmt(r.flattened_pearson),fmt(r.var_ratio)]}));
    const donors = D.donors.filter(r=>r.protocol===s.protocol);
    const paired=D.patientPairs.filter(r=>r.protocol===s.protocol&&r.metric===s.pm&&r.model===s.method);
    const gp=rows.find(r=>r.model==='MEFISTO_GP');
    const by = donors.filter(r=>r.model===GFpat).map(r=>{
      const pair=paired.find(j=>j.donor_group===r.donor_group);
      const a=pair?pair.gf:r[s.pm], b=pair?pair.external:donors.find(j=>j.model===s.method&&j.donor_group===r.donor_group)[s.pm];
      return {tissue:'Donor '+r.donor_group.split('_').pop(),gf:a,alt:b,d:diff(a,b,s.pm)};
    });
    const test = D.patientTests.find(r=>r.protocol===s.protocol&&r.metric===s.pm&&r.model===s.method);
    view.innerHTML = lead(patientProtocols[s.protocol]+' across 18 donors',
      'Each donor contributes equally. Seeds are averaged within the 25 sections, then sections within donors. Every prediction is scored on the support-median scale.')+
      grid(card('Patient means','Spatial r is computed gene by gene. Pooled r flattens spots and genes.',
        table(headers,cells,'Patient scores')+'<p>The variance ratio compares predicted and observed spatial variance. One means equal variance.</p>'+
        '<p>Only assayed genes are scored. MEFISTO gave constant predictions in '+(gp.n_runs-gp.n_runs_r)+' of '+gp.n_runs+' section and seed combinations. They count toward RMSE. Spatial correlations cannot be calculated for constant predictions.</p>'),
        card('GF advantage over '+name(s.method),pMetrics[s.pm]+' · '+(lower(s.pm)?'Comparator minus GF.':'GF minus comparator.'),
          bars(by,name(s.method),s.pm,test)+(test?'<p>Both methods use the same '+test.paired_runs+' section and seed combinations for this comparison. The table uses all available scores.</p>':'')))+
      note('<b>Training information differs.</b> The frozen GF model uses an expanded training set. scVI learns from pooled support counts and interpolates each section separately. MEFISTO fits one GP per section. The two holdouts measure prediction within patients. Holm correction spans both protocols, both endpoints and the two external comparators.');
  }

  function decode(s) {
    const raw=atob(s);
    const bytes=new Uint8Array(raw.length);
    for(let i=0;i<raw.length;i++) bytes[i]=raw.charCodeAt(i);
    const view=new DataView(bytes.buffer);
    return Array.from({length:raw.length/4},(_,i)=>view.getFloat32(4*i,true));
  }
  function marker() {
    const m = D.maps[Number(state.marker)];
    const opts=Object.keys(m.fields).filter(k=>k!==GF&&k!=='truth');
    if(!opts.includes(state.comparison)) state.comparison='SpaMosaic';
    const cmp=state.comparison;
    const selected=['truth',GF,cmp], vals=selected.map(k=>decode(m.fields[k]));
    const data=D.markers.filter(r=>r.tissue===m.tissue&&r.gene===m.gene).sort((a,b)=>b.r-a.r);
    exportRows=data;
    const floor=state.scale==='p99'?0:Math.min(0,...vals.flat());
    const upper=state.scale==='p99'?m.upper:Math.max(...vals.flat());
    const label=k=>k==='truth'?'Measured':name(k);
    controls.innerHTML=pick('Marker','marker',Object.fromEntries(D.maps.map((v,i)=>[i,titles[v.tissue]+' · '+v.gene])))+
      pick('Comparison','comparison',Object.fromEntries(opts.map(k=>[k,name(k)])))+
      pick('Shared scale','scale',{p99:'99th percentile of truth',max:'Full displayed range'})+csvButton;
    const subtitles=selected.map(k=>k==='truth'?'Reference':'r = '+fmt(data.find(v=>v.model===k).r,3));
    const image=selected.map((k,j)=>'<div><div class="m2-maptitle"><h3>'+label(k)+'</h3><span class="m2-minor">'+
      subtitles[j]+'</span></div><canvas id="m2-canvas'+j+'" width="500" height="500" aria-label="'+
      esc(m.gene)+' · '+label(k)+' spatial map"></canvas></div>').join('');
    const tr=data.map(r=>({kind:r.model===GF?'gf':r.model===cmp?'selected':'other',
      cells:[r.model===GF?name(r.model):rowButton('comparison',r.model,name(r.model)),
        fmt(r.r),fmt(r.rmse),fmt(r.prediction_moran_i),fmt(r.truth_moran_i)]}));
    view.innerHTML=lead(esc(m.gene)+' in '+titles[m.tissue].toLowerCase().replace('e13','E13'),
      m.xy.length.toLocaleString('en-US')+' spots · '+(m.tissue==='GSE263333_E13'?'Untouched section':'Development tissue')+
      ' · Five held-out folds at seed 17. The same gene is present in all five training panels.')+
      '<div class="m2-block"><div class="m2-tissue">'+image+'</div><div class="m2-mapfoot">'+
      '<div class="m2-scale"><span>'+(floor===0?'0':fmt(floor,2))+'</span><div class="m2-ramp"></div><span>'+fmt(upper,2)+' log(1 + CP10K)</span></div>'+
      '<div class="m2-sample" id="m2-sample">Point at a spot to compare all three values.</div></div></div>'+
      '<div class="m2-gap">'+card('Complete out-of-fold maps',
      'Choose a row to change the third map. Scores use the original values. The default display clips below zero and above the measured 99th percentile. Choose the full range to see negative estimates.',
      table([['Method'],['Spatial r ↑'],['RMSE ↓'],['Predicted Moran’s I'],['Observed Moran’s I']],tr,'Marker comparisons'))+'</div>'+
      note('These ten genes have complete archived reference maps. They are descriptive examples. Correlation measures the spatial pattern, while RMSE also reflects the expression scale. * Original SMFVI uses the matched local implementation.');
    const lookup=new Map();
    const dx=Math.min(...m.xy.map(r=>r[0]))>=1&&Math.max(...m.xy.map(r=>r[0]))<=50 && m.tissue!=='GSE263333_E13'?1:0;
    const dy=Math.min(...m.xy.map(r=>r[1]))>=1&&Math.max(...m.xy.map(r=>r[1]))<=50 && m.tissue!=='GSE263333_E13'?1:0;
    const px=m.xy.map(([x,y])=>[x-dx,49-(y-dy)]);
    const viridis=[[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
    const color=t=>{
      const k=Math.min(4,Math.max(0,4*t)), idx=Math.min(3,Math.floor(k));
      return 'rgb('+viridis[idx].map((a,i)=> Math.round(a+(k-idx)*(viridis[idx+1][i]-a))).join(',')+')';
    };
    const canvases=selected.map((k,i)=>one('canvas'+i));
    const originals=canvases.map((canvas,j)=>{
      const c=canvas.getContext('2d');
      c.fillStyle='#ecede8'; c.fillRect(0,0,500,500);
      px.forEach(([x,y],i)=>{
        lookup.set(x+','+y,i);
        c.fillStyle=color((vals[j][i]-floor)/Math.max(upper-floor,1e-12));
        c.fillRect(x*10,y*10,10,10);
      });
      return c.getImageData(0,0,500,500);
    });
    function read(ix) {
      canvases.forEach((c,j)=>{
        const ctx=c.getContext('2d');
        ctx.putImageData(originals[j],0,0);
        if(ix===undefined) return;
        const [x,y]=px[ix];
        ctx.lineWidth=3; ctx.strokeStyle='white';ctx.strokeRect(10*x-1,10*y-1,12,12);
        ctx.lineWidth=1.5;ctx.strokeStyle='#132f36';ctx.strokeRect(10*x-3,10*y-3,16,16);
      });
      one('sample').textContent=ix===undefined?'Point at a spot to compare all three values.':
        'Spot ('+m.xy[ix].join(', ')+')   ·   '+vals.map((v,j)=>label(selected[j])+' '+fmt(v[ix],2)).join('   ·   ');
    }
    canvases.forEach(c=>{
      c.onpointermove=c.onpointerdown=e=>{
        const r=c.getBoundingClientRect();
        read(lookup.get(Math.floor(50*(e.clientX-r.left)/r.width)+','+Math.floor(50*(e.clientY-r.top)/r.height)));
      };
      c.onpointerleave=()=>read();
    });
  }

  function figures() {
    const f=D.figures[Number(state.figure)];
    const svg='data:image/svg+xml;base64,'+f.svg;
    const pdf='data:application/pdf;base64,'+f.pdf;
    const captions={M2A:'RNA reconstruction',M2B:'Embryo maps',M2C:'Biological retention',M2D:'Patient holdouts'};
    const options=Object.fromEntries(D.figures.map((p,i)=>[i,p.code+' · '+(captions[p.code]||p.title)]));
    const save=(ext,uri)=>'<a download="m2_'+f.stem+'.'+ext+'" id="m2-save-'+ext+'" href="'+uri+
      '" class="m2-download">Download '+ext.toUpperCase()+' ↓</a>';
    controls.innerHTML = pick('Publication figure','figure',options)+
      pick('View','size',{fit:'Fit to page',detail:'Full detail'})+
      '<div class="m2-files">'+save('svg',svg)+save('pdf',pdf)+'</div>';
    exportRows=[];
    view.innerHTML=lead(f.title,esc(f.description))+
      '<div class="m2-printfig" tabindex="0" aria-label="Figure '+f.code+'"><img class="'+state.size+
      '" alt="'+esc(f.title+'. '+f.description)+'" src="'+svg+'"></div>';
  }

  function provenance() {
    controls.innerHTML=csvButton;
    exportRows=D.registry.map(r=>({method:r.baseline_id, role:r.protocol, source:r.source_url,
      revision:r.version_or_commit, class:r.implementation, fits:r.verified_fits, limits:r.known_deviations_from_official}));
    const details=D.registry.map(r=>'<details><summary>'+name(r.baseline_id)+'<span>'+r.verified_fits+' fits · '+
      esc(r.version_or_commit.slice(0,12))+'</span></summary><p>'+esc(r.implementation_notes)+'</p><p><strong>Protocol.</strong> '+
      esc(r.known_deviations_from_official)+'</p><p><a href="'+esc(r.source_url)+'" rel="noopener noreferrer" target="_blank">Official source ↗</a> · '+
      esc(r.implementation)+'</p><div class="m2-code">'+esc(r.version_or_commit)+'</div></details>').join('');
    view.innerHTML=lead('Five model families, eight official models',
      'Six isolated CPU environments run upstream code. The readout can differ from a model’s native task. Expand a method for its role, version and limitations.')+
      grid(card('Prediction boundary','Seventy paired folds and fifty patient partitions were checked after replacing every excluded RNA row and library depth. The tensors sent for fitting stayed identical.',
        '<p>Training rows determine paired gene panels, centering, scaling and PCA. The patient panel is fixed by the study manifest. Observed companion features can be used at prediction time. The joint integration experiments are separate, fully observed fits.</p>'),
        card('Cache and verification',D.counts.verified_fits.toLocaleString('en-US')+' fits · '+D.counts.smoke_tests+' smoke tests · '+
        D.verified.toLocaleString('en-US')+' neural checkpoint replays.',
        '<p>Nine smoke payloads matched byte for byte across two isolated installations. The final SpaMosaic fits passed independent checks of all ten requested neighbors. The five complete seed rotations are cached for each external method. Only the 142 available keys per family enter comparisons with GF. The artifact inventory covers '+fmt(D.cacheSize/1e9,2)+' GB of local data.</p>'))+
      '<div class="m2-block m2-gap"><h3>Official implementations</h3>'+details+'</div>'+
      note('All inference checkpoints, embeddings and predictions have per-file hashes. The indexed cache is stored separately from this offline explorer. Older matched local implementations retain their original provenance.')+
      '<p class="m2-minor">Artifact index SHA-256</p><div class="m2-code">'+esc(D.cacheHash)+'</div>';
  }

  function download() {
    if(!exportRows.length)return;
    const columns=Object.keys(exportRows[0]);
    const quote=v=>'"'+String(v??'').replaceAll('"','""')+'"';
    const lines=[columns.map(quote).join(','),...exportRows.map(r=>columns.map(k=>quote(r[k])).join(','))];
    const a=document.createElement('a'), url=URL.createObjectURL(new Blob([lines.join('\r\n')],{type:'text/csv;charset=utf-8'}));
    a.href=url; a.download='SMFVI-M2-'+state.page+'.csv';a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  function updateTables() {
    view.querySelectorAll('.m2-scroll').forEach(box=>{
      const wide = box.scrollWidth>box.clientWidth+1;
      box.classList.toggle('m2-wide',wide);
      if(wide){
        box.tabIndex=0;
        box.setAttribute('role','region');
        box.setAttribute('aria-label',box.querySelector('table').getAttribute('aria-label')+' · scroll for more columns');
      } else {
        for(const key of ['tabindex','role','aria-label'])box.removeAttribute(key);
      }
    });
  }
  window.addEventListener('resize',updateTables);
  function render(focus) {
    root.querySelectorAll('button[data-page]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.page===state.page)));
    ({paired:benchmark,maps:marker,integration:preservation,patient,figures,audit:provenance})[state.page]();
    updateTables();
    if(focus && one(focus))one(focus).focus({preventScroll:true});
  }
  root.addEventListener('change',e=>{
    const key=e.target.dataset.key;
    if(key){state[key]=e.target.value;render(key);}
  });
  root.addEventListener('click',e=>{
    const b=e.target.closest('button');
    if(!b)return;
    if(b.id==='m2-download')return download();
    if(b.dataset.page){state.page=b.dataset.page;render();}
    if(b.dataset.choose){state[b.dataset.choose]=b.dataset.val;render(b.dataset.choose);}
  });
  one('facts').innerHTML='<span><strong>'+D.rawRows.toLocaleString('en-US')+'</strong> paired spots</span>'+
    '<span><strong>14</strong> sections</span><span><strong>3</strong> integration cohorts</span>'+
    '<span><strong>18</strong> patient groups</span><span><strong>5</strong> seeds</span>';
  render();
})();
