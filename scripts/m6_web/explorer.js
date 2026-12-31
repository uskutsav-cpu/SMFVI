(() => {
  'use strict';
  const data = JSON.parse(document.getElementById('m6-data').textContent);
  const lock = JSON.parse(data.files['m6_locked_signatures.json']);
  const provenance = JSON.parse(data.files['m6_cohort_provenance.json']);
  const root = document.getElementById('m6-shell');
  const byId = id => document.getElementById('m6-' + id);
  const all = sel => Array.from(root.querySelectorAll(sel));
  const GF = 'SMFVI_GF';
  const palette = ['#007970','#D47727','#6F5AA6','#3787BC','#B44573','#7F8D29','#cbd6db'];
  const cool = '#226b9c', warm = '#b84820', ink = '#173847', teal = '#00756c', grid = '#d7e2e5';
  const sites = {
    Primary:'Primary', Lung_Metastasis:'Lung metastasis', LN_Metastasis:'Lymph node',
    Cardiac_Metastasis:'Cardiac metastasis', SoftTissue_Relapse:'Soft-tissue relapse'
  };
  const modelLabel = {
    univariate:'Score only', age_sex:'Age and sex', clinical:'Age, sex and metastasis',
    clinical_site:'Age, sex, metastasis and site', huvos:'Age, sex and Huvos grade',
    proliferation:'Proliferation score'
  };
  const label = name => name === GF ? 'SMFVI-GF' : name;
  const number = n => n.toLocaleString('en-US');
  const fmt = (n,d=3) => n == null || !Number.isFinite(n) ? '—' : n.toFixed(d);
  const pct = (x,d=1) => fmt(100*x,d)+'%';
  const signed = (n,d=3) => n == null ? '—' : (n>0?'+':'')+fmt(n,d);
  const pval = p => p == null ? '—' : p<.001 ? p.toExponential(1) : fmt(p);
  const range = (a,b,d=3) => a == null || b == null ? '—' : `[${fmt(a,d)}, ${fmt(b,d)}]`;
  const estimate = (r,key,d=3) => r[key] == null ? '—' : `${fmt(r[key],d)} ${range(r[key+'_lo'],r[key+'_hi'],d)}`;
  const ci = (r,key='hr',d=2) => r[key] == null ? '—' : `${fmt(r[key],d)} ${range(r.lower,r.upper,d)}`;
  const escapeText = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
  const icon = color => `<i class="m6-i" style="background:${color}" aria-hidden="true"></i>`;
  const stateName = j => j === 6 ? 'Unclassified' : 'S'+(j+1);
  const decode = str => Uint8Array.from(atob(str), c => c.charCodeAt(0));
  const pick = (rows,filter) => rows.filter(r=>Object.keys(filter).every(k=>r[k] === filter[k]));
  const one = (rows,filter) => pick(rows,filter)[0];
  const options = (id,values,labels=label) => {
    const control = byId(id), current = control.value;
    control.replaceChildren(...values.map(v=>new Option(labels(v),v)));
    if (values.includes(current)) control.value=current;
  };
  const table = (title,headers,rows,selected=-1) =>
    `<div class="m6-scroll" tabindex="0" role="region" aria-label="${escapeText(title)}"><table aria-label="${escapeText(title)}"><thead><tr>${
      headers.map(h=>`<th scope="col">${h}</th>`).join('')
    }</tr></thead><tbody>${rows.map((row,i)=>`<tr${i===selected?' class="m6-active"':''}>${
      row.map(cell=>`<td>${cell}</td>`).join('')
    }</tr>`).join('')}</tbody></table></div>`;
  const caption = text => `<div class="m6-caption">${text}</div>`;
  const detail = (name,content) => `<details><summary>${name}</summary>${content}</details>`;
  const render = (id,html) => { byId(id).innerHTML=html; };
  const included=data.sections.filter(r=>r.included===1);
  const patients=[...new Set(included.map(r=>r.patient_id))].sort();
  const tissues = patient => included.filter(r=>r.patient_id===patient).sort(
    (a,b)=>Number(b.lesion_site==='Primary')-Number(a.lesion_site==='Primary') || a.gsm.localeCompare(b.gsm));
  const nSpots = data.section_fractions.filter(r=>r.method===GF).reduce((n,r)=>n+r.n,0);
  const primary = one(data.cox,{signature:GF,cohort:'TARGET-OS',model:'univariate'});
  const verdict = primary.p>=.05 ? 'The primary test did not establish a survival association.'
    : (primary.hr<1 ? 'The observed association ran opposite to the proposed risk direction.' :
                       'Higher scores were associated with higher mortality in this cohort.');
  render('primary',`<div class="m6-kicker">Primary test · TARGET-OS</div>
    <b>HR ${fmt(primary.hr,2)} &nbsp;·&nbsp; P = ${pval(primary.p)}</b>
    <p>95% CI ${range(primary.lower,primary.upper,2)} per SD &nbsp;·&nbsp; ${primary.deaths} deaths among ${primary.n} patients</p>
    <p>${verdict}</p>`);
  render('cohort-size',`${number(nSpots)} spots in ${included.length} sections from ${patients.length} patients`);
  options('patient',patients,p=>'Patient '+p.slice(-2)+' · '+tissues(p).map(s=>s.title).join(' + '));
  options('method',data.methods);
  options('score',data.names);
  options('signature',data.names);
  let activeState=-1;
  function chooseState(j) {
    activeState = activeState===j ? -1 : j;
    const focused = document.activeElement;
    const id = focused?.dataset?.m6State;
    const parent = focused?.closest('#m6-state-table') ? 'state-table' : 'key';
    drawTissue();
    if (id != null) byId(parent).querySelector(`[data-m6-state="${id}"]`)?.focus({preventScroll:true});
  }
  function drawMap(canvas,section,method) {
    const {gsm,title}=section, xy=decode(data.maps[gsm].xy), state=decode(data.maps[gsm][method]);
    const w=560,h=274,res=2;
    canvas.width=w*res;
    canvas.height=h*res;
    const ctx=canvas.getContext('2d');
    ctx.scale(res,res);
    const x=[],y=[],counts=Array(7).fill(0);
    for (let i=0;i<state.length;i++) {
      x.push(.05*xy[2*i]); y.push(.05*Math.sqrt(3)*xy[2*i+1]);
      counts[state[i]]++;
    }
    const xmin=Math.min(...x), xmax=Math.max(...x), ymin=Math.min(...y), ymax=Math.max(...y);
    const scale=Math.min((w-26)/(xmax-xmin+.1),(h-36)/(ymax-ymin+.1));
    const xx=x.map(v=>w/2+(v-(xmax+xmin)/2)*scale);
    const yy=y.map(v=>(h-18)/2+(v-(ymax+ymin)/2)*scale);
    for (let i=0;i<state.length;i++) {
      ctx.fillStyle=activeState<0 || activeState===state[i] ? palette[state[i]] : '#dfe7e9';
      ctx.beginPath(); ctx.arc(xx[i],yy[i],scale*.046,0,Math.PI*2); ctx.fill();
    }
    ctx.fillStyle=ink; ctx.fillRect((w-scale)/2-18,h-12,scale,2.6);
    ctx.font='600 13.5px system-ui'; ctx.fillText('1 mm',(w+scale)/2-11,h-6);
    const frac = counts.map((n,j)=>`<span>${icon(palette[j])}${j===6?'U':stateName(j)} ${pct(n/state.length)}</span>`).join('');
    canvas.parentNode.querySelector('.m6-counts').innerHTML=frac;
    canvas.setAttribute('aria-label',`${title}, ${sites[section.lesion_site]}, ${number(state.length)} spots. State fractions listed below.`);
    function nearest(e) {
      const box=canvas.getBoundingClientRect();
      const a=w*(e.clientX-box.left)/box.width, b=h*(e.clientY-box.top)/box.height;
      let best=Infinity, index=-1;
      for(let i=0;i<state.length;i++) {
        const d=(xx[i]-a)**2+(yy[i]-b)**2;
        if (d<best) {best=d;index=i;}
      }
      return best<=Math.max(4,.06*scale)**2 ? index : -1;
    }
    canvas.addEventListener('pointermove',e=>{
      const i=nearest(e);
      canvas.title=i<0 ? '' : `${title} · ${stateName(state[i])} · array (${xy[2*i]}, ${xy[2*i+1]})`;
    });
    canvas.addEventListener('click',e=>{const i=nearest(e);if (i>=0) chooseState(state[i]);});
  }
  function stateButton(j,compact=false) {
    const symbol=j<0 ? 'All states' : icon(palette[j])+stateName(j);
    return `<button type="button" class="${compact?'m6-state':''}" aria-pressed="${activeState===j}" data-m6-state="${j}">${symbol}</button>`;
  }
  function patientPairs(method,j) {
    const key=j===6 ? 'background':'state'+(j+1);
    const group=pick(data.patient_site,{method});
    const lines=patients.map(patient_id=>{
      const a=one(group,{patient_id,lesion_site:'Primary'});
      const b=one(group,{patient_id,lesion_site:'Lung_Metastasis'});
      if (!a || !b) return '';
      const p=a[key]*100, m=b[key]*100;
      return `<div class="m6-pair" title="Primary ${fmt(p,1)}% · Lung ${fmt(m,1)}%">
        <span>${patient_id.slice(-2)}</span><div class="m6-track">
        <i style="left:${p}%;background:${cool};margin-top:-2px"></i>
        <i style="left:${m}%;background:${warm};margin-top:2px"></i></div>
        <strong>${signed(m-p,1)} pp</strong></div>`;
    }).join('');
    return `<div class="m6-legend"><b>Paired patients</b><span>${icon(cool)}Primary</span><span>${icon(warm)}Lung</span></div>
      ${lines}${caption('Each track runs from 0% to 100%. Numbers at right give the within-patient change.') }`;
  }
  function drawTissue() {
    const method=byId('method').value, r=tissues(byId('patient').value);
    const states=pick(data.state_contrasts,{method});
    const fractions=pick(data.section_fractions,{method});
    byId('maps').classList.toggle('m6-one',r.length===1);
    render('maps',r.map(d=>{
      const n=one(fractions,{gsm:d.gsm}).n;
      return `<div class="m6-sheet"><div class="m6-map-head"><b>${d.title} · ${sites[d.lesion_site]}</b>
        <span class="m6-small">${d.gsm} &nbsp; / &nbsp; ${number(n)} spots</span></div>
        <canvas role="img"></canvas><div class="m6-counts"></div></div>`;
    }).join(''));
    all('#m6-maps canvas').forEach((el,i)=>drawMap(el,r[i],method));
    render('key',[-1,0,1,2,3,4,5,6].map(j=>stateButton(j)).join(''));
    let note=activeState<0 ? 'Select a state or a spot to highlight its distribution.' :
      `<b>${stateName(activeState)}</b> · `+r.map(d=>{
        const f=one(fractions,{gsm:d.gsm});
        const z=f[activeState===6?'background':'state'+(activeState+1)];
        return `${d.title} ${number(Math.round(f.n*z))} of ${number(f.n)} spots (${pct(z)})`;
      }).join(' &nbsp; / &nbsp; ');
    if (activeState>=0) note+='.';
    if (r.some(d=>!d.primary_contrast)) note+=' Other lesion sites are descriptive projections.';
    if (r[0].patient_id.endsWith('_10')) note+=' These are serial lung tumors.';
    if (r[0].patient_id.endsWith('_11')) note+=' These are two sections from one lung tumor.';
    render('map-note',note+' U means unclassified. Each image has its own 1 mm scale bar.');
    const rows=states.map((s,j)=>[stateButton(j,true),pct(s.primary),pct(s.lung),signed(100*s.difference,1),pval(s.exact_p),pval(s.maxT_p)]);
    const rest = ['primary','lung'].map(k=>1-states.reduce((sum,r)=>sum+r[k],0));
    rows.push([stateButton(6,true),pct(rest[0]),pct(rest[1]),signed((rest[1]-rest[0])*100,1),'—','—']);
    render('state-table',table('State occupancy by site',['State','Primary','Lung','Δ, pp','Exact P','Max P'],rows,activeState));
    const j=activeState<0 ? states.reduce((idx,row,i)=>Math.abs(row.difference)>Math.abs(states[idx].difference)?i:idx,0) : activeState;
    const focus=j===6 ? '<div class="m6-focus">Components smaller than seven spots</div>' :
      `<div class="m6-focus">${states[j].leading_genes.split(' ').join(' · ')}</div>`;
    const intro= j===6 ? 'Excluded from state contrasts' : 'Top five genes by standardized expression in this state';
    render('selected-state',`<h4>${icon(palette[j])}${stateName(j)} · ${activeState<0?'Largest absolute shift':'Selected area'}</h4>
      ${caption(intro)}${focus}${patientPairs(method,j)}`);
    all('[data-m6-state]').forEach(b=>b.addEventListener('click',()=>chooseState(+b.dataset.m6State)));
  }
  function comparisons() {
    const selected=data.methods.indexOf(byId('method').value);
    const rows=data.methods.map(m=>{
      const r=one(data.readout_summary,{model:m}), s=one(data.site_tests,{method:m});
      return [label(m),estimate(r,'pearson',4),m===GF?'Reference':signed(r.gf_minus_model,4)+' '+range(r.delta_lo,r.delta_hi,4),
        pval(r.holm_p),fmt(s.lopo_auc,4),pval(s.lopo_p),pval(s.lopo_holm),pval(s.maxT_p),pval(s.maxT_holm)];
    });
    render('compare',table('Spatial comparison',['Method','Mean r [95% CI]','GF − method [95% CI]','Holm P','Site AUC','Exact P','AUC Holm P','Max P','Max Holm P'],rows,selected));
    const changes = data.methods.map(m=>{
      const d=one(data.graph_sensitivity,{method:m});
      return [label(m),d.tiny_degree,d.different_sections+' / 25',fmt(d.state_ari),
        d.shared_same_sign+' / 24',fmt(d.prior_lopo_auc,4),fmt(d.canonical_lopo_auc,4),
        pval(d.prior_maxT_p),pval(d.canonical_maxT_p)];
    });
    const g=data.graph_sensitivity[selected];
    render('graph', `<p>The graph update changed patches in ${g.different_sections} of 25 ${label(g.method)} sections. The two versions share ${g.shared_same_sign} of 24 markers with matching directions.</p>`+
      table('Graph sensitivity',['Method','Tiny degrees','Changed sections','State ARI','Same sign','Prior AUC','Current AUC','Prior max P','Current max P'],changes,selected));
    const extras = data.readout_summary.map(r=>[label(r.model),fmt(r.relative_rmse),fmt(r.moran_mae),
      fmt(r.depth_hsic),pct(r.adjacency_agreement),pct(r.coverage),fmt(r.h0_bottleneck),fmt(r.h1_bottleneck),fmt(r.seed_ari)]);
    render('diagnostics',detail('Spatial diagnostics',table('Spatial diagnostics',['Method','Relative RMSE','Moran MAE','Depth HSIC','Neighbor agreement','Classified','H₀ error','H₁ error','Seed ARI'],extras,selected)+
      caption('Relative RMSE uses a training-mean reference. H₀ and H₁ are landmark bottleneck distances. Agreement with neighbors measures smoothness. Seed ARI compares local partitions and does not apply to deterministic PCA.')));
  }

  const svg = (title,h,body) => `<svg class="m6-chart" viewBox="0 0 480 ${h}" role="img" aria-label="${escapeText(title)}"><title>${escapeText(title)}</title>${body}</svg>`;
  const line=(x1,y1,x2,y2,color=grid,width=1,dashed=false)=>`<line x1="${x1}" x2="${x2}" y1="${y1}" y2="${y2}" stroke="${color}" stroke-width="${width}" ${dashed?'stroke-dasharray="5 4"':''}/>`;
  const text=(x,y,n,anchor='middle',color=null,bold=false)=>`<text x="${x}" y="${y}" text-anchor="${anchor}" ${color?'style="fill:'+color+'"':''} ${bold?'class="m6-bold"':''}>${escapeText(n)}</text>`;
  const path=(points,color)=>`<path d="${points}" stroke="${color}" stroke-width="2.3" fill="none" stroke-linejoin="round"/>`;
  const xFrac = n => 64+391*n, yFrac=n=>212-193*n;
  function probabilityGrid(left=64) {
    return [0,.25,.5,.75,1].map(p=>line(left,yFrac(p),455,yFrac(p))+text(left-11,yFrac(p)+5,pct(p,0),'end')).join('');
  }
  function kmPlot(filter,test) {
    const split=byId('split').value;
    const km=pick(data.km_curves,{...filter,split});
    const median=split==='median';
    const groups=median ? ['Low','High']:['Low','Middle','High'];
    const colors=median ? [cool,warm] : [cool,'#7759a9',warm];
    const spacing=Math.max(1,Math.ceil(Math.max(...km.map(r=>r.time))/48));
    const ticks=[0,1,2,3,4].map(i=>spacing*i);
    const left=84;
    const xx=t=>left+(455-left)*t/(48*spacing);
    const legend=groups.map((g,j)=>`<span>${icon(colors[j])}${g}</span>`).join('')+'<span>│ Censored</span>';
    let body=probabilityGrid(left)+ticks.map(t=>text(xx(12*t),233,t)).join('')+text(269,252,'Follow-up (years)');
    body+=text(5,277,'Number at risk','start',ink,true);
    groups.forEach((g,j)=>{
      const rows=pick(km,{group:j});
      let points='M'+left+',19', censor='';
      for(const r of rows) {
        const x=xx(r.time), y=yFrac(r.survival);
        points+=` H${x} V${y}`;
        if (r.censored) censor+=line(x,y-5,x,y+5,colors[j],1.45);
      }
      body+=path(points,colors[j])+censor+text(5,299+22*j,g,'start',colors[j],true);
      body+=ticks.map(t=>{
        const n=rows.filter(r=>r.time>=12*t-1e-9).reduce((sum,r)=>sum+r.censored+r.deaths,0);
        return text(xx(12*t),299+22*j,n,'middle',colors[j],true);
      }).join('');
    });
    const def=median ? `High scores exceed the cohort median (${fmt(test.median)}).` :
      `Tertile boundaries are ${fmt(test.third1)} and ${fmt(test.third2)}. Boundary values stay in the lower group.`;
    const comparison=median ? `Log-rank P = ${pval(test.median_p)} · Holm P = ${pval(test.median_holm)}` :
      `Omnibus P = ${pval(test.tertile_p)} · Holm P = ${pval(test.tertile_holm)}<br>Ordered trend P = ${pval(test.trend_p)} · Holm P = ${pval(test.trend_holm)}`;
    return `<div class="m6-legend">${legend}</div>`+svg(`${filter.cohort} survival for ${label(filter.signature)} by ${split}`,median?336:358,body)+
      `<b>${comparison}</b>`+caption(def);
  }
  function rocPlot(filter) {
    const r=one(data.metastasis,filter), rows=pick(data.roc,filter);
    let body=probabilityGrid();
    body+=line(64,212,455,19,'#648294',1.25,true);
    body+=[0,.25,.5,.75,1].map(v=>text(xFrac(v),234,pct(v,0))).join('')+text(260,256,'False positive rate');
    body+=path('M'+rows.map(row=>[xFrac(row.fpr),yFrac(row.tpr)].join(',')).join(' L'),teal);
    return `<h4>Five-year metastasis</h4>
      <p>${r.cases} cases · ${r.controls} controls &nbsp; / &nbsp; Sensitivity on the vertical axis</p>`+
      svg('GSE21257 receiver operating characteristic',268,body)+
      `<p><b>AUC ${ci(r,'auc',3)}</b> &nbsp;·&nbsp; 95% CI</p>
      <p>Mann–Whitney P = ${pval(r.p)} · Holm P = ${pval(r.holm_p)}</p>`+
      caption('The 34 cases include 14 patients with metastases at diagnosis and 20 who developed them later. Selection by outcome prevents estimating incidence.');
  }
  function histogram(filter,r) {
    const auc=r.endpoint==='metastasis_AUC';
    const key=filter.cohort+'__'+filter.signature+(auc?'__auc':'__wald_z');
    const values=data.nulls[key].filter(x=>x!==null);
    const bound=Math.max(2,Math.ceil(Math.max(Math.abs(r.observed),...values.map(Math.abs))));
    const lo=auc?0:-bound, hi=auc?1:bound, bins=32;
    const xx=v=>48+406*((v-lo)/(hi-lo));
    const counts=Array(bins).fill(0);
    for(const value of values) counts[Math.min(bins-1,Math.floor(bins*(value-lo)/(hi-lo)))]++;
    const step=Math.ceil(Math.max(...counts)/40)*20;
    const yy=n=>155-129*n/(2*step);
    let body=[0,step,2*step].map(v=>line(48,yy(v),454,yy(v))+text(38,yy(v)+5,v,'end')).join('');
    body+=counts.map((n,i)=>`<rect x="${48+406*i/bins}" y="${yy(n)}" width="${406/bins-1}" height="${155-yy(n)}" fill="#8fb4c4"><title>${n} sets</title></rect>`).join('');
    body+=line(xx(auc ? .5 : 0),22,xx(auc ? .5 : 0),155,ink,1.2,true);
    body+=line(xx(r.observed),15,xx(r.observed),155,warm,2.5);
    body+=[0,1,2,3,4].map(i=>{const v=lo+i*(hi-lo)/4;return text(xx(v),177,v);}).join('');
    body+=text(252,200,auc?'AUC':'Unadjusted Cox Wald z');
    return `<h4>${auc?'Five-year metastasis':'Overall survival'}</h4>
      <div class="m6-legend"><span>${icon('#8fb4c4')}Matched sets</span><span>${icon(warm)}Observed ${fmt(r.observed)}</span><span>Dashed line at ${auc ? .5 : 0}</span></div>`+
      svg('Matched gene sets and observed statistic',211,body)+
      `<b>Empirical P = ${pval(r.empirical_p)} · Holm P = ${pval(r.empirical_holm)}</b>`+
      caption(`${r.extreme} of ${number(r.n)} at least as extreme · central 95% ${range(r.null_lower,r.null_upper)} · ${r.failed} failed fits`);
  }
  function forest(filter) {
    const rows=pick(data.cox,{cohort:filter.cohort,model:'univariate'});
    const order=data.names.filter(s=>rows.some(r=>r.signature===s));
    const width=Math.ceil(Math.max(...rows.map(r=>Math.max(Math.abs(Math.log2(r.lower)),Math.abs(Math.log2(r.upper)))))*4)/4;
    const bound=Math.max(1,width);
    const xx=v=>246+106*Math.log2(v)/bound;
    const h=37*order.length+54;
    let body=[.5,1,2].map(v=>line(xx(v),16,xx(v),h-35,v===1?ink:grid,1,v===1)+text(xx(v),h-10,v)).join('');
    order.forEach((s,i)=>{
      const r=one(rows,{signature:s}), y=32+i*37, selected=s===filter.signature, c=selected?teal:'#526d7c';
      body+=text(4,y+5,label(s),'start',c,selected)+line(xx(r.lower),y,xx(r.upper),y,c,2)+
        `<circle cx="${xx(r.hr)}" cy="${y}" r="${selected?5.5:4.2}" fill="${c}"><title>${label(s)} ${ci(r)}</title></circle>`+
        text(476,y+5,fmt(r.hr,2),'end',c,selected);
    });
    return '<h4>Unadjusted mortality hazards</h4><p>Hazard ratio per score SD with 95% CI</p>'+
      svg('Hazard ratios on a log scale',h,body)+caption('The dashed line marks HR 1. A value below 1 indicates a lower fitted hazard as the fixed score increases. All score directions are frozen.');
  }
  function drawComparison() {
    const cohort=byId('cohort').value, signature=byId('score').value;
    const endpoint=byId('endpoint').value;
    const auc=endpoint==='metastasis_AUC';
    const paired=pick(data.paired_discrimination,{cohort,endpoint});
    const nulls=pick(data.matched_null,{cohort,endpoint:auc?'metastasis_AUC':'OS_Wald_z'});
    const rows=data.names.map(name=>{
      const f={cohort,signature:name};
      const r=one(paired,f), test=auc?one(data.metastasis,f):one(data.cox,{...f,model:'univariate'});
      const control=one(nulls,f);
      if (!r || !test || !control) return [label(name),'Insufficient coverage','—','—','—','—','—','—','—'];
      return [label(name),auc?ci(test,'auc',3):ci(test),pval(test.p),pval(test.holm_p),estimate(r,'fixed'),
        name==='Proliferation'?'Reference':estimate(r,'minus_proliferation'),
        name===GF?'Reference':estimate(r,'gf_minus_score'),pval(control.empirical_p),pval(control.empirical_holm)];
    });
    const stat=auc?'AUC':'Fixed C';
    render('compared',table('Score comparisons',['Score',auc?'AUC [DeLong CI]':'HR [95% CI]',auc?'MW P':'Wald P','Holm P',stat+' [bootstrap CI]',
      'Δ vs proliferation','GF − score','Matched P','Matched Holm P'],rows,data.names.indexOf(signature))+
      caption('All intervals are 95%. Differences compare '+(auc?'AUC values.':'fixed-direction concordance values.')+(auc?' MW denotes the two-sided Mann–Whitney test.':'')));
  }
  function drawClinical() {
    const cohort=byId('cohort').value, signature=byId('score').value, filter={cohort,signature};
    const geo=cohort==='GSE21257';
    options('endpoint',geo?['Harrell_C','metastasis_AUC']:['Harrell_C'],v=>v==='Harrell_C'?'Overall survival':'Five-year metastasis');
    drawComparison();
    const tests=one(data.logrank,filter), match=one(data.coverage,filter);
    const rows=pick(data.cox,filter), uv=one(rows,{model:'univariate'});
    all('#m6-outcomes .m6-clinical, #m6-outcomes #m6-null, #m6-outcomes #m6-cox').forEach(el=>{el.hidden=!uv;});
    if (!uv) {
      render('analysis','<div class="m6-head-stat">This score failed the fixed assay coverage rule and was not evaluated.</div>');
      render('sample','');
      return;
    }
    render('sample',`${uv.n} patients · ${uv.deaths} deaths · ${uv.n-uv.deaths} censored · ${match.matched} of ${match.locked} genes observed`);
    render('analysis',`<div class="m6-head-stat"><b>${cohort} &nbsp; / &nbsp; ${label(signature)} &nbsp; · &nbsp; Unadjusted HR ${ci(uv)} &nbsp; · &nbsp; Wald P = ${pval(uv.p)}</b>
      <p>Fixed C = ${fmt(uv.fixed_c)} &nbsp; · &nbsp; Model C = ${fmt(uv.c_index)} &nbsp; · &nbsp; 95% interval per SD of the cohort score.</p></div>`);
    render('caveat',geo
      ? 'All 23 deaths occurred among the 34 patients selected for the metastasis group. The SMFVI-GF and scVI scores tied on five-year AUC. Proliferation ranked highest. No score passed Holm correction for this outcome.'
      : 'The frozen SMFVI-GF score did not establish a survival association. MEFISTO and MISO passed Holm correction for their secondary unadjusted tests in TARGET-OS. Neither association replicated in GSE21257.');
    render('km',kmPlot(filter,tests));
    render('side',geo?rocPlot(filter):forest(filter));
    const fitted=rows.map(r=>[modelLabel[r.model]||r.model,r.n,r.deaths,ci(r,'hr',3),pval(r.p),pval(r.holm_p),fmt(r.c_index),fmt(r.fixed_c),pval(r.ph_score_p),pval(r.ph_global_p),escapeText(r.status==='ok'?r.ph_status:r.status)]);
    render('cox',table('Models for '+label(signature),['Adjustment','N','Deaths','HR [95% CI]','Wald P','Holm P','Fitted C','Fixed C','PH P','Global PH P','Status'],fitted)+
      caption(geo?'The Huvos response grade was measured after treatment, so that model is a sensitivity analysis.':'Metastasis refers to presentation at diagnosis. Site distinguishes axial and appendicular tumors where recorded.'));
    render('null',`<p>${match.universe} measured genes in the control pool before exclusions · ${pct(match.fraction_exact_bin)} of slots matched in the exact decile</p>
      <div class="m6-grid m6-nullgrid" style="margin-top:18px">${pick(data.matched_null,filter).map(r=>'<div>'+histogram(filter,r)+'</div>').join('')}${geo?'':`<div><h4>Comparison with proliferation</h4>
        <p>${signature==='Proliferation'?'This is the fixed eight-gene proliferation reference.':'The fixed C difference from the eight-gene proliferation score was <b>'+estimate(one(data.paired_discrimination,{...filter,endpoint:'Harrell_C'}),'minus_proliferation')+'</b> with its paired 95% interval.'}</p>
        <p>The reference has one positive arm. The other scores have equally weighted positive and negative arms in the discovery panel.</p>
        <p>The matched controls sample without replacement within each set. They exclude this score’s genes. The mean absolute percentile gap from the matched genes was ${fmt(100*match.mean_abs_rank_gap,1)} percentage points.</p></div>`}</div>`);
  }

  function drawGenes() {
    const signature=byId('signature').value;
    const record=lock.signatures[signature];
    const weights=Object.entries(record.weights).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])||a[0].localeCompare(b[0]));
    const stability=pick(data.marker_stability,{method:signature});
    const largest=Math.max(...weights.map(([,w])=>Math.abs(w)));
    const control=signature==='Proliferation', bulk=signature==='Pseudobulk';
    const arm=(sign,title,color)=>{
      const rows=weights.filter(([,w])=>sign*w>0).map(([gene,w])=>{
        const s=one(stability,{gene});
        return `<div class="m6-gene"><b>${escapeText(gene)}</b><div aria-hidden="true"><i style="width:${100*Math.abs(w)/largest}%;background:${color}"></i></div><code>${signed(w,4)}</code><span>${s?s.selection_count+'/'+s.folds:'—'}</span></div>`;
      }).join('');
      return `<div class="m6-arm"><h4>${icon(color)}${title}</h4><div class="m6-small m6-gene"><b>Gene</b><span>Magnitude</span><span>Weight</span><span>Folds</span></div>${rows}</div>`;
    };
    const description=control?'Eight pre-specified proliferation genes each carry a weight of 0.125.':
      bulk?'The non-spatial reference uses standardized differences between patient-site pseudobulk expression profiles.':
      'Each state contributes its standardized patch center in proportion to its lung-minus-primary occupancy shift. The 12 strongest positive and 12 strongest negative genes each form one arm.';
    render('genes',`<p style="margin:0 0 18px">${description}</p><div class="m6-grid">${
      control?arm(1,'Proliferation',teal):arm(1,'Lung-associated arm',warm)+arm(-1,'Primary-associated arm',cool)
    }</div>`);
    const message = control || bulk ? 'Fold counts apply only to the six spatial scores.' :
      'Folds count how often each gene was retained with the same sign across 14 leave-one-patient-out fits. No genes were reselected using these counts.';
    render('selection',`${message}<br>Signature SHA-256 &nbsp; <code>${record.sha256}</code>`);
    const coverage=pick(data.coverage,{signature}).map(r=>[r.cohort,r.matched+' / '+r.locked,pct(r.mass),pct(r.minimum_arm),escapeText(r.omitted||'None')]);
    render('assay',table('Retained gene coverage',['Cohort','Genes','Weight retained','Least covered arm','Unmatched symbols'],coverage));
  }
  function save(blob,name) {
    const target=document.createElement('a');
    target.href=URL.createObjectURL(blob);
    target.download=name;
    document.body.append(target); target.click(); target.remove();
    setTimeout(()=>URL.revokeObjectURL(target.href),3000);
  }
  function downloads() {
    const names=['m6_locked_signatures.json','REPORT.md','ESTIMATES.md','CLINICAL_SOURCES.md','m6_cohort_provenance.json','M6_PROTOCOL.md','cox.csv','logrank.csv','metastasis.csv','paired_discrimination.csv','matched_null.csv',...Object.keys(data.arrays)];
    options('filename',names.concat(Object.keys(data.files).filter(n=>!names.includes(n)).sort()));
    function fileInfo() {
      const key=byId('filename').value;
      const value=data.arrays[key] ? decode(data.arrays[key]) : data.files[key];
      const rows=key.endsWith('.csv') ? number(value.trim().split('\n').length-1)+' data rows · ' : '';
      render('file-info',rows+number(new Blob([value]).size)+' bytes · '+key.split('.').pop().toUpperCase());
    }
    fileInfo();
    byId('filename').addEventListener('change',fileInfo);
    byId('download').addEventListener('click',()=>{
      const name=byId('filename').value;
      if (data.arrays[name]) {
        save(new Blob([decode(data.arrays[name])],{type:'application/octet-stream'}),name);
        return;
      }
      const type=name.endsWith('.csv')?'text/csv':(name.endsWith('.json')?'application/json':'text/markdown');
      save(new Blob([data.files[name]],{type:type+';charset=utf-8'}),name);
    });
    for (const ext of ['pdf','svg']) {
      byId(ext).addEventListener('click',()=>save(new Blob([decode(data.figure[ext])],{type:ext==='svg'?'image/svg+xml':'application/pdf'}),'fig9_m6_osteosarcoma.'+ext));
    }
    const first=[...Object.values(provenance.downloads),...provenance.unsuccessful_requests].map(r=>r.started_utc).sort()[0];
    const utc=t=>t.slice(0,19).replace('T',' ')+' UTC';
    render('integrity',`<p>GSE293065 signatures frozen</p><b>${utc(lock.frozen_utc)}</b>
      <p>First external file request on record</p><b>${utc(first)}</b>
      <p>Clinical score analysis started</p><b>${utc(provenance.analysis_started_utc)}</b>
      <p>Git commit containing the lock</p><code>${provenance.lock_commit}</code>
      <p>SHA-256 of the canonical lock payload</p><code>${lock.sha256}</code>
      <p>SHA-256 of the complete file</p><code>${provenance.lock_file_sha256}</code>`+
      caption('The repository records a pre-specified retrospective analysis of public cohorts. The signature file also lists the SHA-256 digest of each input and weight vector.'));
  }
  function switchView(view) {
    all('[data-m6-view]').forEach(el=>{
      const active=el.dataset.m6View===view;
      el.setAttribute('aria-pressed',String(active));
      byId(el.dataset.m6View).hidden=!active;
    });
    if (view==='files' && !byId('figure').hasAttribute('src'))
      byId('figure').src='data:image/svg+xml;base64,'+data.figure.svg;
    if (view==='outcomes') drawClinical();
    if (view==='weights') drawGenes();
  }
  all('[data-m6-view]').forEach(el=>el.addEventListener('click',()=>switchView(el.dataset.m6View)));
  byId('method').addEventListener('change',()=>{activeState=-1;drawTissue();comparisons();});
  byId('patient').addEventListener('change',drawTissue);
  byId('signature').addEventListener('change',drawGenes);
  byId('endpoint').addEventListener('change',drawComparison);
  ['score','cohort','split'].forEach(id=>byId(id).addEventListener('change',drawClinical));
  drawTissue();
  comparisons();
  downloads();
})();
