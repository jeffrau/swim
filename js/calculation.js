"use strict";
let running=null, contribution=0, palette='reds', probe;
let energy_limits=null,signed_palette='diverging',zone_geometry=null;
const palette_options=[...Object.keys(palettes).map(k=>[k,titleCase(k)]),['ember','Ember'],
  ['sea','Ocean'],['gray','Greyscale'],['diverging','Blue–red']];
let limits={},logarithmic=false;
const scale_key=()=>contribution+(logarithmic?'_log':'_linear');
const geometries={path:'Momentum path',plane:'Momentum plane',powder:'Powder average'};
const channels=['Total','TT','LL','TL'];
const projections={neutron:'Unpolarized neutrons',trace:'Spin trace'};
const labels={path:'Path',plane:'Plane',powder:'Powder'};
const rangeFields=(label,low,high,a,b)=>field(label,'<span class="inline">'+num(low,a,label+' minimum',false,String)+' to '+num(high,b,label+' maximum',false,String)+'</span>');
function precisionNote(m,p) {
  if (p.L>4 || m.cell.dimension!==3 || m.sites.length!==4 ||
      p.lo>.01 || p.hi<=0) return '';
  // Custom models have no material identifier. Warn for the matching grid and
  // geometry without assuming that the current couplings are Thompson's.
  try {
    if (p.kind==='path' && !pathSamples(m,p).points.some(q=>q.every(i=>i%p.L===0))) return '';
  } catch {return '';}
  return '<p class="error">On small grids, Thompson tests found TT precision differences near Γ below 0.01 meV. Check this region against a reference before interpreting it.</p>';
}
function samples(m,p) {
  check_grid(m,p);
  if (p.kind==='path') return plural(path_layout(m,p).count,'momentum point');
  check_map(m,p);
  if (p.kind==='plane') return p.plane.n+' × '+p.plane.n+' points';
  return p.powder.n+' radii · '+p.powder.angles+' directions';
}
function append_waypoint(row) {
  if (plan.path.length && norm(sub(plan.path.at(-1).slice(1),row.slice(1)))<1e-10) return;
  plan=clone(plan);plan.path.push([...row]);persist();render();
}
function suggested_grid(p) {
  const coords=p.path.flatMap(row=>row.slice(1));
  const largest=coords.reduce((max,v)=>Math.max(max,Math.abs(v)),0);
  const max=Math.min(max_grid(model,p),Math.floor(1e6/largest));
  if (p.L>max) return;
  const fits=L=>coords.every(x=>Math.abs(L*x-Math.round(L*x))<1e-8);
  for (let L=p.L;L<=max;L++) if (fits(L)) return L;
  for (let L=p.L-1;L>=1;L--) if (fits(L)) return L;
}
function grid_note(m,p) {
  const {minimum}=grid_bytes(m,p);
  return '<details class="grid-note"><summary>'+ (p.L**m.cell.dimension).toLocaleString()+
    ' internal momenta · ≥ '+decimal(minimum/2**20)+' MiB</summary>'+
    '<p>Each momentum needs exchange, Hamiltonian, eigenvector and correlation tables. The estimate includes those tables and one response with its output copy. Temporary workspace depends on the bands and broadening, so a run can still exhaust the 1 GiB heap.</p>'+
    (p.kind==='path'?'<p>Choose L divisible by every waypoint denominator.</p>':
      '<p>Off-grid samples use linear interpolation along each periodic axis. Basis phases and neutron projection use the requested Q. Increase L to check convergence.</p>')+'</details>';
}
function sampling_note(p) {
  return '<details class="sampling-note"><summary>Sampling limits</summary>'+
    '<p>The worker accepts up to eight sites, 2,048 bond pairs and 2–2,048 energies. '+
    (p.kind==='path'?'Each segment includes every grid point on the line.':'The worker solves each distinct reduced momentum once.')+'</p>'+
    '<p>Studio budgets 64 MiB for sampling arrays, separate from the worker heap.</p></details>';
}
function measurePanel() {
  const p=plan;
  let html=block('Measurement',
    field('Projection',choose('channel',Object.entries(projections),p.channel,'Projection')));
  if (p.kind==='path') {
    const rows=p.path.map(([name,...point],i)=>'<div class="path-row">'+textBox('path.'+i+'.0',name,'Label '+(i+1),20)+
      point.map((v,j)=>num('path.'+i+'.'+(j+1),v,'Point '+(i+1)+' '+'hkl'[j])).join('')+
      tool('remove:'+i,'close','Remove point '+(i+1))+'</div>').join('');
    const markers=zone_geometry?.points.map(({row},i)=>btn('zone_point:'+i,esc(row[0]),'',
      'title="'+esc(coord(row.slice(1)))+'" aria-label="Append '+esc(row[0])+'"')).join('');
    const L=suggested_grid(p);
    html+=block('Waypoints',
      (markers?'<div class="zone-points">'+markers+'</div>':'')+
      (rows?'<div class="path-row muted"><span>Label</span><i>h</i><i>k</i><i>l</i></div>'+rows:
        '<p class="hint">Click points in the Brillouin zone or enter coordinates below.</p>')+
      '<div class="row">'+plus('waypoint','Add point')+'<span class="muted">Primitive r.l.u.</span></div>'+
      field('Grid length <i>L</i>',num('L',p.L,'Grid length'))+
      (L && L!==p.L?btn('fit_grid','Use compatible grid L = '+L,'small'):'')+grid_note(model,p),
      btn('clear_path','Clear all','small',rows?'':'disabled'));
  }
  if (p.kind==='plane') {
    const a=p.plane;
    html+=block('Plane in reciprocal space','<p class="hint">Origin and directions in the primitive reciprocal basis</p>'+
      axisLabels('hkl')+['origin','u','v'].map((k,i)=>vector('plane.'+k,a[k],['O','u','v'][i])).join('')+
      rangeFields('Both axes','plane.min','plane.max',a.min,a.max)+
      field('Points per axis',num('plane.n',a.n,'Points per axis')));
  }
  if (p.kind==='powder') {
    const a=p.powder;
    html+=block('Radial sampling',rangeFields('|Q| (Å⁻¹)','powder.min','powder.max',a.min,a.max)+
      field('Radial points',num('powder.n',a.n,'Radial points'))+
      field('Directions per point',num('powder.angles',a.angles,'Directions per point'))+
      '<p class="hint">Equal weights over a Fibonacci sphere. Increase the direction count to check convergence.</p>');
  }
  if (p.kind!=='path') html+=field('Grid length <i>L</i>',num('L',p.L,'Grid length'))+grid_note(model,p);
  html+=block(p.kind==='path'?'Energy':'Energy window',rangeFields('Range (meV)','lo','hi',p.lo,p.hi)+
    (p.kind==='plane'?'<p class="hint">Integrate the inelastic intensity over this window at each Q.</p>':
     p.kind==='powder'?'<p class="hint">Average the inelastic spectrum over directions at each |Q|.</p>':'')+
    field('Energy points',num('nw',p.nw,'Energy points'))+field('Broadening δ (meV)',num('delta',p.delta,'Broadening'))+
    field('Order pinning (meV)',num('pinning',p.pinning??0,'Order pinning'))+
    (p.pinning?'<p class="hint">A shift along each ordered spin regularizes zero modes for this run. It can move or add low-energy features. Vary pinning and L to check them.</p>':
    '<p class="hint">Small positive pinning can regularize gapless modes. The upper energy limit is excluded.</p>'));
  return html+sampling_note(p)+precisionNote(model,p);
}

function current_limits() {
  const custom=limits[scale_key()];
  if (custom) return custom;
  const {plan:p,x,channels}=result;
  const bin=v=>(v-p.lo)*p.nw/(p.hi-p.lo);
  const first=p.kind==='plane'?0:Math.max(0,Math.floor(bin(energy_limits[0])));
  const end=p.kind==='plane'?x.length:Math.min(p.nw,Math.ceil(bin(energy_limits[1])));
  const [lo,hi]=colour_limits(channels[contribution],x.length,contribution===3,first,end);
  return [logarithmic&&contribution!==3?Number((hi*1e-4).toPrecision(3)):lo,hi];
}
function intensity_controls() {
  const signed=contribution===3;
  const hint='Rescale from the 60th percentile of column peaks';
  return '<div class="inline colour-tools">'+choose('palette',palette_options,signed?signed_palette:palette,'Colour scale')+
    '<div title="'+(signed?'Symmetric logarithmic scale for signed intensity':'Intensity scale')+'">'+
    switches('colour_scale',[['linear','Lin'],['log','Log']],logarithmic?'log':'linear')+'</div>'+
    btn('auto_colour','Auto','small','title="'+hint+'" aria-pressed="'+!limits[scale_key()]+'"')+'</div>';
}
function selected_modes() {
  return block('Selected momentum',
    '<div class="mode-row"><small>Linear modes · meV</small><span id="mode-energies"></span></div>'+
    '<div class="mode-row"><small>Two-magnon range · meV</small><span id="pair-edges"></span></div>');
}
function axis_text(v) {
  if (v && Math.abs(v)<.001) return v.toExponential();
  return String(v);
}
function axis_controls() {
  const axis=$('axis-window'),colour=$('colour-window');
  axis.hidden=workspace!=='results'||!result||result.plan.kind==='plane';
  colour.hidden=workspace!=='results'||!result?.y;
  if (axis.hidden) axis.replaceChildren();
  else patch(axis,num('y_max',energy_limits[1],'Y max',false,String)+
    num('y_min',energy_limits[0],'Y min',false,String)+
    (energy_limits[0]!==result.plan.lo||energy_limits[1]!==result.plan.hi?tool('reset_energy','undo','Reset energy range'):''));
  if (colour.hidden) colour.replaceChildren();
  else {
    const [lo,hi]=current_limits();
    patch(colour,num('c_max',hi,'Colour maximum',false,axis_text)+num('c_min',lo,'Colour minimum',false,axis_text));
  }
}
for (const axis of document.querySelectorAll('.axis-window')) {
  axis.onchange=e=>$('panel').onchange(e);
  axis.onkeydown=e=>$('panel').onkeydown(e);
  axis.onfocusin=e=>{if (e.target.tagName==='INPUT') e.target.select();};
}
$('plot-tools').onchange=e=>{
  if (e.target.id==='show-modes') Cut.overlay=e.target.checked;
  else $('panel').onchange(e);
};

function calculationInput(path,value) {
  if (workspace==='results') {
    if (path==='palette') {
      if (contribution===3) signed_palette=value;
      else palette=value;
    }
    if (path==='y_min'||path==='y_max') {
      const [a,b]=energy_limits;
      const lo=path==='y_min'?value:a,hi=path==='y_max'?value:b;
      const p=result.plan;
      ensure(lo>=p.lo && hi<=p.hi && hi>lo,
        'Choose increasing limits within '+p.lo+' to '+p.hi+' meV. Change the calculation range to go further.');
      energy_limits=[lo,hi];
    }
    if (path==='c_min'||path==='c_max') {
      const [lo,hi]=current_limits(),a=path==='c_min'?value:lo,b=path==='c_max'?value:hi;
      ensure(b>a && Number.isFinite(b-a),'Choose increasing colour limits.');
      ensure(!logarithmic||contribution===3||a>0,'The logarithmic scale needs a positive minimum.');
      limits[scale_key()]=[a,b];
    }
    if (path==='cut_min'||path==='cut_max') {
      Cut.set_limit(path,value);
    }
    render();return;
  }
  const next=clone(plan);
  setValue(next,path,value);
  plan=validatePlan(next);persist();render();
}

function calculationAction(act,key) {
  switch (act) {
    case 'geometry':
      plan=change_geometry(plan,key);persist();return render();
    case 'colour_scale':logarithmic=key==='log';return render();
    case 'auto_colour':delete limits[scale_key()];return render();
    case 'fit_cut':return Cut.fit();
    case 'reset_cut':return Cut.auto();
    case 'clear_path':plan={...plan,path:[]};persist();return render();
    case 'zone_reset':ZoneView.reset();return drawPlot();
    case 'zone_point':return append_waypoint(zone_geometry.points[+key].row);
    case 'fit_grid':return calculationInput('L',suggested_grid(plan));
    case 'reset_energy':energy_limits=[result.plan.lo,result.plan.hi];return render();
    case 'waypoint': {
      if (!plan.path.length) return append_waypoint(['Γ',0,0,0]);
      const [,h,k,l]=plan.path.at(-1);
      return append_waypoint(['Q'+plan.path.length,h+.5,k,l]);
    }
    case 'remove':plan=clone(plan);plan.path.splice(Number(key),1);persist();return render();
    case 'run':return run();
    case 'stop':running.cancelled=true;running.worker?.close();return;
    case 'back':location.hash='model';return;
    case 'plan':location.hash='calculation';return;
    case 'channel':contribution=Number(key);return render();
    case 'csv':return saveCSV();
    case 'site_csv':return save_sites();
    case 'image':$('chart').toBlob(blob=>download(slug(result.model.name)+'-'+result.plan.kind+'.png',blob));return;
  }
}
function progress_bar() {
  return '<div class="run-progress"><div class="row"><span id="progress-label"></span><span class="progress-time"><b id="percent"></b><span id="eta" title="Estimated time remaining based on this run"></span></span></div>'+
    '<progress id="progress" aria-label="Calculation progress"></progress></div>'+btn('stop','Stop','primary');
}
function remaining_time(ms) {
  if (ms<1000) return '<1 s';
  const seconds=Math.ceil(ms/1000);
  if (seconds<60) return seconds+' s';
  const minutes=Math.floor(seconds/60);
  if (minutes<60) return minutes+'m '+seconds%60+'s';
  return Math.floor(minutes/60)+'h '+minutes%60+'m';
}
function show_progress(job) {
  const bar=$('progress');
  if (!bar) return;
  if (!job.total) {
    $('progress-label').textContent='Preparing calculation…';
    return;
  }
  bar.max=job.total;bar.value=job.done;
  $('percent').textContent=Math.floor(100*job.done/job.total)+'%';
  $('eta').textContent=job.remaining>0?' · '+remaining_time(job.remaining)+' left':'';
  const unit=job.plan.kind==='path'?'points':'grid points';
  $('progress-label').textContent=job.done.toLocaleString()+' / '+job.total.toLocaleString()+' '+unit;
}
async function run() {
  if (running) return;
  ensure(model.sites.length,'Add a basis site before running.');
  const job={model:clone(model),plan:clone(plan),cancelled:false};
  running=job;render();
  let last=performance.now();
  async function progress(n,total) {
    // The first point includes model preparation. Time only subsequent
    // completed points, ignoring setup and repeated interpolation updates.
    const now=performance.now();
    if (n>0 && n!==job.timed) {
      job.timed=n;
      if (n===1) job.first_at=now;
      else job.remaining=(now-job.first_at)*(total-n)/(n-1);
    }
    if ((total && (!job.total || n===total)) || now-last>32) {
      job.done=n;job.total=total;show_progress(job);
      await new Promise(resolve=>setTimeout(resolve,0));
      last=performance.now();
    }
    if (job.cancelled) throw Error('Calculation stopped.');
  }
  try {
    await new Promise(resolve=>requestAnimationFrame(()=>setTimeout(resolve,0)));
    if (job.cancelled) throw Error('Calculation stopped.');
    const data=await spectrumRun(job.model,job.plan,job,progress);
    if (job.cancelled) throw Error('Calculation stopped.');
    result={model:job.model,plan:job.plan,...data};contribution=0;limits={};logarithmic=false;
    const total=data.channels[0];
    const peak=total.reduce((a,b)=>Math.max(a,Math.abs(b)),0);
    const lowest=total.reduce((a,b)=>Math.min(a,b),0);
    if (lowest < -1e-8*peak) result.negative=lowest;
    Cut.reset(data);
    energy_limits=[job.plan.lo,job.plan.hi];
    running=null;
    if (workspace==='calculation') location.hash='results';
    else {render();toast('Calculation complete. Open Results to inspect it.');}
  } catch(e) {
    running=null;render();
    if (!job.cancelled) message(e);else toast('Calculation stopped.');
  }
}
function showCalculation() {
  const planning=workspace==='calculation';
  const tabs=$('tabs'),panel=$('panel'),foot=$('foot');
  $('readout').textContent='';
  $('readout').classList.toggle('floating',!planning && !!result);
  $('readout').removeAttribute('style');
  if (!planning) tabs.replaceChildren();
  panel.inert=!!running && planning;
  chart.classList.toggle('zone',planning && plan.kind==='path');
  chart.style.cursor='';
  chart.setAttribute('aria-label',planning && plan.kind==='path'?
    'Brillouin zone. Click a marker to append it or use the waypoint buttons.':'Scattering plot');
  if (planning) {
    patch(tabs,Object.entries(labels).map(([k,label])=>btn('geometry:'+k,label,'',
      'aria-pressed="'+(plan.kind===k)+'" '+(running?'disabled':''))).join(''));
    $('title').textContent=geometries[plan.kind];
    $('formula').textContent=model.name;
    let problem;
    patch($('plot-tools'),plan.kind==='path'?btn('zone_reset',icon('fit')+' Reset view'):'');
    if (plan.kind==='path') {
      $('title').textContent='Brillouin zone';
      try {
        const next=Zone.geometry(model);
        if (zone_geometry!==next) ZoneView.reset();
        zone_geometry=next;
      } catch (e) {zone_geometry=null;message(e);}
    }
    if (plan.kind==='path' && plan.path.length<2) {
      problem=true;$('counts').textContent=plural(plan.path.length,'waypoint')+' · Select at least two';
    } else try {
      $('counts').textContent=samples(model,plan);
      ensure(model.sites.length,'Add a site to the model first.');
    } catch (e) {problem=e;$('counts').textContent='Check inputs';message(e);}
    patch(panel,measurePanel());
    // Blurring an input commits it between mousedown and click. Keep the
    // original button alive until the browser delivers that click.
    patch(foot,running?progress_bar():
      btn('back','Back to model')+btn('run',icon('play')+' Run','primary',problem?'disabled':''));
    if (running) show_progress(running);
  } else if (!result) {
    $('plot-tools').replaceChildren();
    $('title').textContent='Results';
    $('formula').textContent=model.name;
    $('counts').textContent='';
    panel.innerHTML=block('No results yet','<p>Choose a momentum path, plane or powder average in Calculation and run the model.</p>');
    foot.innerHTML=btn('plan','Plan calculation '+icon('arrow'),'primary');
  } else {
    const p=result.plan,path=p.kind==='path';
    const stale=JSON.stringify([model,plan])!==JSON.stringify([result.model,p]);
    $('title').textContent=path?'Inelastic spectrum':p.kind==='plane'?'Inelastic plane · '+p.lo+' – '+p.hi+' meV':'Powder spectrum';

    patch($('plot-tools'),(path?'<label class="inline overlay-choice" title="Show all linear spin-wave energies on the spectrum and cut">'+
      '<input type="checkbox" id="show-modes" '+(Cut.overlay?'checked':'')+'> Linear spin waves</label>':'')+btn('csv',icon('save')+' CSV')+btn('image',icon('save')+' PNG')+intensity_controls());
    patch(panel,block('Calculation',
      (stale?'<p class="error">The model or plan has changed since this run.</p>':'')+precisionNote(result.model,p)+
      '<h3>'+esc(result.model.name)+'</h3><p>'+geometries[p.kind]+' · '+projections[p.channel]+'</p>'+
      '<p class="hint"><i>S</i> = '+fmt(result.model.spin)+' · '+samples(result.model,p)+'</p>'+
      '<p class="hint">L = '+p.L+' · '+p.nw+' energies · δ = '+p.delta+' meV</p>'+
      (path?'':'<p class="hint">'+(p.kind==='plane'?'Integrated over ':'Energy window ')+p.lo+' – '+p.hi+' meV · '+result.solves.toLocaleString()+' grid points</p>')+
      (p.pinning?'<p class="hint">Pinning '+p.pinning+' meV · Check low-energy features against smaller pinning.</p>':''))+
      block('Contribution',switches('channel',channels.map((s,i)=>[i,s]),contribution)+
        (result.negative && !contribution?'<p class="hint">The nonlinear total reaches '+decimal(result.negative)+
        '. Negative intensities are unphysical. The cut and CSV retain their signs.</p>':'')+
        '<p class="hint">Total = TT + LL + TL. The mixed term can be negative.</p>')+
      (path?selected_modes():'')+site_results(result)+
      block('Coordinates',p.kind==='path'?p.path.map(([label,...v])=>'<p class="row"><b>'+esc(label)+'</b><span>'+coord(v)+'</span></p>').join(''):
        p.kind==='plane'?'<p>O = '+coord(p.plane.origin)+'</p><p>u = '+coord(p.plane.u)+'</p><p>v = '+coord(p.plane.v)+'</p>':
        '<p>|Q| = '+p.powder.min+' to '+p.powder.max+' Å⁻¹</p>'));
    patch(foot,btn('plan','Edit calculation')+btn('back','Model'));
  }
  axis_controls();Cut.setup();
  requestAnimationFrame(drawPlot);
}
function site_results({model,expectations}) {
  if (!expectations) return '<p class="hint">Reload with the current worker to see site averages.</p>';
  const number=v=>Math.abs(v)<1e-12?'0':String(Number(v.toPrecision(6)));
  const complex=([r,i])=>number(i)==='0'?number(r):number(r)+(i<0?' − ':' + ')+number(Math.abs(i))+'i';
  const rows=expectations.map(({density,one,pair},i)=>{
    const name=esc(model.sites[i].name),spin=model.spin-density;
    return '<details class="site-result"><summary><b>'+name+'</b><span>'+number(density)+'</span><span>'+number(spin)+'</span></summary>'+
      '<div class="mode-row"><span>⟨a⟩</span><span>'+complex(one)+'</span></div>'+
      '<div class="mode-row"><span>⟨aa⟩</span><span>'+complex(pair)+'</span></div>'+
      '<div class="mode-row"><span>⟨S∥⟩ / S</span><span>'+number(spin/model.spin)+'</span></div></details>';
  }).join('');
  return block('Ordered spin','<div class="site-head"><span>Site</span><span>ΔS = ⟨a†a⟩</span><span>S − ΔS</span></div>'+rows+
    '<p class="hint">Zero-point reduction along each local order direction, in spin units. Expand a site for its boson averages.</p>'+
    (expectations.some(e=>e.density>=model.spin)?'<p class="error">The reduction reaches or exceeds S. Check the assumed order and spin-wave approximation.</p>':''),
    btn('site_csv','CSV','small','title="Export per-site spin and boson averages"'));
}
function save_sites() {
  const {model,expectations}=result;
  const rows=['site,S,delta_S,ordered_spin,ordered_fraction,one_real,one_imag,pair_real,pair_imag'];
  for (const [i,{density,one,pair}] of expectations.entries()) {
    const spin=model.spin-density;
    rows.push(['"'+model.sites[i].name.replaceAll('"','""')+'"',model.spin,density,spin,spin/model.spin,...one,...pair].join(','));
  }
  download(slug(model.name)+'-sites.csv',new Blob([rows.join('\n')+'\n'],{type:'text/csv'}));
}
function saveCSV() {
  const {x,y,channels,plan:p,points}=result;
  const chunks=[];
  const rows=[(p.kind==='path'?'h,k,l,distance_A^-1':p.kind==='plane'?'u,v':'Q_A^-1')+
    (p.kind==='plane'?',lo_meV,hi_meV':',energy_meV')+',total,TT,LL,TL'];
  function flush() {
    if (rows.length) chunks.push(new Blob([rows.join('\n')+'\n']));
    rows.length=0;
  }
  for (let j=0;j<y.length;j++) for(let i=0;i<x.length;i++) {
    const index=j*x.length+i;
    const axis=p.kind==='path'?[...mul(points[i],1/p.L),x[i]]:p.kind==='plane'?[x[i],y[j]]:[x[i]];
    rows.push([...axis,...(p.kind==='plane'?[p.lo,p.hi]:[y[j]]),...channels.map(c=>c[index])].join(','));
    if (rows.length>=4096) flush();
  }
  flush();
  download(slug(result.model.name)+'-'+p.kind+'.csv',new Blob(chunks,{type:'text/csv'}));
}


const chart=$('chart');
new ResizeObserver(drawPlot).observe(chart);
document.fonts.ready.then(drawPlot);
function drawPlot() {
  if (workspace==='model') return;
  const w=chart.clientWidth,h=chart.clientHeight;
  if (!w||!h) return;
  const ratio=Math.max(1,window.devicePixelRatio);
  chart.width=w*ratio;chart.height=h*ratio;
  const ctx=chart.getContext('2d');
  ctx.scale(ratio,ratio);
  ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h);
  function line(a,b,color='#d7d7d7',width=1) {
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();
  }
  function label(text,x,y,size=15,c='#292929',align='center') {
    ctx.font=size+'px STIX, serif';ctx.textBaseline='middle';ctx.textAlign=align;ctx.fillStyle=c;ctx.fillText(text,x,y);
  }
  function marker([x,y],r,color) {
    ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fillStyle=color;ctx.fill();
  }
  probe=null;
  if (workspace==='calculation') {
    if (plan.kind==='path') {
      if (zone_geometry) ZoneView.draw({ctx,w,h,label,marker,line},zone_geometry);
      return;
    }
    return preview({ctx,w,h,label,marker,line});
  }
  if (!result) {label('Run a calculation to see its result here.',w/2,h/2,18,'#6d6d6d');return;}
  drawData({ctx,w,h,label,line});
  Cut.draw();
}

// Plane and powder previews.
function preview({ctx,w,h,label,marker,line}) {
  const {kind}=plan;
  const ink='#292929';
  if (kind==='powder') {
    const radius=Math.min(w,h)*.36,center=[w/2,h/2];
    const frac=plan.powder.min/plan.powder.max;
    for (const t of spaced(frac,1,8)) {
      ctx.beginPath();ctx.arc(...center,radius*t,0,Math.PI*2);ctx.strokeStyle='#bbbbbb';ctx.lineWidth=1.3;ctx.stroke();
    }
    const preview_count=Math.min(1500,plan.powder.angles);
    for (let i=0;i<preview_count;i++) {
      const z=1-2*(i+.5)/preview_count,phi=i*Math.PI*(3-Math.sqrt(5));
      const r=radius*Math.sqrt(1-z*z);
      marker([w/2+r*Math.cos(phi),h/2+r*Math.sin(phi)],2,z>0?ink:'#aaaaaa');
    }
    label('|Q| = '+plan.powder.min+' – '+plan.powder.max+' Å⁻¹',w/2,h/2+radius+25);
    return;
  }

  const project=hkl=>{
    const [a,b,c]=reciprocalPoint(model,hkl);
    return [a-.38*c,b+.62*c];
  };
  const a=project([1,0,0]),b=project([0,1,0]);
  const p=plan.plane;
  const corners=[[p.min,p.min],[p.max,p.min],[p.max,p.max],[p.min,p.max]].map(([x,y])=>project(planePoint(p,x,y)));
  const polygon=model.cell.dimension===2?Zone.geometry(model).vertices.map(v=>v.slice(0,2)):[];
  const bounds=[...corners,a,b,[0,0],...polygon];
  const low=[0,1].map(k=>Math.min(...bounds.map(q=>q[k]))),high=[0,1].map(k=>Math.max(...bounds.map(q=>q[k])));
  const scale=Math.min((w-100)/(high[0]-low[0]),(h-108)/(high[1]-low[1]));
  if (!Number.isFinite(scale) || scale<=0) return;
  const point=([x,y])=>[w/2+(x-(low[0]+high[0])/2)*scale,h/2-(y-(low[1]+high[1])/2)*scale];
  function outline(poly,fill,color) {
    ctx.beginPath();poly.forEach(v=>ctx.lineTo(...point(v)));ctx.closePath();ctx.fillStyle=fill;ctx.fill();
    ctx.strokeStyle=color;ctx.lineWidth=1.5;ctx.stroke();
  }
  if (polygon.length) outline(polygon,'#f6f6f6','#aaaaaa');
  for (const [i,v] of [a,b].entries()) {
    const end=point(v);line(point([0,0]),end,'#666666',1.4);
    marker(end,3,'#666666');label(['b₁','b₂'][i],end[0],end[1]-16,17);
  }
  outline(corners,'#33333310',ink);
  for (let i=0;i<4;i++) marker(point(corners[i]),4,ink);
  const n=Math.min(25,p.n);
  for (const x of spaced(p.min,p.max,n)) for (const y of spaced(p.min,p.max,n))
    marker(point(project(planePoint(p,x,y))),1.5,ink);
  for (const [k,t] of [[1,'u'],[3,'v']]) {
    const mid=point(mul(add(corners[0],corners[k]),.5));
    label(t,mid[0]+10,mid[1]-10,18);
  }
  label('Reciprocal plane · grid preview',w/2,h-19,17);
}

const color_stops={
  ...palettes,
  diverging:[[47,86,167],[249,249,249],[175,39,34]],
  sea:[[246,251,255],[159,212,220],[47,151,176],[25,70,143],[11,24,64]],
  gray:[[255,255,255],[0,0,0]],
  ember:[[13,12,34],[54,24,87],[121,36,108],[199,55,72],[242,124,52],[251,202,85],[255,252,208]]
};
function colorAt(t,signed) {
  const stops=color_stops[signed?signed_palette:palette];
  const v=Math.max(0,Math.min(1,t))*(stops.length-1),i=Math.min(stops.length-2,Math.floor(v));
  return stops[i].map((c,k)=>Math.round(c+(v-i)*(stops[i+1][k]-c)));
}
function nearest(axis,value) {
  let i=0,j=axis.length-1;
  while (j-i>1) {const mid=(i+j)>>1;if (axis[mid]<value) i=mid;else j=mid;}
  return value-axis[i]<axis[j]-value?i:j;
}
function drawData({ctx,w,h,label,line}) {
  const {x,y,ticks,plan:p}=result;
  const energy=p.kind!=='plane',data=result.channels[contribution];
  const signed=contribution===3;
  const [low,high]=current_limits();
  const scale=intensity_scale(low,high,logarithmic,signed);
  const {position}=scale;
  const tick=v=>v!==0&&(Math.abs(v)<.01||Math.abs(v)>=1e4)?v.toExponential(1).replace('e+','e'):String(Number(v.toPrecision(3)));
  const left=w<460?57:78,right=w-(w<460?79:103);
  const top=27,bottom=h-(ticks?35:61);
  const width=right-left,height=bottom-top;
  if (width<5 || height<5) return;
  const [lo,hi]=energy?energy_limits:[y[0],y.at(-1)];
  const edges=distance_edges(x);
  const energy_bin=v=>Math.max(0,Math.min(y.length-1,Math.floor((v-p.lo)*p.nw/(p.hi-p.lo))));
  const X=v=>left+width*(v-x[0])/(x.at(-1)-x[0]);
  const Y=v=>bottom-height*(v-lo)/(hi-lo);
  const xAt=f=>x[0]+f*(x.at(-1)-x[0]);
  const small=w<450?12:14;
  {
    Cut.set_geometry({X,left,top,width,height});
    const bar=right+(w<460?7:15);
    const plot=$('plot').style;
    plot.setProperty('--left',left+'px');
    plot.setProperty('--bar',bar+'px');
    plot.setProperty('--top',top+'px');
    plot.setProperty('--bottom',bottom+'px');
    // Match logistics/plot.py. Column boundaries are the midpoints
    // of adjacent Q distances, including unequal steps on either side of a corner.
    const img=document.createElement('canvas');
    img.width=Math.ceil(width*window.devicePixelRatio);img.height=y.length;
    const c=img.getContext('2d'), pixels=c.createImageData(img.width,img.height);
    const bins=Array.from({length:1025},(_,i)=>[...colorAt(i/1024,signed),255]);
    let j=0;
    for (let i=0;i<img.width;i++) {
      const distance=xAt((i+.5)/img.width);
      while (j+1<x.length && distance>=edges[j+1]) j++;
      for (let k=0;k<y.length;k++) {
        const v=position(data[(y.length-1-k)*x.length+j]);
        const color=bins[Math.round(1024*v)];
        pixels.data.set(color||bins[0],(k*img.width+i)*4);
      }
    }
    c.putImageData(pixels,0,0);
    // Energy samples are lower edges. Plane rows are centred at v,
    // so clip half a pixel on each end to match the probe and the cut.
    const from=energy?y.length*(p.hi-hi)/(p.hi-p.lo):.5;
    const rows=energy?y.length*(hi-lo)/(p.hi-p.lo):y.length-1;
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(img,0,from,img.width,rows,left,top,width,height);
    if (result.modes) Cut.draw_modes(ctx,X,Y,left,top,width,height);
    for (let k=0;k<height;k++) {
      ctx.fillStyle='rgb('+colorAt(1-k/height,signed).join(',')+')';
      ctx.fillRect(bar,top+k,11,1);
    }
    label('I',bar+6,top-14,13);
    const steps=height<120?2:4;
    for (let n=0;n<=steps;n++) label(tick(scale.tick(1-n/steps)),bar+17,top+height*n/steps,13,'#4b4b4b','left');
  }
  for (const [name,v] of ticks||spaced(x[0],x.at(-1),5).map(v=>[decimal(v),v])) {
    if (v>x[0]&&v<x.at(-1)) line([X(v),top],[X(v),bottom],'#8888');
    label(name,X(v),bottom+16,ticks&&w>500?16:small);
  }
  const values=axis_ticks(lo,hi,Math.min(7,Math.max(2,Math.floor(height/44))));
  if (energy) {
    values.splice(0,values.length,lo,...values.filter(v=>Y(v)-top>23&&bottom-Y(v)>23),hi);
  }
  for (const v of values) {
    line([left-4,Y(v)],[left,Y(v)],'#282828');label(String(v),left-8,Y(v),small,'#333','right');
  }
  ctx.strokeStyle='#303030';ctx.lineWidth=1;ctx.strokeRect(left,top,width,height);
  if (!ticks) label(p.kind==='plane'?'u (r.l.u.)':'|Q| (Å⁻¹)',(left+right)/2,bottom+42,16);
  ctx.save();ctx.translate(13,(top+bottom)/2);ctx.rotate(-Math.PI/2);
  label(p.kind==='plane'?'v (r.l.u.)':'Energy (meV)',0,0,16);ctx.restore();
  probe=(px,py)=>{
    if (px<left||px>right||py<top||py>bottom) return '';
    const vy=lo+(bottom-py)/height*(hi-lo);
    const i=nearest(x,xAt((px-left)/width)),j=energy?energy_bin(vy):nearest(y,vy);
    const coords=p.kind==='path'?coord(mul(result.points[i],1/p.L))+' · '+decimal(x[i])+' Å⁻¹':
      p.kind==='plane'?coord(planePoint(p.plane,x[i],y[j])):decimal(x[i])+' Å⁻¹';
    let peak='';
    if (energy && !signed && w>525) {
      let best=-1;
      for (let k=0;k<y.length;k++) {
        if (y[k]<lo || y[k]>=hi) continue;
        if (data[k*x.length+i]>(best<0?0:data[best*x.length+i])) best=k;
      }
      if (best>=0) peak='\nColumn max at '+decimal(y[best])+' meV';
    }
    return (p.kind==='powder'?'|Q| = ':'Q = ')+coords+'\n'+(energy?decimal(y[j])+' meV · ':'')+
      'I = '+decimal(data[j*x.length+i])+peak;
  };
}
// Only show the raw value when the pointer rests on the map. Leave the
// full height of the panel to the axes and never cover a drag operation.
let probe_timer;
function clear_probe() {
  clearTimeout(probe_timer);
  $('readout').textContent='';
}
chart.onpointermove=e=>{
  clear_probe();
  if (!probe || e.buttons || e.pointerType==='touch') return;
  const {offsetX:x,offsetY:y}=e;
  const at=probe;
  probe_timer=setTimeout(()=>{
    if (at!==probe || workspace!=='results') return;
    const el=$('readout');
    el.textContent=at(x,y);
    el.style.left=Math.max(1,Math.min(x+13,chart.clientWidth-el.offsetWidth-2))+'px';
    el.style.top=Math.max(1,Math.min(y>el.offsetHeight+14?y-el.offsetHeight-10:y+12,
      chart.clientHeight-el.offsetHeight-2))+'px';
  },280);
};
chart.addEventListener('pointerdown',clear_probe);
chart.onpointerleave=clear_probe;

ZoneView.bind(chart,drawPlot,append_waypoint);
