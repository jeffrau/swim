"use strict";
let running=null, contribution=0, palette='turbo', probe;
let energy_limits=null,signed_palette='turbo',zone_geometry=null;
const palette_options=[...Object.keys(palettes).map(k=>[k,titleCase(k)]),['ember','Ember'],
  ['sea','Ocean'],['gray','Greyscale'],['diverging','Blue–red']];
let limits=[];
const geometries={path:'Momentum path',plane:'Momentum plane',powder:'Powder average'};
const channels=['Total','TT','LL','TL'];
const projections={neutron:'Unpolarized neutrons',trace:'Spin trace'};
const labels={path:'Path',plane:'Plane',powder:'Powder'};
const rangeFields=(label,low,high,a,b)=>field(label,'<span class="inline">'+num(low,a,label+' minimum',false,String)+' to '+num(high,b,label+' maximum',false,String)+'</span>');
function precisionNote(m,p) {
  if (p.mode!=='inelastic' || p.L>4 || m.cell.dimension!==3 || m.sites.length!==4 ||
      p.lo>.01 || p.hi<=0) return '';
  // Custom models have no material identifier. Warn for the matching grid and
  // geometry without assuming that the current couplings are Thompson's.
  try {
    if (!pathSamples(m,p).points.some(q=>q.every(i=>i%p.L===0))) return '';
  } catch {return '';}
  return '<p class="error">On small grids, Thompson tests found TT precision differences near Γ below 0.01 meV. Check this region against a reference before interpreting it.</p>';
}
function samples(m,p) {
  if (p.mode==='inelastic') check_grid(m,p);
  else check_elastic(p);
  if (p.kind==='path') return plural(path_layout(m,p).count,'momentum point');
  if (p.kind==='plane') return p.plane.n+' × '+p.plane.n+' points';
  return p.powder.n+' radii · '+p.powder.angles+' directions';
}
function append_waypoint(row) {
  if (plan.path.length && norm(sub(plan.path.at(-1).slice(1),row.slice(1)))<1e-10) return;
  plan=clone(plan);plan.path.push([...row]);persist();render();
}
function suggested_grid(p) {
  const max=max_grid(model);
  const fits=L=>p.path.every(row=>row.slice(1).every(x=>Math.abs(L*x-Math.round(L*x))<1e-8));
  for (let L=p.L;L<=max;L++) if (fits(L)) return L;
  for (let L=Math.min(p.L-1,max);L>=1;L--) if (fits(L)) return L;
}
function sampling_note(m,p) {
  const dynamic=p.mode==='inelastic',n=m.sites.length;
  const explanation=dynamic?
    '<p>The solver uses every integer grid point on each segment. Increasing L refines the entire '+m.cell.dimension+
    'D grid. Waypoint denominators must divide L.</p>'+
    (max_grid(m)?'<p>With '+plural(n,'site')+', the largest grid length is '+max_grid(m)+'. WebAssembly stores tables proportional to L<sup>'+
    m.cell.dimension+'</sup> × '+n+'² and residues proportional to L<sup>'+m.cell.dimension+'</sup> × '+n+'⁴. The worker also caps L at 256.</p>':
    '<p>The WebAssembly solver accepts cells with one to eight sites and up to 2,048 bond pairs.</p>')+
    '<p>The worker builds the full response tensor at each momentum and accepts 2–2,048 energies. Studio retains four 64-bit intensities per momentum and energy.</p>':
    '<p>Sampling a plane uses one intensity per pixel. Powder averaging stores the radii, intensities and a set of directions. A path stores coordinates, distances and intensities.</p>';
  return '<details class="sampling-note"><summary>Sampling limits</summary>'+explanation+
    '<p>Studio limits the numeric sample arrays to 64 MiB per result. Plotting, exports and the solver need additional memory.</p></details>';
}
function measurePanel() {
  const p=plan, dynamic=p.mode==='inelastic';
  const mode=field('Scattering',choose('mode',[['inelastic','Inelastic spectrum'],['elastic','Elastic']],p.mode,'Scattering'));
  let html=block('Measurement',(p.kind==='path'?mode:'<p class="hint">Elastic scattering from the specified spin order.</p>')+
    field('Projection',choose('channel',Object.entries(projections),p.channel,'Projection'))+
    field('Spin length <i>S</i>',num('spin',p.spin,'Spin length')));
  if (p.kind==='path') {
    const rows=p.path.map(([name,...point],i)=>'<div class="path-row">'+textBox('path.'+i+'.0',name,'Label '+(i+1),20)+
      point.map((v,j)=>num('path.'+i+'.'+(j+1),v,'Point '+(i+1)+' '+'hkl'[j])).join('')+
      tool('remove:'+i,'close','Remove point '+(i+1))+'</div>').join('');
    const markers=zone_geometry?.points.map(({row},i)=>btn('zone_point:'+i,esc(row[0]),'',
      'title="'+esc(coord(row.slice(1)))+'" aria-label="Append '+esc(row[0])+'"')).join('');
    const L=dynamic && suggested_grid(p);
    html+=block('Waypoints',
      (markers?'<div class="zone-points">'+markers+'</div>':'')+
      (rows?'<div class="path-row muted"><span>Label</span><i>h</i><i>k</i><i>l</i></div>'+rows:
        '<p class="hint">Click points in the Brillouin zone or enter coordinates below.</p>')+
      '<div class="row">'+plus('waypoint','Add point')+'<span class="muted">Primitive r.l.u.</span></div>'+
      (dynamic?field('Grid length <i>L</i>',num('L',p.L,'Grid length'))+
        (L && L!==p.L?btn('fit_grid','Use compatible grid L = '+L,'small'):
        max_grid(model)?'<p class="hint">Every grid point on the path · L ≤ '+max_grid(model)+' for this cell</p>':''):
        field('Points on longest segment',num('count',p.count,'Points on longest segment'))),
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
  if (dynamic) html+=block('Energy',rangeFields('Range (meV)','lo','hi',p.lo,p.hi)+
    field('Energy points <small>(2–2,048)</small>',num('nw',p.nw,'Energy points'))+field('Broadening δ (meV)',num('delta',p.delta,'Broadening'))+
    field('Order pinning (meV)',num('pinning',p.pinning??0,'Order pinning'))+
    (p.pinning?'<p class="hint">A shift along each ordered spin regularizes zero modes for this run. It can move or add low-energy features. Vary pinning and L to check them.</p>':
    '<p class="hint">Small positive pinning can regularize gapless modes. The upper energy limit is excluded.</p>'));
  else html+=block('Finite crystal',field('Cells per periodic direction',num('cells',p.cells,'Calculation cells'))+
    '<p class="hint">Uses the current spin directions, spin length and site frames. No minimization or ion form factor is applied.</p>');
  return html+sampling_note(model,p)+precisionNote(model,p);
}

function current_limits() {
  if (limits[contribution]) return limits[contribution];
  if (!result.channels) return [0,result.data.reduce((a,v)=>Math.max(a,v),0)||1];
  const {plan:p,x,channels}=result;
  const bin=v=>(v-p.lo)*p.nw/(p.hi-p.lo);
  return colour_limits(channels[contribution],x.length,contribution===3,
    Math.max(0,Math.floor(bin(energy_limits[0]))),Math.min(p.nw,Math.ceil(bin(energy_limits[1]))));
}
function intensity_controls() {
  if (!result.y) return '';
  const [lo,hi]=current_limits();
  return block('Intensity',field('Colour scale',choose('palette',palette_options,
    contribution===3?signed_palette:palette,'Colour scale'))+
    '<div class="colour-range"><label>Minimum'+num('c_min',lo,'Colour minimum',false,String)+'</label>'+
    '<label>Maximum'+num('c_max',hi,'Colour maximum',false,String)+'</label></div>'+
    (result.channels&&!limits[contribution]?'<p class="hint">Auto uses the 60th percentile of column peaks. The cut shows the full intensity.</p>':''),
    btn('auto_colour','Auto','small','aria-pressed="'+!limits[contribution]+'"'));
}
function selected_modes() {
  return block('Selected momentum',
    '<div class="mode-row"><small>Linear modes · meV</small><span id="mode-energies"></span></div>'+
    '<div class="mode-row"><small>Two-magnon range · meV</small><span id="pair-edges"></span></div>');
}
function axis_controls() {
  const axis=$('axis-window');
  axis.hidden=workspace!=='results'||!result?.channels;
  if (axis.hidden) {axis.replaceChildren();return;}
  patch(axis,num('y_max',energy_limits[1],'Y max',false,String)+
    num('y_min',energy_limits[0],'Y min',false,String)+
    (energy_limits[0]!==result.plan.lo||energy_limits[1]!==result.plan.hi?tool('reset_energy','undo','Reset energy range'):''));
}
$('axis-window').onchange=e=>$('panel').onchange(e);
$('axis-window').onkeydown=e=>$('panel').onkeydown(e);
$('axis-window').onfocusin=e=>{if(e.target.tagName==='INPUT') e.target.select();};
$('plot-tools').onchange=e=>{if (e.target.id==='show-modes') Cut.overlay=e.target.checked;};

function calculationInput(path,value) {
  if (workspace==='results') {
    if (path==='palette') {
      if (result.channels && contribution===3) signed_palette=value;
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
      limits[contribution]=[a,b];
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
    case 'auto_colour':limits[contribution]=null;return render();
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
    case 'image':$('chart').toBlob(blob=>download(slug(result.model.name)+'-'+result.plan.kind+'.png',blob));return;
  }
}
function progress_bar() {
  return '<div class="run-progress"><div class="row"><span id="progress-label"></span><b id="percent"></b></div>'+
    '<progress id="progress" aria-label="Calculation progress"></progress></div>'+btn('stop','Stop','primary');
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
  const unit=job.plan.kind==='powder'?'directions':'points';
  $('progress-label').textContent=job.done.toLocaleString()+' / '+job.total.toLocaleString()+' '+unit;
}
async function run() {
  if (running) return;
  ensure(model.sites.length,'Add a basis site before running.');
  const job={model:clone(model),plan:clone(plan),cancelled:false};
  running=job;render();
  let last=performance.now();
  async function progress(n,total) {
    if (!job.total || n===total || performance.now()-last>32) {
      job.done=n;job.total=total;show_progress(job);
      await new Promise(resolve=>setTimeout(resolve,0));
      last=performance.now();
    }
    if (job.cancelled) throw Error('Calculation stopped.');
  }
  try {
    await new Promise(resolve=>requestAnimationFrame(()=>setTimeout(resolve,0)));
    if (job.cancelled) throw Error('Calculation stopped.');
    const data=job.plan.mode==='inelastic' ? await spectrumRun(job.model,job.plan,job,progress) :
      await elasticRun(job.model,job.plan,progress);
    if (job.cancelled) throw Error('Calculation stopped.');
    result={model:job.model,plan:job.plan,...data};contribution=0;limits=[];
    if (data.channels) {
      const total=data.channels[0];
      const peak=total.reduce((a,b)=>Math.max(a,Math.abs(b)),0);
      const lowest=total.reduce((a,b)=>Math.min(a,b),0);
      if (lowest < -1e-8*peak) result.negative=lowest;
    }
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
  $('plot-tools').innerHTML='';
  $('readout').textContent='';
  tabs.innerHTML='';
  panel.inert=!!running && planning;
  chart.classList.toggle('zone',planning && plan.kind==='path');
  chart.style.cursor='';
  chart.setAttribute('aria-label',planning && plan.kind==='path'?
    'Brillouin zone. Click a marker to append it or use the waypoint buttons.':'Scattering plot');
  if (planning) {
    tabs.innerHTML=Object.entries(labels).map(([k,label])=>btn('geometry:'+k,label,'',
      'aria-pressed="'+(plan.kind===k)+'" '+(running?'disabled':''))).join('');
    $('title').textContent=geometries[plan.kind];
    $('formula').textContent=model.name;
    let problem;
    if (plan.kind==='path') {
      $('title').textContent='Brillouin zone';
      $('plot-tools').innerHTML=btn('zone_reset',icon('fit')+' Reset view');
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
    foot.innerHTML=running?progress_bar():
      btn('back','Back to model')+btn('run',icon('play')+' Run','primary',problem?'disabled':'');
    if (running) show_progress(running);
  } else if (!result) {
    $('title').textContent='Results';
    $('formula').textContent=model.name;
    $('counts').textContent='';
    panel.innerHTML=block('No results yet','<p>Choose a momentum path, plane or powder average in Calculation and run the model.</p>');
    foot.innerHTML=btn('plan','Plan calculation '+icon('arrow'),'primary');
  } else {
    const p=result.plan,dynamic=!!result.channels;
    const stale=JSON.stringify([model,plan])!==JSON.stringify([result.model,p]);
    $('title').textContent=dynamic?'Inelastic spectrum':p.kind==='plane'?'Elastic scattering map':'Elastic scattering';

    $('plot-tools').innerHTML=(dynamic?'<label class="inline overlay-choice" title="Show all linear spin-wave energies on the spectrum and cut">'+
      '<input type="checkbox" id="show-modes" '+(Cut.overlay?'checked':'')+'> Linear spin waves</label>':'')+btn('csv',icon('save')+' CSV')+btn('image',icon('save')+' PNG');
    patch(panel,block('Calculation',
      (stale?'<p class="error">The model or plan has changed since this run.</p>':'')+precisionNote(result.model,p)+
      '<h3>'+esc(result.model.name)+'</h3><p>'+geometries[p.kind]+' · '+projections[p.channel]+'</p>'+
      '<p class="hint"><i>S</i> = '+fmt(p.spin)+' · '+samples(result.model,p)+'</p>'+
      (dynamic?'<p class="hint">L = '+p.L+' · '+p.nw+' energies · δ = '+p.delta+' meV</p>'+
        (p.pinning?'<p class="hint">Pinning '+p.pinning+' meV · Check low-energy features against smaller pinning.</p>':''):
       '<p class="hint">'+p.cells+' cells per periodic direction. Intensity is normalized by the square of the cell count.</p>'))+
      (dynamic?block('Contribution',switches('channel',channels.map((s,i)=>[i,s]),contribution)+
        (result.negative && !contribution?'<p class="hint">The nonlinear total reaches '+decimal(result.negative)+
        '. Negative intensities are unphysical. The cut and CSV retain their signs.</p>':'')+
        '<p class="hint">Total = TT + LL + TL. The mixed term can be negative.</p>'):'')+
      intensity_controls()+(dynamic?selected_modes():'')+
      block('Coordinates',p.kind==='path'?p.path.map(([label,...v])=>'<p class="row"><b>'+esc(label)+'</b><span>'+coord(v)+'</span></p>').join(''):
        p.kind==='plane'?'<p>O = '+coord(p.plane.origin)+'</p><p>u = '+coord(p.plane.u)+'</p><p>v = '+coord(p.plane.v)+'</p>':
        '<p>|Q| = '+p.powder.min+' to '+p.powder.max+' Å⁻¹</p>'));
    foot.innerHTML=btn('plan','Edit calculation')+btn('back','Model');
  }
  axis_controls();Cut.setup();
  requestAnimationFrame(drawPlot);
}
function saveCSV() {
  const {x,y,channels,data,plan:p,points}=result;
  const chunks=[];
  const rows=[(p.kind==='path'?'h,k,l,distance_A^-1':p.kind==='plane'?'u,v':'Q_A^-1')+
    (channels?',energy_meV,total,TT,LL,TL':',intensity')];
  function flush() {
    if (rows.length) chunks.push(new Blob([rows.join('\n')+'\n']));
    rows.length=0;
  }
  for (let j=0;j<(y?.length||1);j++) for(let i=0;i<x.length;i++) {
    const index=j*x.length+i;
    const axis=p.kind==='path'?[...mul(points[i],channels?1/p.L:1),x[i]]:p.kind==='plane'?[x[i],y[j]]:[x[i]];
    rows.push([...axis,...(channels?[y[j],...channels.map(c=>c[index])]:[data[index]])].join(','));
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
  const data=result.channels?result.channels[contribution]:result.data;
  const signed=!!result.channels && contribution===3;
  const [low,high]=y?current_limits():[0,(data.reduce((a,v)=>Math.max(a,v),0)||1)*1.05];
  const position=v=>Math.max(0,Math.min(1,(v-low)/(high-low)));
  const tick=v=>v!==0&&(Math.abs(v)<.01||Math.abs(v)>=1e4)?v.toExponential(1).replace('e+','e'):String(Number(v.toPrecision(3)));
  const left=w<460?(y?57:70):78,right=w-(y?(w<460?60:86):25);
  const top=y?27:32,bottom=h-(result.channels?54:72);
  const width=right-left,height=bottom-top;
  if (width<5 || height<5) return;
  const [lo,hi]=result.channels?energy_limits:y?[y[0],y.at(-1)]:[0,1];
  const edges=y?distance_edges(x):null;
  const energy_bin=v=>Math.max(0,Math.min(y.length-1,Math.floor((v-p.lo)*p.nw/(p.hi-p.lo))));
  const X=v=>left+width*(v-x[0])/(x.at(-1)-x[0]);
  const Y=v=>bottom-height*(v-lo)/(hi-lo);
  const xAt=f=>x[0]+f*(x.at(-1)-x[0]);
  const small=w<450?12:14;
  if (y) {
    Cut.set_geometry({X,left,top,width,height});
    if (result.channels) {
      const axis=$('axis-window');
      axis.style.setProperty('--left',left+'px');
      axis.style.setProperty('--top',top+'px');
      axis.style.setProperty('--bottom',bottom+'px');
    }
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
    // The worker reports the lower edge of each uniform energy bin.
    const from=result.channels?y.length*(p.hi-hi)/(p.hi-p.lo):0;
    const rows=result.channels?y.length*(hi-lo)/(p.hi-p.lo):y.length;
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(img,0,from,img.width,rows,left,top,width,height);
    if (result.channels) Cut.draw_modes(ctx,X,Y,left,top,width,height);
    const bar=right+(w<460?7:15);
    for (let k=0;k<height;k++) {
      ctx.fillStyle='rgb('+colorAt(1-k/height,signed).join(',')+')';
      ctx.fillRect(bar,top+k,11,1);
    }
    label('I',bar+6,top-14,13);
    for (let n=0;n<=4;n++) label(tick(high-(high-low)*n/4),bar+15,top+height*n/4,12,'#4b4b4b','left');
  }
  for (const [name,v] of ticks||spaced(x[0],x.at(-1),5).map(v=>[decimal(v),v])) {
    if (v>x[0]&&v<x.at(-1)) line([X(v),top],[X(v),bottom],y?'#8888':'#e6e6e6');
    label(name,X(v),bottom+16,ticks&&w>500?16:small);
  }
  const values=y?axis_ticks(lo,hi,Math.min(7,Math.max(2,Math.floor(height/44)))):spaced(lo,hi,6);
  if (result.channels) {
    values.splice(0,values.length,lo,...values.filter(v=>Y(v)-top>23&&bottom-Y(v)>23),hi);
  }
  for (const v of values) {
    if (!y) line([left,Y(v)],[right,Y(v)],'#e6e6e6');
    line([left-4,Y(v)],[left,Y(v)],'#282828');label(y?String(v):tick(low+v*(high-low)),left-8,Y(v),small,'#333','right');
  }
  if (!y) {
    ctx.beginPath();x.forEach((v,i)=>ctx.lineTo(X(v),Y(position(data[i]))));
    ctx.strokeStyle='#222222';ctx.lineWidth=2;ctx.stroke();
  }
  ctx.strokeStyle='#303030';ctx.lineWidth=1;ctx.strokeRect(left,top,width,height);
  if (!result.channels) label(p.kind==='path'?'Momentum path':p.kind==='plane'?'u (r.l.u.)':'|Q| (Å⁻¹)',(left+right)/2,bottom+42,16);
  ctx.save();ctx.translate(13,(top+bottom)/2);ctx.rotate(-Math.PI/2);
  label(!y?'Intensity':p.kind==='plane'?'v (r.l.u.)':'Energy (meV)',0,0,16);ctx.restore();
  probe=(px,py)=>{
    if (px<left||px>right||py<top||py>bottom) return '';
    const vy=lo+(bottom-py)/height*(hi-lo);
    const i=nearest(x,xAt((px-left)/width)),j=result.channels?energy_bin(vy):y?nearest(y,vy):0;
    const coords=p.kind==='path'?coord(mul(result.points[i],y?1/p.L:1))+' · '+decimal(x[i])+' Å⁻¹'+(y?' · '+decimal(y[j])+' meV':''):
      p.kind==='plane'?coord(planePoint(p.plane,x[i],y[j])):decimal(x[i])+' Å⁻¹';
    let peak='';
    if (result.channels && !signed && w>525) {
      let best=-1;
      for (let k=0;k<y.length;k++) {
        if (y[k]<lo || y[k]>=hi) continue;
        if (data[k*x.length+i]>(best<0?0:data[best*x.length+i])) best=k;
      }
      if (best>=0) peak=' · Column max at '+decimal(y[best])+' meV';
    }
    return 'Q = '+coords+'   ·   I = '+decimal(data[j*x.length+i])+peak;
  };
}
chart.onpointermove=e=>{$('readout').textContent=probe?.(e.offsetX,e.offsetY)||'';};
chart.onpointerleave=()=>$('readout').textContent='';

ZoneView.bind(chart,drawPlot,append_waypoint);
