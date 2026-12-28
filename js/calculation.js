"use strict";
let running=null, contribution=0, palette='cubehelix_r', plane_ready=false;
let energy_limits=null,signed_palette='diverging',zone_geometry=null;
const palette_options=[...Object.keys(palettes).map(k=>[k,titleCase(k).replace(/_r$/, ' (rev.)')]),['ember','Ember'],
  ['sea','Ocean'],['gray','Greyscale'],['diverging','Blue–red']];
let limits={},logarithmic=false,plane_view='primitive',show_zones=true;
const plane_bases=[['primitive',tex('HKL')],['cartesian','Cartesian']];
const contribution_names=['Total','TT','LL','TL'];
const scale_key=()=>contribution+(logarithmic?'_log':'_linear');
const geometries={path:'Momentum path',plane:'Momentum plane',powder:'Powder average'};
const projections={neutron:'Unpolarized neutrons',trace:'Spin trace'};
const labels={path:'Path',plane:'Plane',powder:'Powder'};
let temperature_unit='K',worker_limit=0;
try {
  if (localStorage.getItem(storage+'.temperature_unit')==='meV') temperature_unit='meV';
  const saved_count=Number(localStorage.getItem(storage+'.workers'));
  if (Number.isInteger(saved_count)&&saved_count>0) worker_limit=Math.min(saved_count,navigator.hardwareConcurrency||1);
} catch {} // Local files can be opened with storage disabled.
function domain_choices(m,p,error) {
  const d=p.domains,mode=d?.mode??'single';
  const options=[['single','Single domain']];
  if (m.sites.length) options.push(['symmetry','Domain average']);
  for (const n of [2,3,4,6]) options.push([String(n),n+'-fold rotation']);
  const selector=field('Domains',choose('domain_mode',options,mode,'Domains'));
  if (!d) return selector;
  const {axis,weights}=d,symmetry=mode==='symmetry';
  const scale=Math.max(...weights)||1,total=weights.reduce((a,w)=>a+w/scale,0);
  const axis_row=symmetry?'':'<div class="domain-axis"><span>Cartesian axis</span>'+
    vector('domains.axis',axis,'n')+'</div>';
  const axes=symmetry?Domains.axis_labels(m,d.rotations):[];
  const rows=weights.map((w,i)=>{
    const label=symmetry?(axes[i]?tex(axes[i]):'Domain '+(i+1)):tex((360*i/weights.length)+'^\\circ');
    const percent=total?Number((w/scale/total*100).toPrecision(3))+'%':'—';
    return '<label><span>'+label+'</span>'+num('domains.weights.'+i,w,'Domain '+(i+1)+' weight',false,String)+
      '<output>'+percent+'</output></label>';
  }).join('');
  const title=symmetry?'Order weights':'Rotation weights';
  return selector+'<div class="domain-mix">'+axis_row+
    '<div class="row"><span>'+title+'</span>'+btn('domain_weights:equal',symmetry&&error?'Refresh':'Equal','small')+'</div>'+
    '<div class="domain-weights" style="--columns:'+(weights.length===1?1:weights.length%3===0?3:2)+'">'+rows+'</div>'+
    (error?'<p role="alert" class="error">'+esc(error.message)+'</p>':
      symmetry?(axes.length?'':'<p class="hint">'+(weights.length===1?'One spatial orientation.':'Order numbers follow Model → Domains.')+'</p>'):
      p.kind==='path'?'<p class="hint">Only momenta on every active grid are sampled.</p>':'')+'</div>';
}
function set_domains(mode) {
  for (const k of pending.keys()) if (k.startsWith('domains.')) pending.delete(k);
  const next={...plan};
  if (mode==='single') delete next.domains;
  else next.domains=Domains.settings(model,mode);
  plan=next;persist();render();
}
function measurement_settings(p,domain_error) {
  const {available,auto}=worker_settings(model,p);
  const choices=Array.from({length:available},(_,i)=>[String(i+1),i+1]);
  choices.unshift(['0','Auto · up to '+auto]);
  const kelvin=temperature_unit==='K';
  const displayed=kelvin?Number((p.temperature/kb_mev_per_k).toPrecision(12)):p.temperature;
  return '<div class="field"><span>Spin waves</span>'+switches('theory',[['linear','Linear'],['nonlinear','Nonlinear']],p.linear?'linear':'nonlinear')+'</div>'+
    QuarticUI.choice(p)+
    field('Projection',choose('channel',Object.entries(projections),p.channel,'Projection'))+
    '<div class="field"><span>'+(kelvin?'Temperature':'Temperature '+tex('k_{\\mathrm B}T'))+
    '</span><span class="inline">'+num('temperature',displayed,'Temperature',false,String)+
    choose('temperature_unit',[['K','K'],['meV','meV']],temperature_unit,'Temperature units')+'</span></div>'+
    domain_choices(model,p,domain_error)+
    '<details id="solver-settings" '+($('solver-settings')?.open||pending.get('pinning')?.error?'open':'')+'>'+
    '<summary>Solver settings<span class="muted" id="pin-status">'+pin_status(p.pinning??0)+'</span>'+icon('down')+'</summary>'+
    field('Order pinning '+tex('\\eta')+' (meV)',num('pinning',p.pinning??0,'Order pinning',false,String))+
    field('Workers',choose('workers',choices,String(worker_limit),'Workers'))+QuarticUI.unavailable(p)+
    '<p class="hint">Pinning shifts each local field along the ordered spin for this calculation. It can move low-energy features.</p></details>'+
    (p.temperature>0?'<p class="hint">Fixed order at '+decimal(p.temperature/kb_mev_per_k)+' K · '+tex('k_{\\mathrm B}T = '+quantity(decimal(p.temperature)))+' meV. Use a negative lower energy for neutron energy gain.</p>':'');
}
function pin_status(eta) {
  if (!Number.isFinite(eta)||eta<0) return 'Check pinning';
  if (!eta) return 'Pinning off';
  const value=eta<.001?quantity(decimal(eta).toExponential()).replace(/^1\\times /,''):quantity(decimal(eta));
  return 'Pinning '+tex(value)+' meV';
}
function energy_step({lo,hi,nw}) {
  const step=(hi-lo)/nw;
  return step>0&&Number.isFinite(step)&&Number.isInteger(nw)&&nw>=2?
    'Step '+tex(quantity(decimal(step)))+' meV':'Step —';
}
function energy_panel(p) {
  const input=(path,name,label)=>'<label><span>'+name+'</span>'+
    num(path,p[path],label,false,String)+'</label>';
  const grid='<div class="energy-grid">'+input('lo','From','Lower energy in meV')+
    input('hi','To','Upper energy in meV, excluded')+input('nw','Points','Energy points')+
    input('delta','Broadening '+tex('\\delta'),'Broadening in meV')+'</div>';
  const title=p.kind==='plane'?'Integration window':'Energy';
  return block(title+' <small>(meV)</small>',grid+
    '<p class="hint energy-bound">The upper limit is excluded.</p>',
    '<output class="muted" id="energy-step" aria-live="polite">'+energy_step(p)+'</output>');
}
// A live readout follows incomplete edits without replacing the focused
// field, committing a saved window or triggering a new plot.
function preview_energy() {
  const read=key=>{
    const input=$('panel').querySelector('[data-set="'+key+'"]');
    try {return readNumber(input.value);} catch {return NaN;}
  };
  $('energy-step').innerHTML=energy_step({lo:read('lo'),hi:read('hi'),nw:read('nw')});
  $('pin-status').innerHTML=pin_status(read('pinning'));
}
const rangeFields=(label,low,high,a,b,display=label)=>field(display,'<span class="inline">'+num(low,a,label+' minimum',false,String)+' to '+num(high,b,label+' maximum',false,String)+'</span>');
function precisionNote(m,p) {
  const L=Model.grid_lengths(m,p);
  if (p.linear || m.cell.open || Math.min(...L)>4 || m.cell.dimension!==3 || m.sites.length!==4 ||
      p.lo>.01 || p.hi<=0) return '';
  // Custom models have no material identifier. Warn for the matching grid and
  // geometry without assuming that the current couplings are Thompson's.
  try {
    if (p.kind==='path' && !pathSamples(m,p).points.some(q=>q.every((v,i)=>v%L[i]===0))) return '';
  } catch {return '';}
  return '<p class="error">On small grids, Thompson tests found TT precision differences near '+tex('\\Gamma')+' below 0.01 meV. Check this region against a reference before interpreting it.</p>';
}
function samples(m,p) {
  check_grid(m,p);
  if (p.kind==='path') return plural(path_layout(m,p).count,'momentum point');
  check_map(m,p);
  if (p.kind==='plane') return p.plane.n+' × '+p.plane.n+' pixels';
  return p.powder.n+' radii · '+p.powder.angles+' directions';
}
function append_waypoint(row) {
  if (plan.path.length && norm(sub(plan.path.at(-1).slice(1),row.slice(1)))<1e-10) return;
  plan=clone(plan);plan.path.push([...row]);persist();render();
}
function compatible_length(coords,current,budget) {
  const max=coords.reduce((limit,v)=>v?Math.min(limit,Math.floor((v<0?-0x80000000:0x7fffffff)/v)):limit,budget);
  if (current>max) return;
  const fits=L=>coords.every(x=>Math.abs(L*x-Math.round(L*x))<1e-8);
  for (let L=current;L<=max;L++) if (fits(L)) return L;
  for (let L=current-1;L>=1;L--) if (fits(L)) return L;
}
function suggested_grid(p) {
  const coords=p.path.map(row=>row.slice(1));
  if (p.domains) {
    try {for (const path of domain_waypoints(model,p)) for (const q of path) coords.push(q);}
    catch {return;}
  }
  if (!Array.isArray(p.L)) {
    const L=compatible_length(coords.flat(),p.L,max_grid(model,p));
    if (L!==p.L) return L;
    return;
  }
  const L=p.L.slice();
  for (const i of Model.periodic_axes(model.cell)) {
    const fit=compatible_length(coords.map(q=>q[i]),L[i],max_grid(model,{...p,L},i));
    if (!fit) return;
    L[i]=fit;
  }
  if (L.some((n,i)=>n!==p.L[i])) return L;
}
function grid_label(m,L) {
  if (!m.cell.open) return Array.isArray(L)?tex(L.join('\\times ')):tex('L = '+L);
  const lengths=Model.grid_lengths(m,{L});
  return Model.periodic_axes(m.cell).map(i=>tex('L_'+'abc'[i]+' = '+lengths[i])).join(' · ')||'Finite cluster';
}
function grid_controls(m,p) {
  const indices=Model.periodic_axes(m.cell),axes=Array.isArray(p.L);
  if (!indices.length) return '<p class="hint">Finite cluster · no periodic directions</p>';
  if (m.cell.dimension===1) return field('Grid length '+tex('L'),num('L',p.L,'Grid length',false,String));
  if (indices.length===1) {
    const i=indices[0],name='abc'[i];
    return field('Grid length '+tex('L_'+name),
      num(axes?'L.'+i:'L',axes?p.L[i]:p.L,'Grid length along '+name,false,String));
  }
  const mode=switches('grid_mode',[['uniform','Uniform'],['axes','Per axis']],axes?'axes':'uniform');
  const lengths=axes?indices.map(i=>'<label><span>'+tex('L_'+'abc'[i])+'</span>'+
    num('L.'+i,p.L[i],'Grid length along '+'abc'[i],false,String)+'</label>').join(''):
    '<label>'+tex('L')+num('L',p.L,'Grid length',false,String)+'</label>';
  return '<div class="field grid-controls"><div class="inline">Grid'+mode+'</div><div class="grid-lengths">'+lengths+'</div></div>';
}
function solver_count(n) {
  return n.toLocaleString()+(n===1?' solver point':' solver points');
}
function grid_note(m,p) {
  const {minimum}=grid_bytes(m,p);
  let sampling='';
  try {
    const mib=sampling_bytes(m,p)/2**20;
    sampling='<p>Sampling arrays on the page add about '+decimal(mib)+' MiB per run, shared across workers.</p>';
  } catch {} // The invalid path or raster is already marked in the editor.
  const count=grid_count(m,p);
  return '<details class="grid-note"><summary>'+count.toLocaleString()+
    ' internal '+(count===1?'momentum':'momenta')+' · '+Number((minimum/2**20).toPrecision(3))+' MiB/worker</summary>'+
    '<p>The grid and output require at least '+decimal(minimum/2**20)+' MiB per worker.</p>'+
    '<p>Grid lengths divide the corresponding primitive reciprocal axes into equal steps. Their product is the number of internal momenta.</p>'+
    '<p>Each worker also needs temporary arrays. Their size depends on the bands, broadening and temperature. Check the peak heap size in Results.</p>'+
    '<p>Each worker can grow within the 4 GiB wasm32 address space. Available memory may be lower. Fewer workers reduce total memory use.</p>'+sampling+
    (p.kind==='path'?'<p>Each length must be divisible by the waypoint denominators on its axis.</p>':
      p.kind==='plane'&&p.plane.sampling==='cells'?
      '<p>Each pixel uses the nearest grid point in Cartesian space. Basis phases use the grid point and neutron polarization uses the requested '+tex(bold('Q'))+'.</p>':
      '<p>Off-grid samples use linear interpolation along each periodic axis. Basis phases and neutron projection use the requested '+tex(bold('Q'))+'. Increase '+tex('L')+' to check convergence.</p>')+'</details>';
}
function plane_panel(p,summary) {
  const a=p.plane,cart=a.basis==='cartesian',cells=a.sampling==='cells';
  const slab=model.cell.open&&Model.periodic_axes(model.cell).length===2;
  const axes=cart?['XY','XZ','YZ']:['HK','HL','KL'];
  const unit=cart?'Å⁻¹':'r.l.u.';
  const presets=axes.map((name,i)=>btn('plane_axes:'+i,tex(name),'small','title="Set unit directions along '+name+' and keep the origin"')).join('');
  let counts='';
  if (summary) {
    const {exact,total,solves,match}=summary;
    counts='<div class="plane-stats"><div class="row"><b>'+(solves===undefined?'Count solver points on run':solver_count(solves))+'</b><span>'+total.toLocaleString()+' pixels</span></div>'+
      '<div class="row">'+(exact===undefined?'':'<span>'+exact.toLocaleString()+' on grid · '+(total-exact).toLocaleString()+(cells?' nearest':' interpolated')+'</span>')+
      (match&&match!==a.n?btn('plane_match:'+match,'Match grid · '+match,'small','title="Use the finest uniform spacing with every pixel on the grid"'):'')+'</div></div>';
  }
  return block('Plane coordinates',
    switches('plane_basis',[['primitive',tex('HKL')+' (r.l.u.)'],['cartesian','Cartesian ('+tex(inverse_angstrom)+')']],a.basis)+
    '<div class="row"><span>'+tex('\\mathbf{Q} = \\mathbf{O} + s\\,\\mathbf{u} + t\\,\\mathbf{v}')+'</span><div class="inline">'+presets+'</div></div>'+
    axisLabels(cart?['Qx','Qy','Qz']:'hkl')+['origin','u','v'].map((k,i)=>vector('plane.'+k,a[k],['O','u','v'][i])).join('')+
    rangeFields('s, t ('+unit+')','plane.min','plane.max',a.min,a.max,tex('s,t')+' ('+(cart?tex(inverse_angstrom):unit)+')'),
    slab?btn('plane_axes:slab','Slab plane','small','title="Centre the cut on Γ in the plane of the two periodic translations"'):'')+
    block('Sampling',switches('plane_sampling',[['cells','Grid cells'],['linear','Linear interpolation']],a.sampling)+
    grid_controls(model,p)+
    field('Pixels per axis',num('plane.n',a.n,'Pixels per axis'))+counts+
    (Model.periodic_axes(model.cell).length?'<p class="hint">Grid spacing is '+tex(periodic_lengths(model,p).map(n=>'1/'+n).join('\\times '))+
    ' r.l.u. More pixels '+(cells?'trace cell boundaries more finely.':'sample the same interpolated response.')+'</p>':'')+grid_note(model,p));
}
function measurePanel(summary,domain_error) {
  const p=plan;
  let html=block('Measurement',measurement_settings(p,domain_error))+energy_panel(p);
  if (p.kind==='path') {
    const axes=model.cell.open?Model.periodic_axes(model.cell):[0,1,2];
    const layout=' style="--coords:'+axes.length+'"';
    const rows=p.path.map(([name,...point],i)=>'<div class="path-row"'+layout+'>'+textBox('path.'+i+'.0',name,'Label '+(i+1))+
      axes.map(j=>num('path.'+i+'.'+(j+1),point[j],'Point '+(i+1)+' '+'hkl'[j])).join('')+
      tool('remove:'+i,'trash','Remove point '+(i+1))+'</div>').join('');
    const markers=zone_geometry?.points.map(({row},i)=>btn('zone_point:'+i,math_name(row[0]),'',
      'title="'+esc(coord(row.slice(1)))+'" aria-label="Append '+esc(row[0])+'"')).join('');
    const L=suggested_grid(p);
    html+=block('Waypoints',
      (markers?'<div class="zone-points">'+markers+'</div>':'')+
      (rows?'<div class="path-row muted"'+layout+'><span>Label</span>'+axes.map(i=>'<span>'+tex('hkl'[i])+'</span>').join('')+'</div>'+rows:
        '<p class="hint">Click points in the Brillouin zone or enter coordinates below.</p>')+
      '<div class="row">'+plus('waypoint','Add point')+'<span class="muted">'+(model.cell.open?'Periodic axes':'Primitive')+' r.l.u.</span></div>'+
      grid_controls(model,p)+
      (L?btn('fit_grid','Use compatible grid '+grid_label(model,L),'small'):'')+grid_note(model,p),
      '<div class="inline">'+(model.cell.open&&axes.length===2?
        btn('slab_path','Zone path','small','title="Use the 2D zone of the periodic slab"'):'')+
      btn('clear_path','Clear all','small',rows?'':'disabled')+'</div>');
  }
  if (p.kind==='plane') html+=plane_panel(p,summary);
  if (p.kind==='powder') {
    const a=p.powder;
    html+=block('Radial sampling',rangeFields('|Q| (Å⁻¹)','powder.min','powder.max',a.min,a.max,tex(magnitude)+' ('+tex(inverse_angstrom)+')')+
      field('Radial points',num('powder.n',a.n,'Radial points'))+
      field('Directions per point',num('powder.angles',a.angles,'Directions per point'))+
      '<p class="hint">Equal weights over a Fibonacci sphere. Increase the direction count to check convergence.</p>');
  }
  if (p.kind==='powder') html+=grid_controls(model,p)+grid_note(model,p);
  return html+precisionNote(model,p);
}

function current_limits() {
  const custom=limits[scale_key()];
  if (custom) return custom;
  const a=auto_limits(result);
  if (!Comparison.active) return a;
  const b=auto_limits(Comparison.data);
  if (!a||!b) return a||b||[0,1];
  const high=Math.max(a[1],b[1]);
  return [contribution===3?-high:logarithmic?high*1e-4:0,high];
}
function auto_limits(result) {
  const {plan:p,x,channels}=result;
  const bin=v=>(v-p.lo)*p.nw/(p.hi-p.lo);
  const first=p.kind==='plane'?0:Math.max(0,Math.floor(bin(energy_limits[0])));
  const end=p.kind==='plane'?x.length:Math.min(p.nw,Math.ceil(bin(energy_limits[1])));
  if (end<=first&&Comparison.active) return null;
  const [lo,hi]=colour_limits(channels[contribution],x.length,contribution===3,first,end);
  return [logarithmic&&contribution!==3?Number((hi*1e-4).toPrecision(3)):lo,hi];
}
function intensity_controls() {
  const signed=contribution===3;
  const hint='Rescale from the 60th percentile of column peaks';
  return '<div class="inline colour-tools">'+choose('palette',palette_options,signed?signed_palette:palette,'Colour scale')+
    '<div title="'+(signed?'Symmetric logarithmic scale for signed intensity':'Intensity scale')+'">'+
    switches('colour_scale',[['linear','Lin'],['log','Log']],logarithmic?'log':'linear')+'</div>'+
    btn('auto_colour',icon('check')+'Auto','','title="'+hint+'" aria-pressed="'+!limits[scale_key()]+'"')+'</div>';
}
function axis_text(v) {
  if (v && Math.abs(v)<.001) return v.toExponential();
  return String(v);
}
// The harmonic thresholds are known even outside the frequency sweep.
// Extend only the unzoomed view, leaving the actual sampled window intact.
function full_window(show=Cut.continuum) {
  const a=run_window(result,show);
  if (!Comparison.active) return a;
  const b=run_window(Comparison.data,show);
  return [Math.min(a[0],b[0]),Math.max(a[1],b[1])];
}
function run_window(result,show) {
  const {lo,hi}=result.plan;
  if (!show||!result.edges) return [lo,hi];
  if (result.edge_window) return result.edge_window;
  const a=result.edges[0].reduce((v,x)=>Math.min(v,x),lo);
  const b=result.edges[1].reduce((v,x)=>Math.max(v,x),hi);
  const step=10**(Math.floor(Math.log10(b-a))-1);
  const round=x=>Number((x*step).toPrecision(12));
  const pad=.025*(b-a);
  return result.edge_window=[a<lo?round(Math.floor((a-pad)/step)):lo,b>hi?round(Math.ceil((b+pad)/step)):hi];
}
function uncomputed(ctx,x,y,w,h) {
  if (w<=0||h<=0) return;
  ctx.save();ctx.beginPath();ctx.rect(x,y,w,h);ctx.clip();
  ctx.fillStyle='#f6f6f6';ctx.fillRect(x,y,w,h);
  ctx.strokeStyle='#dedede';ctx.lineWidth=.8;ctx.beginPath();
  for (let i=-h;i<w;i+=10) {ctx.moveTo(x+i,y+h);ctx.lineTo(x+i+h,y);}
  ctx.stroke();ctx.restore();
}
function axis_controls() {
  const range=workspace==='results'&&result?.y?current_limits():null;
  axis_fields('','',range);
  if (Comparison.active) axis_fields('-b','b_',range);
}
function axis_fields(suffix,prefix,range) {
  const axis=$('axis-window'+suffix),colour=$('colour-window'+suffix);
  axis.hidden=workspace!=='results'||!result||result.plan.kind==='plane';
  colour.hidden=workspace!=='results'||!result?.y;
  if (axis.hidden) axis.replaceChildren();
  else patch(axis,num(prefix+'y_max',energy_limits[1],'Y max',false,String)+
    num(prefix+'y_min',energy_limits[0],'Y min',false,String)+
    (energy_limits.some((x,i)=>x!==full_window()[i])?tool('reset_energy','undo','Reset energy range'):''));
  if (colour.hidden) colour.replaceChildren();
  else {
    const [lo,hi]=range;
    patch(colour,num(prefix+'c_max',hi,'Colour maximum',false,axis_text)+num(prefix+'c_min',lo,'Colour minimum',false,axis_text));
  }
}
for (const axis of document.querySelectorAll('.axis-window')) {
  axis.onchange=e=>$('panel').onchange(e);
  axis.onkeydown=e=>$('panel').onkeydown(e);
  axis.onfocusin=e=>{if (e.target.tagName==='INPUT') e.target.select();};
}
$('exports-menu').onclick=e=>{
  if (e.target.closest('button')) $('exports-menu').hidePopover();
};
$('plot-tools').onchange=e=>{
  if (e.target.id==='show-modes') Cut.overlay=e.target.checked;
  else if (e.target.id==='show-linear-modes') Cut.linear=e.target.checked;
  else if (e.target.id==='show-continuum') {
    const auto=energy_limits.every((v,i)=>v===full_window()[i]);
    Cut.continuum=e.target.checked;
    const [lo,hi]=full_window();
    energy_limits=auto?[lo,hi]:[Math.max(lo,energy_limits[0]),Math.min(hi,energy_limits[1])];
    render();
  }
  else if (e.target.id==='show-onsets') Cut.onsets=e.target.checked;
  else if (e.target.id==='show-zones') {show_zones=e.target.checked;drawPlot();}
  else if (e.target.id==='path-zones') {
    ZoneView.neighbours[Model.periodic_axes(model.cell).length]=e.target.checked;
    ZoneView.fit();drawPlot();
  }
  else $('panel').onchange(e);
};

function edited_plan(values) {
  const next=clone(plan);
  for (const [key,v] of Object.entries(values))
    setValue(next,key,key==='temperature'&&temperature_unit==='K'?v*kb_mev_per_k:v);
  return validatePlan(next,model.cell.dimension);
}
function calculationInput(path,value,values={[path]:value}) {
  if (workspace==='results') {
    if (/^b_[yc]_/.test(path)) {
      path=path.slice(2);
      values=Object.fromEntries(Object.entries(values).map(([k,v])=>[k.slice(2),v]));
    }
    if (path==='palette') {
      if (contribution===3) signed_palette=value;
      else palette=value;
    }
    if (path==='y_min'||path==='y_max') {
      const [a,b]=energy_limits;
      const lo=values.y_min??a,hi=values.y_max??b;
      const p=result.plan;
      const [start,end]=full_window();
      ensure(lo>=start && hi<=end && hi>lo && [p,Comparison.data?.plan].some(v=>v&&hi>v.lo&&lo<v.hi),
        'Choose increasing limits within '+start+' to '+end+' meV that overlap the calculated range.');
      energy_limits=[lo,hi];
    }
    if (path==='c_min'||path==='c_max') {
      const [lo,hi]=current_limits(),a=values.c_min??lo,b=values.c_max??hi;
      ensure(b>a && Number.isFinite(b-a),'Choose increasing colour limits.');
      ensure(!logarithmic||contribution===3||a>0,'The logarithmic scale needs a positive minimum.');
      limits[scale_key()]=[a,b];
    }
    if (path==='cut_min'||path==='cut_max') {
      Cut.set_limit(values);
    }
    if (path==='b_cut_min'||path==='b_cut_max') {
      Comparison.other.set_limit({cut_min:values.b_cut_min,cut_max:values.b_cut_max});
    }
    render();return;
  }
  if (path==='domain_mode') return set_domains(value);
  if (path==='workers') {
    worker_limit=Number(value);
    try {localStorage.setItem(storage+'.workers',value);} catch {}
    return render();
  }
  if (path==='temperature_unit') {
    if (!pending.has('temperature')) temperature_unit=value;
    try {localStorage.setItem(storage+'.temperature_unit',temperature_unit);} catch {}
    return render();
  }
  plan=edited_plan(values);persist();render();
}

function calculationAction(act,key) {
  switch (act) {
    case 'energy': {
      const lo=$('panel').querySelector('[data-set="lo"]');
      lo.closest('.block').scrollIntoView({block:'nearest'});
      lo.focus({preventScroll:true});
      return;
    }
    case 'domain_weights': {
      if (plan.domains.mode==='symmetry') return set_domains('symmetry');
      for (const k of pending.keys()) if (k.startsWith('domains.weights.')) pending.delete(k);
      return calculationInput('domains.weights',plan.domains.weights.map(()=>1));
    }
    case 'sc':return QuarticUI.select(key);
    case 'sc_csv':return QuarticUI.csv();
    case 'theory':
      if (key==='linear'&&plan.self_consistent) return QuarticUI.disable(true);
      return calculationInput('linear',key==='linear');
    case 'geometry':
      if (plan.kind!==key) pending.clear();
      plan=change_geometry(plan,key);persist();return render();
    case 'plane_basis':return calculationInput('plane',Plane.convert(model,plan.plane,key));
    case 'plane_axes': {
      if (key==='slab') return calculationInput('plane',Plane.convert(model,Plane.slab(model.cell,plan.plane),plan.plane.basis));
      const [i,j]=[[0,1],[0,2],[1,2]][key];
      return calculationInput('plane',{...plan.plane,u:[...Model.identity[i]],v:[...Model.identity[j]]});
    }
    case 'plane_sampling':return calculationInput('plane.sampling',key);
    case 'plane_match':return calculationInput('plane.n',Number(key));
    case 'plane_view':plane_view=key;return render();
    case 'colour_scale':logarithmic=key==='log';return render();
    case 'auto_colour':delete limits[scale_key()];return render();
    case 'fit_cut':return (key==='b'?Comparison.other:Cut).fit();
    case 'reset_cut':return (key==='b'?Comparison.other:Cut).auto();
    case 'clear_path':plan={...plan,path:[]};persist();return render();
    case 'slab_path':return calculationInput('path',slab_path(model.cell,plan));
    case 'zone_reset':ZoneView.reset();return drawPlot();
    case 'zone_point':return append_waypoint(zone_geometry.points[+key].row);
    case 'grid_mode': {
      if (Array.isArray(plan.L)===(key==='axes')) return;
      for (const field of grid_fields(plan)) pending.delete(field);
      return calculationInput('L',key==='axes'?Array(model.cell.dimension).fill(plan.L):plan.L[Model.periodic_axes(model.cell)[0]]);
    }
    case 'fit_grid':return calculationInput('L',suggested_grid(plan));
    case 'reset_energy':energy_limits=full_window();return render();
    case 'waypoint': {
      if (!plan.path.length) return append_waypoint(['Γ',0,0,0]);
      const q=plan.path.at(-1).slice(1);
      q[Model.periodic_axes(model.cell)[0]]+=.5;
      return append_waypoint(['Q'+plan.path.length,...q]);
    }
    case 'remove':plan=clone(plan);plan.path.splice(Number(key),1);persist();return render();
    case 'run':return run();
    case 'stop':running.cancelled=true;running.close?.();return;
    case 'back':location.hash='model';return;
    case 'plan':location.hash='calculation';return;
    case 'channel':contribution=Number(key);return render();
    case 'run_history':return RunHistory.show();
    case 'compare':return RunHistory.show(true);
    case 'end_compare':Comparison.end();return render();
    case 'open_b':return Comparison.open_b();
    case 'save_run':return RunHistory.retry();
    case 'load_inputs': {
      const next=readProject(JSON.stringify({version:3,model:result.model,plan:result.plan}));
      replace(next.model,true,next.plan);return;
    }
    case 'run_python': {
      const data=key==='b'?Comparison.data:result;
      return save_python(data.model,data.plan);
    }
    case 'run_inputs':return download(slug(result.model.name)+'.json',
      JSON.stringify({version:3,model:result.model,plan:result.plan},null,2),'application/json');
    case 'csv':return saveCSV(key==='b'?Comparison.data:result);
    case 'site_csv':return save_sites();
    case 'image': {
      const data=key==='b'?Comparison.data:result;
      $(key==='b'?'chart-b':'chart').toBlob(blob=>download(slug(data.model.name)+(data.plan.linear?'-lswt-':'-')+data.plan.kind+'.png',blob));return;
    }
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
  if (!bar||QuarticUI.progress(job)) return;
  if (!job.total) {
    $('progress-label').textContent='Preparing calculation…';
    return;
  }
  bar.max=job.total;bar.value=job.done;
  $('percent').textContent=Math.floor(100*job.done/job.total)+'%';
  $('eta').textContent=job.remaining>0?' · '+remaining_time(job.remaining)+' left':'';
  const unit=job.plan.kind==='path'?(job.plan.domains?'solver points':'points'):'grid points';
  $('progress-label').textContent=job.done.toLocaleString()+' / '+job.total.toLocaleString()+' '+unit;
}
async function run() {
  if (running||pending.size) return guard_inputs();
  ensure(model.sites.length,'Add a basis site before running.');
  const job={model:clone(model),plan:clone(plan),worker_limit,cancelled:false};
  job.source_plan=plan;job.source_model=model;
  QuarticUI.attach(job);
  running=job;render();
  let last=performance.now();
  async function progress(n,total) {
    // Exclude each worker's first point (setup), then wait for a full
    // round of completions before showing an initial throughput estimate.
    const now=performance.now(),workers=job.worker_count;
    if (n===workers) job.first_at=now;
    if (n>=2*workers) job.remaining=(now-job.first_at)*(total-n)/(n-workers);
    if ((total && (!job.total || n===total || n===2*workers)) || now-last>32) {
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
    const snapshot={model:job.model,plan:job.plan,...data};
    const total=data.channels[0];
    const peak=total.reduce((a,b)=>Math.max(a,Math.abs(b)),0);
    const lowest=total.reduce((a,b)=>Math.min(a,b),0);
    if (lowest < -1e-8*peak) snapshot.negative=lowest;
    show_result(snapshot);
    RunHistory.save(snapshot);
    running=null;
    if (workspace==='calculation') location.hash='results';
    else render();
  } catch(e) {
    const reported=QuarticUI.failure(job,e);
    running=null;render();
    if (reported) $('quartic-tools')?.scrollIntoView({block:'nearest'});
    if (!job.cancelled&&!reported) message(/supplied order is not stationary/.test(e.message)?
      e.message+' Go to Model → Magnetic order and select Find minimum.':e);
  }
}
function show_result(snapshot) {
  Comparison.end();
  if (workspace==='results') pending.clear();
  result=snapshot;contribution=0;limits={};logarithmic=false;
  plane_view=result.plan.plane.basis;
  Cut.reset(result);
  energy_limits=full_window();
  clear_probe();
}
function worker_summary({worker_count,worker_heaps}) {
  const label=plural(worker_count,'worker');
  if (!worker_heaps?.every(Number.isFinite)) return label;
  const peak=Math.ceil(Math.max(...worker_heaps)/2**20);
  const total=Math.ceil(worker_heaps.reduce((a,b)=>a+b,0)/2**20);
  return label+' · <span title="WebAssembly heap capacity including unused space. All workers combined reached '+
    total+' MiB. Excludes the page and browser.">'+peak+' MiB peak heap/worker</span>';
}
// Reuse the live cut, editor footer and table so keyboard, editing and
// export handlers stay attached when switching back to another workspace.
function path_layout_ui(path) {
  const stage=$('stage'),main=stage.parentElement,cut=$('cut-panel'),aside=$('panel').parentElement;
  $('waypoints').hidden=$('run-header').hidden=$('cut-title').hidden=!path;
  hide_waypoint();
  if (!path) $('run-alerts').hidden=true;
  if (main.classList.contains('path-results')===path) return;
  main.classList.toggle('path-results',path);
  if (path) {
    main.insertBefore(cut,aside);
    $('run-header').append($('foot'));
  } else {
    stage.insertBefore(cut,$('visibility'));
    aside.append($('foot'));
    $('waypoints').replaceChildren();
    $('run-info').replaceChildren();
  }
}
function showCalculation() {
  const planning=workspace==='calculation';
  const incompatible=planning&&plan.self_consistent&&QuarticUI.conflict(model);
  const tabs=$('tabs'),panel=$('panel'),foot=$('foot');
  $('plot-tools').classList.toggle('result-tools',!planning && !!result);
  $('readout').textContent='';
  $('readout').classList.toggle('floating',!planning && !!result && result.plan.kind!=='path');
  $('readout').removeAttribute('style');
  if (!planning) tabs.replaceChildren();
  panel.inert=!!running && planning;
  chart.classList.toggle('zone',planning && plan.kind==='path');
  chart.style.cursor='';
  chart.setAttribute('aria-label',planning && plan.kind==='path'?
    'Brillouin zone. Click a marker to append it or use the waypoint buttons.':'Scattering plot');
  if (planning) {
    const dim=Model.periodic_axes(model.cell).length;
    patch(tabs,Object.entries(labels).filter(([k])=>k!=='path'||dim).map(([k,label])=>btn('geometry:'+k,label,'',
      'aria-pressed="'+(plan.kind===k)+'" '+(running?'disabled':''))).join(''));
    $('title').textContent=geometries[plan.kind];
    $('formula').innerHTML=math_title(model.name);
    let problem,summary,domain_error;
    if (plan.domains) {
      try {members(model,plan);}
      catch (e) {domain_error=e;}
    }
    patch($('plot-tools'),plan.kind==='path'?
      (dim>1?'<label class="inline overlay-choice"><input type="checkbox" id="path-zones" '+
        (ZoneView.neighbours[dim]?'checked':'')+'> Neighbouring zones</label>':'')+btn('zone_reset',icon('fit')+' Reset view'):
      plan.kind==='plane'&&dim?'<label class="inline overlay-choice"><input type="checkbox" id="show-zones" '+
        (show_zones?'checked':'')+'> Brillouin zones</label>':'');
    if (plan.kind==='path') {
      $('title').textContent=(model.cell.open?dim+'D ':'')+'Brillouin zone';
      try {
        const next=Zone.geometry(model);
        if (zone_geometry!==next) ZoneView.reset();
        zone_geometry=next;
      } catch (e) {zone_geometry=null;message(e);}
    }
    if (domain_error) {
      problem=true;$('counts').textContent='Check domains';
    } else if (plan.kind==='path' && plan.path.length<2) {
      problem=true;$('counts').textContent=plural(plan.path.length,'waypoint')+' · Select at least two';
    } else try {
      $('counts').textContent=samples(model,plan);
      if (plan.kind==='plane') {
        summary=plane_sampling(model,plan,innerWidth*innerHeight);
        if (summary.solves!==undefined) $('counts').textContent+=' · '+solver_count(summary.solves);
      }
      ensure(model.sites.length,'Add a site to the model first.');
    } catch (e) {problem=e;$('counts').textContent='Check inputs';}
    plane_ready=!!summary;
    patch(panel,measurePanel(summary,domain_error));
    if (problem?.fields) field_error(problem.fields,problem);
    else if (problem?.message) message(problem);
    // Blurring an input commits it between mousedown and click. Keep the
    // original button alive until the browser delivers that click.
    patch(foot,running?progress_bar():
      btn('back','Back to model')+btn('energy','Energy'+icon('down'),'energy-jump','title="Show energy settings"')+
      btn('run',icon('play')+' Run','primary',problem||incompatible?'disabled':''));
    if (running) show_progress(running);
  } else if (!result) {
    $('plot-tools').replaceChildren();
    $('title').textContent='Results';
    $('formula').innerHTML=math_title(model.name);
    $('counts').textContent='';
    RunHistory.restore();
    panel.innerHTML=block(RunHistory.loading?'Opening results…':'No results yet',
      RunHistory.loading?'':'<p>Run a calculation or open a previous result from History.</p>'+RunHistory.notice());
    foot.innerHTML=RunHistory.button()+btn('plan','Plan calculation '+icon('arrow'),'primary');
  } else {
    const p=result.plan,path=p.kind==='path';
    const stale=JSON.stringify([model,plan])!==JSON.stringify([result.model,p]);
    if (!path) $('run-alerts').replaceChildren();
    const plane=p.kind==='plane'?Plane.convert(result.model,p.plane,plane_view):null;
    const second=Comparison.data;
    const selector=p.linear||second?.plan.linear?'<b>'+(second?'Total':'LSWT')+'</b>':'<div id="contribution" role="group" aria-label="Scattering contribution">'+
      switches('channel',contribution_names.map((name,i)=>[i,name]),contribution)+'</div>';
    const compare=path&&(p.self_consistent==='quartic'||second?.plan.self_consistent==='quartic');
    const overlay=path?'<div class="inline overlays"><label class="inline overlay-choice" title="Show '+(compare?'self-consistent':'linear')+' spin-wave energies on the spectrum and cut">'+
      '<input type="checkbox" id="show-modes" '+(Cut.overlay?'checked':'')+'>'+(compare?'<span class="dressed-key"></span>'+(second&&!([p,second.plan].every(v=>v.self_consistent))?'Bands':'Dressed bands'):p.linear?' Bands':' LSWT')+'</label>'+
      (compare?'<label class="inline overlay-choice" title="Show the original harmonic energies on the spectrum and cut">'+
        '<input type="checkbox" id="show-linear-modes" '+(!result.linear_modes&&!second?.linear_modes?'disabled':Cut.linear?'checked':'')+'>'+
        '<span class="linear-key"></span>Linear spin-wave bands</label>':'')+
      '<label class="inline overlay-choice" title="Lower and upper edges of the two-magnon continuum">'+
      '<input type="checkbox" id="show-continuum" aria-label="Two-magnon continuum" '+(Cut.continuum?'checked':'')+'> Continuum</label>'+
      (result.onsets||second?.onsets?'<label class="inline overlay-choice" title="Dashed thresholds for individual band pairs" '+(Cut.continuum?'':'hidden')+'>'+
        '<input type="checkbox" id="show-onsets" '+(Cut.onsets?'checked':'')+'> Onsets</label>':'')+'</div>':'';
    patch($('plot-tools'),selector+overlay+(plane?switches('plane_view',plane_bases,plane_view):'')+
      intensity_controls()+'<button id="export-plot" popovertarget="exports-menu">'+icon('save')+'Export'+icon('down')+'</button>');
    chart.setAttribute('aria-label',contribution_names[contribution]+' · '+geometries[p.kind]);
    if (second) {
      Comparison.layout();
      patch($('exports-menu'),['A','B'].map((name,i)=>{
        const k=i?':b':'';
        return btn('csv'+k,name+' · '+(plane?'Plane':'Spectrum')+' CSV')+
          btn('image'+k,name+' · Plot PNG')+btn('run_python'+k,name+' · Python script (.py)');
      }).join(''));
      axis_controls();Cut.setup();requestAnimationFrame(drawPlot);return;
    }
    patch($('exports-menu'),btn('csv',icon('save')+(plane?'Plane CSV':'Spectrum CSV'))+btn('image',icon('save')+'Plot PNG')+
      (result.residuals?btn('sc_csv',icon('save')+'Convergence CSV'):'')+
      btn('run_python',icon('save')+'Python script (.py)')+btn('run_inputs',icon('save')+'Model and plan (.json)'));
    const spin=tex('S = '+quantity(fmt(result.model.spin)));
    const temperature=tex('T = '+quantity(decimal(p.temperature/kb_mev_per_k)))+' K'+
      (p.temperature?' · '+tex('k_{\\mathrm B}T = '+quantity(decimal(p.temperature)))+' meV':'');
    const parameters=[spin,temperature,grid_label(result.model,p.L),samples(result.model,p),p.nw+' energies',
      tex('\\delta = '+quantity(p.delta))+' meV',worker_summary(result)];
    if (p.domains) {
      const d=p.domains,kind=d.mode==='symmetry'?'Domain average':d.mode+'-fold '+tex(tuple(d.axis));
      const axes=d.mode==='symmetry'?Domains.axis_labels(result.model,d.rotations):[];
      const equal=d.weights.every(w=>w===d.weights[0]);
      const populations=d.weights.map((w,i)=>(axes[i]?axes[i]+' ':'')+decimal(w)).join(' ∶ ');
      parameters.push(kind+' · '+(equal?plural(d.weights.length,'domain')+' · equal weights':populations));
    }
    const title='<div class="run-name"><h2>'+math_title(result.model.name)+'</h2><span class="muted">'+
      (p.linear?'LSWT':'NLSWT')+' · '+projections[p.channel]+'</span></div>';
    const metadata='<div class="run-meta">'+parameters.map(s=>'<span>'+s+'</span>').join('')+'</div>';
    const warnings=QuarticUI.report(result)+RunHistory.notice()+(stale?'<p class="hint">This run uses different inputs from the current draft.</p>':'')+precisionNote(result.model,p)+
      (compare&&!result.linear_modes?'<p class="hint">This saved run predates linear band overlays. Run it again to include them.</p>':'')+
      (result.linear_modes?.some(row=>row.some(Number.isNaN))?'<p class="hint">Linear bands are omitted at momenta where the harmonic spectrum is unstable or unavailable.</p>':'')+
      (p.pinning?'<p class="hint">Pinning '+tex('\\eta = '+quantity(p.pinning))+' meV · Check low-energy features against smaller pinning.</p>':'')+
      (result.negative && !contribution?'<p class="hint">The total intensity reaches '+decimal(result.negative)+
        '. Negative intensities are unphysical. The cut and CSV retain their signs.</p>':'');
    if (path) {
      patch($('run-info'),title+metadata);
      $('run-alerts').hidden=!warnings;
      patch($('run-alerts'),warnings);
      patch(panel,site_results(result));
    } else {
      const details=plane?'<p>'+(plane_view==='cartesian'?'Cartesian ('+tex(inverse_angstrom)+')':
        'Primitive '+tex('HKL')+' (r.l.u.)')+' · '+(plane.sampling==='cells'?'Grid cells':'Linear interpolation')+'</p>'+
        ['origin','u','v'].map((k,i)=>'<p>'+math_coord(plane[k],['O','u','v'][i])+'</p>').join(''):
        '<p>'+tex(magnitude+' = '+quantity(p.powder.min))+' to '+tex(quantity(p.powder.max)+'\\,'+inverse_angstrom)+'</p>';
      patch(panel,block('Calculation',title+metadata+
        '<p class="hint">'+(plane?'Integrated over ':'Energy window ')+p.lo+' – '+p.hi+' meV · '+
        result.solves.toLocaleString()+' grid points</p>'+warnings)+site_results(result)+block('Coordinates',details));
    }
    patch(foot,RunHistory.button()+btn('back','Model')+
      (stale?btn('load_inputs','Load inputs '+icon('arrow'),'primary','title="Replace the draft with this run’s model and plan. Undo restores your draft."'):
        btn('plan','Edit calculation '+icon('arrow'),'primary')));
  }
  axis_controls();Cut.setup();
  requestAnimationFrame(drawPlot);
}
function save_sites() {
  const {model,expectations,plan:p}=result;
  const rows=['site,S,delta_S,ordered_spin,ordered_fraction,one_real,one_imag,pair_real,pair_imag'+(p.temperature?',kBT_meV':'')];
  for (const [i,{density,one,pair}] of expectations.entries()) {
    const spin=model.spin-density;
    rows.push(['"'+model.sites[i].name.replaceAll('"','""')+'"',model.spin,density,spin,spin/model.spin,...one,...pair].join(',')+
      (p.temperature?','+p.temperature:''));
  }
  download(slug(model.name)+(p.linear?'-lswt':'')+'-sites.csv',new Blob([rows.join('\n')+'\n'],{type:'text/csv'}));
}
function saveCSV(result) {
  const {x,y,channels,plan:p,points}=result;
  const chunks=[];
  const plane=p.kind==='plane'?Plane.convert(result.model,p.plane,plane_view):null;
  const columns=plane_view==='cartesian'?'Qx_A^-1,Qy_A^-1,Qz_A^-1':'h,k,l';
  const rows=[(p.kind==='path'?'h,k,l,distance_A^-1':plane?columns:'Q_A^-1')+
    (p.kind==='plane'?',lo_meV,hi_meV':',energy_meV')+(p.temperature?',kBT_meV':'')+',total,TT,LL,TL'];
  function flush() {
    if (rows.length) chunks.push(new Blob([rows.join('\n')+'\n']));
    rows.length=0;
  }
  for (let j=0;j<y.length;j++) for(let i=0;i<x.length;i++) {
    const index=j*x.length+i;
    const axis=p.kind==='path'?[...Model.grid_rlu(points[i],p.L),x[i]]:plane?Plane.point(plane,x[i],y[j]):[x[i]];
    rows.push([...axis,...(p.kind==='plane'?[p.lo,p.hi]:[y[j]]),...(p.temperature?[p.temperature]:[]),...channels.map(c=>c[index])].join(','));
    if (rows.length>=4096) flush();
  }
  flush();
  download(slug(result.model.name)+(p.domains?'-domains':'')+(p.linear?'-lswt-':'-')+p.kind+'.csv',new Blob(chunks,{type:'text/csv'}));
}


const chart=$('chart');
new ResizeObserver(drawPlot).observe(chart);
document.fonts.ready.then(drawPlot);
function drawPlot() {
  if (workspace==='model') return;
  draw_chart(chart,result,Cut,'');
  if (Comparison.active) draw_chart($('chart-b'),Comparison.data,Comparison.other,'-b');
}
function draw_chart(chart,result,cut,suffix) {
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
    ctx.font=canvas_font(size);ctx.textBaseline='middle';ctx.textAlign=align;ctx.fillStyle=c;ctx.fillText(text,x,y);
  }
  function marker([x,y],r,color) {
    ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fillStyle=color;ctx.fill();
  }
  chart.probe=null;
  if (workspace==='calculation') {
    if (plan.kind==='path') {
      if (zone_geometry) ZoneView.draw({ctx,w,h,label,marker,line},zone_geometry);
      return;
    }
    return preview({ctx,w,h,label,marker,line});
  }
  if (!result) {label('Run a calculation to see its result here.',w/2,h/2,18,'#6d6d6d');return;}
  drawData({ctx,w,h,label,line,chart,result,cut,suffix});
  cut.draw();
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
    const range=' = '+plan.powder.min+' – '+plan.powder.max+' ';
    const y=h/2+radius+25;
    label(range,w/2,y);
    const half=ctx.measureText(range).width/2;
    draw_tex(ctx,'radial',w/2-half-12,y,16);
    draw_tex(ctx,'inverse',w/2+half+14,y,16);
    return;
  }

  if (!plane_ready) return;
  draw_plane({ctx,w,h,label,marker,line},true);
}

const color_stops={
  ...palettes,
  diverging:[[47,86,167],[249,249,249],[175,39,34]],
  sea:[[246,251,255],[159,212,220],[47,151,176],[25,70,143],[11,24,64]],
  gray:[[255,255,255],[0,0,0]],
  ember:[[13,12,34],[54,24,87],[121,36,108],[199,55,72],[242,124,52],[251,202,85],[255,252,208]]
};
const active_stops=signed=>color_stops[signed?signed_palette:palette];
function colorAt(t,signed) {
  const stops=active_stops(signed);
  const v=Math.max(0,Math.min(1,t))*(stops.length-1),i=Math.min(stops.length-2,Math.floor(v));
  return stops[i].map((c,k)=>Math.round(c+(v-i)*(stops[i+1][k]-c)));
}
function nearest(axis,value) {
  let i=0,j=axis.length-1;
  while (j-i>1) {const mid=(i+j)>>1;if (axis[mid]<value) i=mid;else j=mid;}
  return value-axis[i]<axis[j]-value?i:j;
}
const map_top=27;
function colour_bar({ctx,w,label,suffix},left,right,top,bottom,scale,signed) {
  const tick=v=>v!==0&&(Math.abs(v)<.01||Math.abs(v)>=1e4)?v.toExponential(1).replace('e+','e'):String(Number(v.toPrecision(3)));
  const bar=Math.round(right)+(w<460?7:15),width=11;
  top=Math.round(top);bottom=Math.round(bottom);
  const height=bottom-top;
  const plot=$('plot'+suffix).style;
  for (const [k,v] of Object.entries({left,bar,top,bottom})) plot.setProperty('--'+k,v+'px');
  // One continuous fill avoids seams between rows at fractional display scales.
  const gradient=ctx.createLinearGradient(0,bottom,0,top),stops=active_stops(signed);
  stops.forEach((rgb,i)=>gradient.addColorStop(i/(stops.length-1),'rgb('+rgb.join(',')+')'));
  ctx.fillStyle=gradient;
  ctx.fillRect(bar,top,width,height);
  draw_tex(ctx,'I',bar+width/2,top-14,14);
  // Keep the frame and ticks on the canvas so they also appear in PNGs.
  ctx.strokeStyle='#000';ctx.lineWidth=1;
  ctx.strokeRect(bar+.5,top+.5,width-1,height-1);
  ctx.beginPath();
  const steps=height<120?2:4;
  for (let n=0;n<=steps;n++) {
    const y=top+.5+Math.round((height-1)*n/steps);
    ctx.moveTo(bar+width-.5,y);ctx.lineTo(bar+width+4,y);
    label(tick(scale.tick(1-n/steps)),bar+width+8,y,13,'#4b4b4b','left');
  }
  ctx.stroke();
}

// Draw the actual affine image of the sample rectangle in the selected
// coordinates. No interpolation or solver calls are needed to change axes.
function draw_plane(view,planning) {
  const {ctx,w,h,label,line,result}=view;
  const m=planning?model:result.model,p=planning?plan:result.plan;
  const basis=planning?p.plane.basis:plane_view;
  const {plane,labels,corners,inverse}=Plane.axes(m,p.plane,basis);
  const {min,max,n}=plane;
  const [x0,y0]=[0,1].map(k=>Math.min(...corners.map(q=>q[k])));
  const [x1,y1]=[0,1].map(k=>Math.max(...corners.map(q=>q[k])));
  const pad=w<460?56:78,room=w-pad-(planning?30:w<460?79:103);
  const available=h-map_top-62;
  const size=Math.min(room/(x1-x0),available/(y1-y0));
  if (!Number.isFinite(size)||size<=0) return;
  const width=size*(x1-x0),height=size*(y1-y0);
  const left=pad+(room-width)/2,top=map_top+(available-height)/2;
  const right=left+width,bottom=top+height;
  const X=x=>left+size*(x-x0),Y=y=>bottom-size*(y-y0);
  const points=corners.map(([x,y])=>[X(x),Y(y)]);
  const [o,a,,b]=points;
  const img=document.createElement('canvas');
  const sampler=Plane.sampler(m,p);
  // In the preview, trace changes of finite grid cell, not lines at
  // independently rounded h, k and l. Show sparse sample centres as dots.
  const lookup=planning?null:Plane.pixel_lookup(m,p.plane);
  const display=Math.ceil(Math.max(width,height)*window.devicePixelRatio);
  const r=planning?Math.max(321,Math.min(641,display)):Math.max(2,lookup?display:Math.min(n,display));
  const zones=planning&&show_zones?Plane.zone_edges(m,p.plane,8*r):[];
  const boundary=[56,56,56];
  img.width=img.height=r;
  const c=img.getContext('2d'),pixels=c.createImageData(r,r);
  if (planning) {
    const row=new Array(r),axis=spaced(min,max,r);
    const same=(a,b)=>a&&a.every((x,i)=>x===b[i]);
    const zone_at=zones===null?Plane.nearest_node(Model.reduced_cell(m.cell)):null;
    const lengths=periodic_lengths(m,p);
    const zone_row=[];
    for (let j=0;j<r;j++) for (let i=0;i<r;i++) {
      const q=sampler.grid(axis[i],axis[j]);
      const node=sampler.nearest?sampler.nearest(q):q.map(Math.floor);
      const edge=(i&&!same(row[i-1],node))||(j&&!same(row[i],node));
      const shade=edge?145:246;
      pixels.data.set([shade,shade,shade,255],4*(j*r+i));
      row[i]=node;
      if (zone_at) {
        const z=zone_at(Model.grid_rlu(q,lengths));
        if ((i&&!same(zone_row[i-1],z))||(j&&!same(zone_row[i],z)))
          pixels.data.set(boundary,4*(j*r+i));
        zone_row[i]=z;
      }
    }
  } else {
    const signed=contribution===3,scale=intensity_scale(...current_limits(),logarithmic,signed);
    const bins=Array.from({length:1025},(_,i)=>[...colorAt(i/1024,signed),255]);
    const values=result.channels[contribution],step=(n-1)/(r-1);
    for (let j=0;j<r;j++) for (let i=0;i<r;i++) {
      const index=lookup?lookup(i*step,j*step):Math.round(j*step)*n+Math.round(i*step);
      pixels.data.set(bins[Math.round(scale.position(values[index])*1024)]||bins[0],4*(j*r+i));
    }
    colour_bar(view,left,right,top,bottom,scale,signed);
  }
  c.putImageData(pixels,0,0);
  ctx.save();
  ctx.transform(a[0]-o[0],a[1]-o[1],b[0]-o[0],b[1]-o[1],o[0],o[1]);
  // Samples are centred on the requested Q, including both endpoints.
  ctx.imageSmoothingEnabled=planning;
  ctx.drawImage(img,.5,.5,r-1,r-1,0,0,1,1);
  ctx.restore();
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const corner of points.slice(1)) ctx.lineTo(...corner);
  ctx.closePath();
  if (zones?.length) {
    const screen=([s,t])=>o.map((v,k)=>v+(a[k]-v)*s+(b[k]-v)*t);
    for (const [start,end] of zones) {
      ctx.moveTo(...screen(start));ctx.lineTo(...screen(end));
    }
  }
  ctx.strokeStyle='rgb('+boundary.join(',')+')';ctx.lineWidth=1;ctx.stroke();
  if (planning&&n<=41) for(let j=0;j<n;j++) for(let i=0;i<n;i++) {
    const at=o.map((v,k)=>v+((a[k]-v)*i+(b[k]-v)*j)/(n-1));
    view.marker(at,1.8,'#333');
  }
  line([left,top],[left,bottom],'#333');line([left,bottom],[right,bottom],'#333');
  for (const v of axis_ticks(x0,x1,Math.max(2,Math.min(8,Math.floor(width/65))))) {
    line([X(v),bottom],[X(v),bottom+4],'#333');label(String(v),X(v),bottom+16,14);
  }
  for (const v of axis_ticks(y0,y1,Math.max(2,Math.min(8,Math.floor(height/45))))) {
    line([left-4,Y(v)],[left,Y(v)],'#333');label(String(v),left-8,Y(v),14,'#333','right');
  }
  draw_plane_axis(ctx,labels[0],(left+right)/2,bottom+41);
  ctx.save();ctx.translate(left-pad+13,(top+bottom)/2);ctx.rotate(-Math.PI/2);
  draw_plane_axis(ctx,labels[1],0,0);ctx.restore();
  if (planning) return;
  view.chart.probe=(px,py)=>{
    const [s,t]=inverse(x0+(px-left)/size,y0+(bottom-py)/size);
    if (s<min||s>max||t<min||t>max) return '';
    const to_index=(n-1)/(max-min);
    const index=lookup?lookup((s-min)*to_index,(t-min)*to_index):nearest(result.y,t)*n+nearest(result.x,s);
    const x=result.x[index%n],y=result.y[Math.floor(index/n)];
    const q=Plane.point(plane,x,y),grid=sampler.grid(x,y);
    const unit=basis==='cartesian'?' '+tex(inverse_angstrom):' r.l.u.';
    let note='';
    if (!grid.every(Number.isInteger)) {
      if (sampler.nearest) {
        const node=sampler.nearest(grid);
        const phase=sampler.vector(x,y,node);
        const at=basis==='cartesian'?mul(phase,1/m.units):m.cell.vectors.map(a=>dot(a,phase)/(2*Math.PI));
        note='\nGrid '+math_coord(at.map(v=>Math.abs(v)<1e-12?0:v));
      } else note=' · interpolated';
    }
    return math_coord(q,'Q')+unit+note+'\n'+tex('I = '+quantity(decimal(result.channels[contribution][index])));
  };
}
// Overlay focus and touch targets on the actual canvas ticks. Match by path
// index, since a repeated label can refer to a different reciprocal zone.
function tick_rows(ctx,ticks,X,size) {
  if (!ticks) return [];
  // Compact a crowded path without moving any of its actual momentum ticks.
  // Leave every tick focusable even if neither row can fit its full label.
  ctx.font=canvas_font(size);
  const ends=[-Infinity,-Infinity];
  return ticks.map(([name,v])=>{
    const bounds=plot_tex.symbols['point:'+name]?.bounds;
    const half=(bounds?bounds[2]*size/1000:ctx.measureText(name).width)/2;
    const row=ends.findIndex(right=>X(v)-half>=right+5);
    if (row>=0) ends[row]=X(v)+half;
    return row;
  });
}
function waypoint_labels(X,bottom,result,suffix,rows) {
  const bar=$('waypoints'+suffix),info=$('waypoint-info'+suffix),ticks=result.ticks;
  const axes=Model.periodic_axes(result.model.cell);
  const basis=axes.length===result.model.cell.dimension?'Primitive':'Periodic';
  const at=i=>axes.map(axis=>result.plan.path[i][axis+1]);
  const coordinates=axes.map(i=>'hkl'[i]).join(',');
  const labels=ticks.map(([name,v],i)=>{
    const x=X(v),q=at(i);
    const half=Math.max(1,Math.min(20,i?(x-X(ticks[i-1][1]))/2:Infinity,
      i+1<ticks.length?(X(ticks[i+1][1])-x)/2:Infinity));
    const label=(name||'Point')+' · waypoint '+(i+1)+' · Q = '+coord(q)+' · '+basis+' r.l.u.';
    const dy=rows[i]===1?18:0;
    return '<button aria-label="'+esc(label)+'" data-tick="'+i+'" style="top:'+dy+'px;left:'+x+'px;width:'+2*half+'px"></button>';
  });
  bar.style.top=bottom+'px';
  patch(bar,labels.join(''));
  function show(button) {
    const q=at(+button.dataset.tick);
    const i=+button.dataset.tick;
    info.innerHTML=(rows[i]<0?math_name(ticks[i][0])+' · ':'')+math_coord(q,'Q')+' <span>'+basis+' '+tex('('+coordinates+')')+' · r.l.u.</span>';
    info.hidden=false;
    const x=parseFloat(button.style.left),left=Math.max(2,Math.min(x-info.offsetWidth/2,bar.clientWidth-info.offsetWidth-2));
    info.style.left=left+'px';info.style.top=bottom-info.offsetHeight-5+'px';
    info.style.setProperty('--arrow',x-left+'px');
    for (const b of bar.children) b.classList.toggle('active',b===button);
  }
  bar.onpointerover=e=>{if (e.pointerType!=='touch' && e.target.dataset.tick) show(e.target);};
  for (const button of bar.children) {
    button.onfocus=button.onclick=()=>show(button);
    button.onblur=hide_waypoint;
  }
  bar.onpointerleave=e=>{if (e.pointerType!=='touch') hide_waypoint();};
  bar.onkeydown=e=>{if (e.key==='Escape') hide_waypoint();};
}
function hide_waypoint() {
  for (const suffix of ['','-b']) {
    $('waypoint-info'+suffix).hidden=true;
    $('waypoints'+suffix).querySelector('.active')?.classList.remove('active');
  }
}
document.addEventListener('pointerdown',e=>{
  if (!e.target.closest('#waypoints,#waypoints-b')) hide_waypoint();
});
function drawData(view) {
  const {result,cut,suffix}=view;
  if (result.plan.kind==='plane') return draw_plane(view,false);
  const {ctx,w,h,label,line}=view;
  const {x,y,ticks,plan:p}=result;
  const data=result.channels[contribution];
  const signed=contribution===3;
  const [low,high]=current_limits();
  const scale=intensity_scale(low,high,logarithmic,signed);
  const {position}=scale;
  const left=w<460?57:78,right=w-(w<460?79:103);
  const width=right-left;
  const X=v=>left+width*(v-x[0])/(x.at(-1)-x[0]);
  const small=w<450?12:14,size=ticks&&w>500?16:small;
  const rows=tick_rows(ctx,ticks,X,size);
  const top=map_top,bottom=h-(ticks?(rows.includes(1)?53:35):61);
  const height=bottom-top;
  if (width<5 || height<5) return;
  const [lo,hi]=energy_limits;
  const edges=distance_edges(x);
  const energy_bin=v=>Math.max(0,Math.min(y.length-1,Math.floor((v-p.lo)*p.nw/(p.hi-p.lo))));
  const Y=v=>bottom-height*(v-lo)/(hi-lo);
  const xAt=f=>x[0]+f*(x.at(-1)-x[0]);
  {
    cut.set_geometry({X,left,top,width,height});
    // Match logistics/plot.py. Column boundaries are the midpoints
    // of adjacent Q distances, including unequal steps on either side of a corner.
    const img=document.createElement('canvas');
    // Sample the visible window directly. Arbitrarily fine energy grids can
    // exceed a browser's canvas dimensions even when the data fit easily.
    img.width=Math.ceil(width*window.devicePixelRatio);
    img.height=Math.ceil(height*window.devicePixelRatio);
    const bins_y=Array.from({length:img.height},(_,k)=>energy_bin(hi-(k+.5)*(hi-lo)/img.height));
    const c=img.getContext('2d'), pixels=c.createImageData(img.width,img.height);
    const bins=Array.from({length:1025},(_,i)=>[...colorAt(i/1024,signed),255]);
    let j=0;
    for (let i=0;i<img.width;i++) {
      const distance=xAt((i+.5)/img.width);
      while (j+1<x.length && distance>=edges[j+1]) j++;
      for (let k=0;k<img.height;k++) {
        const v=position(data[bins_y[k]*x.length+j]);
        const color=bins[Math.round(1024*v)];
        pixels.data.set(color||bins[0],(k*img.width+i)*4);
      }
    }
    c.putImageData(pixels,0,0);
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(img,left,top,width,height);
    if (hi>p.hi) uncomputed(ctx,left,top,width,Y(p.hi)-top);
    if (lo<p.lo) uncomputed(ctx,left,Y(p.lo),width,bottom-Y(p.lo));
    if (result.modes) cut.draw_modes(ctx,X,Y,left,top,width,height);
    colour_bar(view,left,right,top,bottom,scale,signed);
  }
  const marks=ticks||spaced(x[0],x.at(-1),w<480?3:5).map(v=>[decimal(v),v]);
  for (const [i,[name,v]] of marks.entries()) {
    if (v>x[0]&&v<x.at(-1)) line([X(v),top],[X(v),bottom],'#8888');
    if (rows[i]<0) continue;
    const at=bottom+16+(rows[i]===1?18:0);
    if (!ticks || !draw_tex(ctx,'point:'+name,X(v),at,size)) label(name,X(v),at,size);
  }
  const values=axis_ticks(lo,hi,Math.min(7,Math.max(2,Math.floor(height/44))));
  values.splice(0,values.length,lo,...values.filter(v=>Y(v)-top>23&&bottom-Y(v)>23),hi);
  for (const v of values) {
    line([left-4,Y(v)],[left,Y(v)],'#282828');label(String(v),left-8,Y(v),small,'#333','right');
  }
  ctx.strokeStyle='#303030';ctx.lineWidth=1;ctx.strokeRect(left,top,width,height);
  if (!ticks) draw_tex(ctx,'powder',(left+right)/2,bottom+42,16);
  ctx.save();ctx.translate(13,(top+bottom)/2);ctx.rotate(-Math.PI/2);
  label('Energy (meV)',0,0,16);ctx.restore();
  if (ticks) return waypoint_labels(X,bottom,result,suffix,rows);
  view.chart.probe=(px,py)=>{
    if (px<left||px>right||py<top||py>bottom) return '';
    const vy=lo+(bottom-py)/height*(hi-lo);
    if (vy<p.lo||vy>=p.hi) return '';
    const i=nearest(x,xAt((px-left)/width)),j=energy_bin(vy);
    let peak='';
    if (!signed && w>525) {
      let best=-1;
      for (let k=0;k<y.length;k++) {
        if (y[k]<lo || y[k]>=hi) continue;
        if (data[k*x.length+i]>(best<0?0:data[best*x.length+i])) best=k;
      }
      if (best>=0) peak='\nColumn max at '+decimal(y[best])+' meV';
    }
    return tex(magnitude+' = '+quantity(decimal(x[i]))+'\\,'+inverse_angstrom)+'\n'+decimal(y[j])+' meV · '+
      tex('I = '+quantity(decimal(data[j*x.length+i])))+peak;
  };
}
// Only show the raw value when the pointer rests on the map. Leave the
// full height of the panel to the axes and never cover a drag operation.
let probe_timer;
function clear_probe() {
  clearTimeout(probe_timer);
  $('readout').textContent='';
  $('readout-b').textContent='';
}
for (const chart of [$('chart'),$('chart-b')]) {
  chart.onpointermove=e=>{
    if (workspace==='calculation' && plan.kind==='path') return;
    clear_probe();
    if (!chart.probe || e.buttons || e.pointerType==='touch') return;
    const {offsetX:x,offsetY:y}=e;
    const at=chart.probe;
    probe_timer=setTimeout(()=>{
      if (at!==chart.probe || workspace!=='results') return;
      const el=$(chart.id==='chart'?'readout':'readout-b');
      el.innerHTML=at(x,y);
      el.style.left=Math.max(1,Math.min(x+13,chart.clientWidth-el.offsetWidth-2))+'px';
      el.style.top=Math.max(1,Math.min(y>el.offsetHeight+14?y-el.offsetHeight-10:y+12,
        chart.clientHeight-el.offsetHeight-2))+'px';
    },280);
  };
  chart.addEventListener('pointerdown',clear_probe);
  chart.onpointerleave=clear_probe;
}

ZoneView.bind(chart,drawPlot,append_waypoint);
