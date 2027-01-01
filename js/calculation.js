"use strict";
let running=null, contribution=0, palette='cubehelix_r', plane_ready=false;
let energy_limits=null,signed_palette='diverging',zone_geometry=null;
const palette_options=[...Object.keys(palettes).map(k=>[k,titleCase(k).replace(/_r$/, ' (rev.)')]),['ember','Ember'],
  ['sea','Ocean'],['gray','Greyscale'],['diverging','Blue–red']];
let limits={},logarithmic=false,plane_view='cartesian',show_zones=true;
const contribution_names=['Total','TT','LL','TL','Connected','Bragg'];
const observables={dynamic:'Inelastic spectrum',equal_time:'Equal-time structure factor',first_moment:'First moment',susceptibility:'Static susceptibility'};
const components={perpendicular:'Transverse to Q',trace:'Trace',xx:'xx',yy:'yy',zz:'zz',
  xy:'Re xy',xz:'Re xz',yz:'Re yz',im_xy:'Im xy',im_xz:'Im xz',im_yz:'Im yz'};
const off_diagonal=p=>is_static(p)&&['xy','xz','yz'].includes(p.component?.slice(-2));
const signed_scale=()=>contribution===3||[result,Comparison.data].some(d=>d&&
  (off_diagonal(d.plan)||(is_static(d.plan)&&d.negative&&contribution===0)));
const scale_units=p=>is_static(p)?p.observable+(p.moments===false?'_spin':'_moment'):'';
function ion_label(key) {
  return key[0].toUpperCase()+key.slice(1).replace(/[0-4+]/g,c=>'⁰¹²³⁴⁺'['01234+'.indexOf(c)]);
}
function ion_symbol(key) {
  const label=ion_label(key),parts=/^([a-z]+)(0|\d\+)$/i.exec(key);
  if (!parts) return esc(label);
  return '<span aria-label="'+esc(label)+'">'+tex('\\mathrm{'+label.slice(0,parts[1].length)+'}^{'+parts[2]+'}')+'</span>';
}
function component_label(p) {
  const key=p.component??'perpendicular';
  if (key==='perpendicular') return 'Transverse to '+tex(bold('Q'));
  if (key==='trace') return 'Trace';
  const part=key.startsWith('im_')?'\\operatorname{Im}\\,':off_diagonal(p)?'\\operatorname{Re}\\,':'';
  const tensor=p.observable==='first_moment'&&!p.symmetrized?'M_{1,'+key.slice(-2)+'}':map_tex(p)+'_{'+key.slice(-2)+'}';
  return tex(part+tensor);
}
function factor_control(p) {
  if (bare_response(p)) return '';
  const key=ion_key(model,p);
  return '<div class="field magnetic-factor"><label class="inline"><input type="checkbox" id="magnetic-factor" '+
    (p.form_factor?'checked':key?'':'disabled')+'>Magnetic form factor</label>'+
    btn('edit_ion',key?ion_symbol(key):'Choose ion','small','title="Edit magnetic ion in Sites"')+'</div>';
}
function measurement_label(p,m,plain=false) {
  const key=ion_key(m,p);
  const factor=p.form_factor&&!bare_response(p)&&Object.hasOwn(ion_table,key)?' · '+(plain?ion_label(key):ion_symbol(key))+' form factor':'';
  if (!is_static(p)) return (powder_integral(p)?'Integrated · ':'')+projections[p.channel]+factor;
  const part=p.observable==='first_moment'?(p.symmetrized?' · Symmetrized':' · Ordered'):
    p.observable==='equal_time'?(p.include_bragg?' + Bragg':' · Bragg excluded'):'';
  return observables[p.observable]+part+' · '+(plain?components[p.component??'perpendicular']:component_label(p))+
    (p.moments===false?' · Spins':' · Moments')+factor;
}
function static_options(p) {
  if (!is_static(p)) return field('Projection',choose('channel',Object.entries(projections),p.channel,'Projection'));
  const chi=p.observable==='susceptibility',first=p.observable==='first_moment';
  return field('Component'+(off_diagonal(p)?' '+component_label(p):''),choose('component',Object.entries(components),p.component??'perpendicular','Component'))+
    '<div class="field"><span>Operators</span>'+switches('operators',[['moments','Moments'],['spins','Spins']],p.moments===false?'spins':'moments')+'</div>'+
    (first?'<div class="field"><span>Form</span>'+switches('moment_form',[['ordered','Ordered'],['symmetrized','Symmetrized']],p.symmetrized?'symmetrized':'ordered')+'</div>':
      chi?'':'<div class="field"><span>Bragg peaks</span>'+switches('bragg',[['off','Exclude'],['on','Include']],p.include_bragg?'on':'off')+'</div>')+
    '<p class="hint">'+(first?
      (p.symmetrized?tex('F('+bold('Q')+') = \\frac{M_1('+bold('Q')+') + M_1^{\\mathrm T}(-'+bold('Q')+')}{2}',true):
        tex('M_1 = \\int_{-\\infty}^{\\infty} E\\,S('+bold('Q')+',E)\\,\\mathrm{d}E',true))+
      'Includes energy gain and loss before broadening.':
      chi?'Isothermal response per '+Units.energy+'. A zero mode at the measured momentum requires pinning.':
      'All energy transfers, including connected weight at zero.'+(p.include_bragg?' The nonlinear Bragg correction can require a second sum over the full grid.':''))+
      (p.resume_quartic?' Gaussian-only settings are paused. Select Quartic to include one-loop corrections.':'')+
      (p.moments===false?' Spins omit the site maps. With different local axes the projection need not represent a lab measurement.':'')+
      ((p.component??'perpendicular')==='perpendicular'?' Trace perpendicular to '+tex(bold('Q'))+'. At zero use '+tex('+x')+'.':'')+'</p>';
}
const scale_key=(data=result)=>scale_units(data.plan)+contribution+(logarithmic?'_log':'_linear');
const geometries={path:'Momentum path',plane:'Momentum plane',powder:'Powder average'};
const projections={neutron:'Unpolarized neutrons',trace:'Spin trace'};
const labels={path:'Path',plane:'Plane',powder:'Powder'};
let worker_limit=0;
try {
  const saved_count=Number(localStorage.getItem(storage+'.workers'));
  if (Number.isInteger(saved_count)&&saved_count>0) worker_limit=Math.min(saved_count,navigator.hardwareConcurrency||1);
} catch {} // Local files can be opened with storage disabled.
function domain_choices(m,p,error) {
  if (m.spiral) return p.domains?btn('spiralSingle','Use single domain','small'):'';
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
function thermal_label(t) {
  return Units.temp==='K'?with_unit('T = '+quantity(decimal(t/kb_mev_per_k)),'K'):
    with_unit('k_{\\mathrm B}T = '+quantity(decimal(energy_value(t))),Units.energy);
}
function measurement_settings(p,domain_error) {
  const kelvin=Units.temp==='K';
  return field('Observable',choose('observable',Object.entries(observables),p.observable??'dynamic','Observable'))+
    '<div class="field"><span>Spin waves</span>'+switches('theory',[['linear','Linear'],['nonlinear','Nonlinear']],p.linear?'linear':'nonlinear')+'</div>'+
    Backends.control(model,p)+(Backends.selected==='sunny'?'':QuarticUI.choice(p))+
    static_options(p)+factor_control(p)+
    (p.kind==='powder'&&!is_static(p)?'<div class="field"><span>Output</span>'+
      switches('powder_output',[['spectrum','Spectrum'],['integral','Integrated']],powder_integral(p)?'integral':'spectrum')+'</div>':'')+
    '<div class="field"><span>'+(kelvin?'Temperature (K)':tex('k_{\\mathrm B}T')+' ('+Units.energy+')')+
    '</span><span class="inline">'+num('temperature',p.temperature,'Temperature',false,String)+'</span></div>'+
    domain_choices(model,p,domain_error)+
    (!is_static(p)&&p.temperature>0?'<p class="hint">Fixed order at '+decimal(p.temperature/kb_mev_per_k)+' K · '+with_unit('k_{\\mathrm B}T = '+quantity(decimal(energy_value(p.temperature))),Units.energy)+'. Use a negative lower energy for neutron energy gain.</p>':'');
}
let pin_report;
function pin_input(p) {
  return num('pinning',p.pinning??0,'Order pinning in '+Units.energy,false,x=>String(Number(x.toPrecision(9))));
}
function pin_control(p) {
  const current=pin_report?.model===model&&pin_report.plan===p?pin_report:null;
  const error=current?.error,report=current?.report;
  let note='';
  if (report?.suggested) {
    const gap=with_unit(quantity(decimal(energy_value(report.trial_gap))),Units.energy);
    const {index,singular}=report.point;
    const where=index.every(x=>x===0)?tex('\\Gamma'):math_coord(index);
    note=(singular?plural(singular,'singular mode'):'Zero mode')+' at '+where+
      (report.count>1?' · '+plural(report.count,'affected grid point'):'')+'. Trial gap '+gap+'.';
    const i=report.trial_density.findIndex(v=>v>=model.spin);
    if (i>=0) note+=' The affected points alone exhaust the spin at '+esc(model.sites[i].name)+'. Check the grid and order.';
  } else if (report) {
    note=(report.count?'These regular zero modes need no pinning for this measurement.':
      'No zero modes on the bare grid.')+(p.pinning?' Existing pinning unchanged.':'');
  }
  return '<div class="pin-control">'+
    (current?.unstable?'':btn('set_pinning','Set sensible pinning field','small',
      'title="Check the unpinned harmonic grid and set the suggested energy for this calculation"'))+
    (error?'<p role="alert" class="error">'+esc(error)+'</p>':
      note?'<p role="status" class="hint">'+note+'</p>':'')+'</div>';
}
function show_pinning() {
  StudioSheet.reveal();
  $('solver-settings')?.scrollIntoView({block:'nearest'});
}
async function set_pinning() {
  if (running||pending.size) return guard_inputs();
  const job={model,plan,scan:true,cancelled:false};
  const active=()=>!job.cancelled&&workspace==='calculation'&&job.model===model&&job.plan===plan;
  try {
    // A diagnostic needs just the harmonic grid, independent of energy sampling.
    check_grid(model,{...plan,observable:'equal_time',include_bragg:false});
    ensure(globalThis.swim_static?.prototype.zero_modes,'Reload Studio with the current pinning solver.');
    track_ewald(job);
    // Sunny's paraunitary solve requires strictly positive modes even at T=0.
    const needsGap=Backends.selected==='sunny';
    const config={...solver_input(model,plan,true),observable:needsGap?'susceptibility':plan.observable,on_ewald:job.on_ewald};
    const worker=new swim_static(config),workers=[worker];
    job.close=()=>{for (const w of workers) w.close();};
    running=job;pin_report=null;render();
    if (config.dipolar) {
      // Split just the geometry. One worker checks the full harmonic
      // grid and repeats the pinning trials with its assembled table.
      const {available,auto}=worker_settings(model,{...plan,observable:'equal_time',include_bragg:false});
      const count=Math.min(grid_count(model,plan),available,worker_limit||auto);
      const ew=EwaldMemory.plan(model,config,count);
      if (ew&&!ew.hit&&worker.ewald_block) {
        while (workers.length<count) {
          try {workers.push(new swim_static(config));}
          catch (e) {if (e.name==='QuotaExceededError') break;throw e;}
        }
      }
      await EwaldMemory.prepare(workers,ew,job);
      while (workers.length>1) workers.pop().close();
    }
    const report=await worker.zero_modes();
    if (!active()) return;
    if (report.suggested>0) {
      plan=edited_plan({pinning:report.suggested});
      persist();
    }
    pin_report={model,plan,report};
  } catch (e) {
    if (active()) pin_report={model,plan,error:e.message,unstable:/negative harmonic stiffness/i.test(e.message)};
  } finally {
    job.close?.();
    running=null;render();
    if (!job.cancelled&&workspace==='calculation'&&pin_report?.model===model&&pin_report.plan===plan) show_pinning();
  }
}
function dipolar_limit(p) {
  const notes=' Dipoles use direct solves.'+(p.self_consistent&&!p.corrections?' Gaussian response omits cubic terms.':'');
  if (Model.periodic_axes(model.cell).length<3)
    return '<p class="hint">'+dipole_geometry(model)+'. No directional Γ limit.'+notes+'</p>';
  const mode=p.dipolar_direction??'x';
  return '<div class="dipolar-limit">'+field('Dipolar Γ limit',choose('dipolar_direction',
    [['x','x'],['y','y'],['z','z'],['custom','Custom']],mode,'Dipolar Γ limit'))+
    (mode==='custom'?axisLabels()+vector('dipolar_axis',p.dipolar_axis,'n'):'')+
    '<p class="hint">Cartesian direction on the entire grid, including paths.'+
    (p.domains?' It rotates with each domain.':'')+
    notes+'</p></div>';
}
function solver_panel(p) {
  if (Backends.selected==='sunny') return '<section class="block" id="solver-settings">'+
    '<div class="row"><h2>Solver settings</h2><span class="muted" id="pin-status">'+pin_status(p.pinning??0)+'</span></div>'+
    '<div class="solver-fields"><label><span>Order pinning '+tex('\\eta')+' ('+Units.energy+')</span>'+
    pin_input(p)+'</label></div>'+
    pin_control(p)+'<p class="hint">Sunny '+Backends.version('sunny',p)+(p.linear?' · Linear':' · One-loop')+' · 1 worker</p></section>';
  if (Backends.active(p)) return block('Solver settings',
    field('Order pinning ('+Units.energy+')',pin_input(p))+
    '<p class="hint">'+Backends.label(Backends.selected)+' '+Backends.version(Backends.selected,p)+' · Direct path · 1 worker'+
      (Backends.selected==='pyspinw'?' · <a href="pyspinw-source.zip" download>Source and licence</a>':'')+'</p>');
  const {available,auto}=worker_settings(model,p);
  const choices=Array.from({length:available},(_,i)=>[String(i+1),i+1]);
  choices.unshift(['0','Auto · up to '+auto]);
  return '<section class="block" id="solver-settings"><div class="row"><h2>Solver settings</h2>'+
    '<span class="muted" id="pin-status">'+pin_status(p.pinning??0)+'</span></div>'+
    '<div class="solver-fields"><label><span>Order pinning '+tex('\\eta')+' ('+Units.energy+')</span>'+
    pin_input(p)+'</label>'+
    '<label><span>Workers</span>'+choose('workers',choices,String(worker_limit),'Workers')+'</label></div>'+pin_control(p)+
    (model.spiral?'':model.dipolar?.enabled?dipolar_limit(p):
      '<div class="field"><span>Symmetry reuse</span>'+switches('reuse',[['off','Off'],['on','On']],p.symmetry_reuse===false?'off':'on')+'</div>')+
    '<p class="hint" id="pin-note"'+(p.pinning?'':' hidden')+'>Pinning shifts the local field along each ordered spin for this calculation. Check low-energy features using smaller pinning.</p></section>';
}
function pin_status(eta) {
  if (!Number.isFinite(eta)||eta<0) return 'Check pinning';
  if (!eta) return 'Pinning off';
  eta=energy_value(eta);
  const value=eta<.001?quantity(decimal(eta).toExponential()).replace(/^1\\times /,''):quantity(decimal(eta));
  return 'Pinning '+with_unit(value,Units.energy);
}
function energy_step({lo,hi,nw}) {
  const step=(hi-lo)/nw;
  return step>0&&Number.isFinite(step)&&Number.isInteger(nw)&&nw>=2?
    with_unit('\\Delta E = '+quantity(decimal(energy_value(step))),Units.energy):'Step —';
}
function energy_panel(p) {
  const input=(path,name,label)=>'<label><span>'+name+'</span>'+
    num(path,p[path],label,false,String)+'</label>';
  const grid='<div class="energy-grid">'+input('lo','Min (incl.)','Lower energy in '+Units.energy+', included')+
    input('hi','Max (excl.)','Upper energy in '+Units.energy+', excluded')+input('nw','Points','Energy points')+
    input('delta','Broadening '+tex('\\delta'),'Broadening in '+Units.energy)+'</div>';
  const title=p.kind==='plane'||powder_integral(p)?'Integration window':'Energy';
  return block(title+' <small>('+Units.energy+')</small>',grid+
    '<p class="hint energy-bound">The upper limit is excluded.</p>',
    '<output class="muted" id="energy-step" aria-live="polite">'+energy_step(p)+'</output>');
}
// A live readout follows incomplete edits without replacing the focused
// field, committing a saved window or triggering a new plot.
function preview_energy() {
  const read=key=>{
    const input=$('panel').querySelector('[data-set="'+key+'"]');
    try {return readNumber(input.value)/input_factor(key);} catch {return NaN;}
  };
  if ($('energy-step')) $('energy-step').innerHTML=energy_step({lo:read('lo'),hi:read('hi'),nw:read('nw')});
  if (!$('pin-status')) return;
  $('pin-status').innerHTML=pin_status(read('pinning'));
  if ($('pin-note')) $('pin-note').hidden=!(read('pinning')>0);
}
// Display π only when it preserves the exact editable coordinate.
function range_number(x) {
  const multiple=x/Math.PI;
  if (multiple&&Number.isSafeInteger(multiple)) {
    const s=(multiple<0?'−':'')+(Math.abs(multiple)===1?'':Math.abs(multiple))+'π';
    if (readNumber(s)===x) return s;
  }
  return String(x);
}
function rangeFields(label,low,high,a,b,display=label) {
  const wide=[a,b].some(x=>range_number(Units.scale(x,input_factor(low))).length>9);
  return field(display,'<span class="inline range-inputs'+(wide?' wide':'')+'">'+
    num(low,a,label+' minimum',false,range_number)+' to '+num(high,b,label+' maximum',false,range_number)+'</span>');
}
function precisionNote(m,p) {
  const L=Model.grid_lengths(m,p);
  if (is_static(p) || p.linear || m.cell.open || Math.min(...L)>4 || m.cell.dimension!==3 || m.sites.length!==4 ||
      p.lo>.01 || p.hi<=0) return '';
  // Custom models have no material identifier. Warn for the matching grid and
  // geometry without assuming that the current couplings are Thompson's.
  try {
    if (p.kind==='path' && !pathSamples(m,p).points.some(q=>q.every((v,i)=>v%L[i]===0))) return '';
  } catch {return '';}
  return '<p class="error">On small grids, Thompson tests found TT precision differences near '+tex('\\Gamma')+' below '+decimal(energy_value(.01))+' '+Units.energy+'. Check this region against a reference before interpreting it.</p>';
}
function samples(m,p) {
  if (!Backends.active(p)||p.kind!=='path') check_grid(m,p);
  if (p.kind==='path') return plural(path_layout(m,p).count,'momentum point');
  check_map(m,p);
  if (p.kind==='plane') return p.plane.n+' × '+p.plane.n+' pixels';
  return p.powder.n+' radii · '+p.powder.angles+' directions';
}
// Keep breaks outside the waypoint array so cell transforms and the
// coordinate editor still see only actual momenta. Edit both as one list.
function path_rows(p) {
  const rows=p.path.map((_,i)=>i);
  for (const i of (p.path_breaks||[]).slice().reverse()) rows.splice(i,0,null);
  return rows;
}
function update_path(rows,focus) {
  const path=[],stops=[];
  for (const row of rows) {
    if (row===null) stops.push(path.length);
    else path.push(plan.path[row]);
  }
  // Follow any unfinished coordinate edits through a move or deletion.
  const indices=rows.filter(i=>i!==null);
  const edits=[...pending].filter(([k])=>/^path\.\d+/.test(k));
  for (const [k] of edits) pending.delete(k);
  for (const [k,entry] of edits) {
    const i=indices.indexOf(Number(k.split('.')[1]));
    if (i<0) continue;
    const rename=s=>s.replace(/^path\.\d+/,'path.'+i);
    entry.fields=Object.fromEntries(Object.entries(entry.fields).map(([name,v])=>[rename(name),v]));
    pending.set(rename(k),entry);
  }
  plan={...plan,path};
  if (stops.length&&path.length) plan.path_breaks=stops;
  else delete plan.path_breaks;
  persist();render();
  if (focus!=null) {
    const handle=$('panel').querySelector('[data-path-row="'+focus+'"] .path-grip');
    handle?.focus({preventScroll:true});
    handle?.scrollIntoView({block:'nearest'});
  }
}
function move_path(from,to) {
  const rows=path_rows(plan);
  if (from===to||to<0||to>=rows.length) return;
  rows.splice(to,0,...rows.splice(from,1));
  update_path(rows,to);
}
function path_controls(row) {
  const name=row===null?'break':'point '+(row+1);
  return '<button class="path-grip" aria-label="Reorder '+name+
    '" title="Drag or use the up and down arrow keys">'+icon('grip')+'</button>';
}
$('panel').addEventListener('keydown',e=>{
  if (!e.target.closest('.path-grip')||!['ArrowUp','ArrowDown'].includes(e.key)) return;
  e.preventDefault();
  const from=+e.target.closest('[data-path-row]').dataset.pathRow;
  move_path(from,from+(e.key==='ArrowUp'?-1:1));
});
$('panel').addEventListener('pointerdown',e=>{
  const grip=e.target.closest('.path-grip');
  if (!grip||e.button||!e.isPrimary) return;
  const row=grip.closest('[data-path-row]'),from=+row.dataset.pathRow;
  const rows=[...row.parentElement.querySelectorAll('[data-path-row]')];
  let to=from;
  grip.setPointerCapture(e.pointerId);
  function clear() {
    rows[to].classList.remove('drop-before','drop-after');
  }
  grip.onpointermove=event=>{
    if (event.pointerId!==e.pointerId) return;
    clear();
    const y=event.clientY;
    to=rows.findIndex(item=>y<item.getBoundingClientRect().bottom);
    if (to<0) to=rows.length-1;
    row.classList.toggle('drag-path',to!==from);
    if (to!==from) {
      rows[to].classList.add(to<from?'drop-before':'drop-after');
      rows[to].scrollIntoView({block:'nearest'});
    }
  };
  grip.onlostpointercapture=grip.onpointerup=grip.onpointercancel=event=>{
    if (event.pointerId!==e.pointerId) return;
    clear();row.classList.remove('drag-path');
    grip.onlostpointercapture=grip.onpointerup=grip.onpointercancel=grip.onpointermove=null;
    if (event.type==='pointerup') move_path(from,to);
  };
});
function append_waypoint(row) {
  if (plan.path.length && plan.path_breaks?.at(-1)!==plan.path.length && norm(sub(plan.path.at(-1).slice(1),row.slice(1)))<1e-10) return;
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
  const exactPath=p.kind==='path'&&p.waypoint_q!=='nearest';
  const coords=exactPath?p.path.map(row=>row.slice(1)):[];
  if (model.spiral&&p.spiral_q!=='nearest') {
    const r=Spiral.law(model,p);
    if (Spiral.sectors(model,p,r).some(row=>row.shift.some(x=>!Number.isInteger(x)))) coords.push(r.turns);
  }
  if (exactPath&&p.domains) {
    try {for (const path of domain_waypoints(model,p)) for (const q of path) coords.push(q);}
    catch {return;}
  }
  // Grid snapping for the spiral is deliberately stricter than waypoint
  // matching. Never propose a grid that the actual worker would reject.
  function compatible(L) {
    const cfg={...p,L};
    if (p.kind==='path') {
      try {path_layout(model,cfg);} catch {return false;}
    }
    return !model.spiral||p.spiral_q==='nearest'||Spiral.sectors(model,cfg).every(row=>row.shift.every(Number.isInteger));
  }
  if (!Array.isArray(p.L)) {
    const L=compatible_length(coords.flat(),p.L,max_grid(model,p));
    if (L&&L!==p.L&&compatible(L)) return L;
    return;
  }
  const L=p.L.slice();
  for (const i of Model.periodic_axes(model.cell)) {
    const fit=compatible_length(coords.map(q=>q[i]),L[i],max_grid(model,{...p,L},i));
    if (!fit) return;
    L[i]=fit;
  }
  if (L.some((n,i)=>n!==p.L[i])&&compatible(L)) return L;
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
function solver_count(n,requested=n,estimate=false) {
  if (requested>n) return requested.toLocaleString()+' grid points → '+(estimate?'≈ ':'')+
    n.toLocaleString()+(n===1?' solve':' solves');
  return n.toLocaleString()+(n===1?' solver point':' solver points');
}
function preview_count(summary,p) {
  return solver_count(summary.projected??summary.solves,summary.solves,!!p.self_consistent);
}
function grid_note(m,p,details='') {
  if (Backends.active(p)&&!p.linear) return '<p class="hint">Sunny shifts the internal grid by half a step.'+
    (grid_count(m,p)>4096?' Large grids can take minutes. Try a smaller grid first.':'')+'</p>';
  if (Backends.active(p)) return p.kind==='path'?
    '<p class="hint">The grid sets the spacing of the path. '+Backends.label(Backends.selected)+' solves only the requested momenta and their opposites.</p>':'';
  const {minimum}=grid_bytes(m,p);
  const probe=p.linear&&!is_static(p)&&!p.temperature&&!p.pinning&&!m.dipolar?.enabled;
  let sampling='';
  try {
    const mib=sampling_bytes(m,p)/2**20;
    sampling='<p>Sampling arrays on the page add about '+decimal(mib)+' MiB per run, shared across workers.</p>';
  } catch {} // The invalid path or raster is already marked in the editor.
  const count=grid_count(m,p);
  return '<details class="grid-note"'+(document.querySelector('.grid-note')?.open?' open':'')+'><summary>'+
    (p.kind==='plane'?'Grid details · ':'')+count.toLocaleString()+
    ' internal '+(count===1?'momentum':'momenta')+' · '+(probe?'Full grid ':'')+Number((minimum/2**20).toPrecision(3))+' MiB/worker</summary>'+details+
    '<p>The full grid and output require at least '+decimal(minimum/2**20)+' MiB per worker.</p>'+
    (probe?'<p>If a zero mode at Γ prevents site averages, Studio checks stability across the grid without storing the full tables, then evaluates the spectrum at the requested momenta.</p>':'')+
    '<p>Grid lengths divide the corresponding primitive reciprocal axes into equal steps. Their product is the number of internal momenta.</p>'+
    '<p>Each worker also needs temporary arrays. Their size depends on the bands, observable and temperature. Check the peak heap size in Results.</p>'+
    '<p>Each worker can grow within the 4 GiB wasm32 address space. Available memory may be lower. Fewer workers reduce total memory use.</p>'+sampling+
    (p.kind==='path'?'<p>Each length must be divisible by the waypoint denominators in the current periodic cell, whichever input coordinates you use.</p>':
      p.kind==='plane'&&p.plane.sampling==='cells'?
      '<p>Each cell uses the nearest grid point for phases, projection and any form factor. Nonperiodic directions stay continuous.</p>':
      '<p>Each grid point includes its own basis phases before interpolation. Neutron projection and form factors use the requested '+tex(bold('Q'))+'. Increase '+tex('L')+' to check convergence.</p>')+'</details>';
}
function plane_panel(p,summary) {
  const a=p.plane,cart=a.basis==='cartesian',cells=a.sampling==='cells';
  const frame=Plane.frame(model,a.basis);
  const slab=model.cell.open&&Model.periodic_axes(model.cell).length===2;
  const axes=cart?['XY','XZ','YZ']:['HK','HL','KL'];
  const unit=cart?Units.inverse:'r.l.u.',separate=a.min2!==undefined;
  const bounds=(key,suffix='')=>rangeFields(key+' ('+unit+')','plane.min'+suffix,'plane.max'+suffix,
    a['min'+suffix],a['max'+suffix],tex(key)+' ('+(cart?reciprocal_unit():unit)+')');
  const presets=axes.map((name,i)=>btn('plane_axes:'+i,tex(name),'small','title="Set unit directions along '+name+' and keep the origin"')).join('');
  let counts='',details='';
  if (summary) {
    const {exact,total,solves,match}=summary;
    counts='<div class="plane-stats"><div class="row"><b>'+(solves===undefined?'Count solver points on run':preview_count(summary,p))+'</b><span>'+total.toLocaleString()+' pixels</span></div>'+
      (match&&match!==a.n?btn('plane_match:'+match,'Match grid · '+match,'small','title="Use the finest uniform spacing with every pixel on the grid"'):'')+'</div>';
    if (exact!==undefined) details='<p>'+exact.toLocaleString()+' on grid · '+(total-exact).toLocaleString()+(cells?' nearest':' interpolated')+'</p>';
  }
  if (Model.periodic_axes(model.cell).length) details+='<p>Grid spacing in the current cell is '+
    tex(periodic_lengths(model,p).map(n=>'1/'+n).join('\\times '))+
    ' r.l.u. More pixels '+(cells?'trace cell boundaries more finely.':'sample the same interpolated response.')+'</p>';
  return block('Plane coordinates',
    momentum_switch('plane_basis',model,frame)+
    '<div class="row"><span>'+tex('\\mathbf{Q} = \\mathbf{O} + H\\,\\mathbf{u} + K\\,\\mathbf{v}')+'</span><div class="inline">'+presets+'</div></div>'+
    axisLabels(momentum_headers(frame,'Q'))+['origin','u','v'].map((k,i)=>vector('plane.'+k,a[k],['O','u','v'][i])).join('')+
    '<div class="row"><span>Ranges</span>'+switches('plane_ranges',[['linked','Linked'],['separate','Separate']],separate?'separate':'linked')+'</div>'+
    (separate?bounds('H')+bounds('K','2'):bounds('H,K')),
    slab?btn('plane_axes:slab','Slab plane','small','title="Centre the cut on Γ in the plane of the two periodic translations"'):'')+
    block('Sampling',switches('plane_sampling',[['cells','Grid cells'],['linear','Linear interpolation']],a.sampling)+
    grid_controls(model,p)+SpiralUI.grid(p)+
    field('Pixels per axis',num('plane.n',a.n,'Pixels per axis'))+counts+grid_note(model,p,details));
}
function measurePanel(summary,domain_error) {
  const p=plan;
  let html=block('Measurement',measurement_settings(p,domain_error))+(is_static(p)?'':energy_panel(p))+solver_panel(p);
  if (p.kind==='path') {
    const frame=Coordinates.reciprocal(model,p.path_basis,true),{axes}=frame;
    const cols=momentum_headers(frame,'Q');
    const layout=' style="--coords:'+axes.length+'"';
    const rows=path_rows(p).map((i,index)=>{
      const start='<div class="path-row" data-path-row="'+index+'"'+layout+'>'+path_controls(i);
      if (i===null) return start+'<span class="path-break">Break</span>'+
        tool('remove_break:'+index,'trash','Remove break at row '+(index+1))+'</div>';
      const [name,...point]=p.path[i],shown=frame.show(point);
      return start+textBox('path.'+i+'.0',name,'Label '+(i+1))+
        axes.map(j=>num('path.'+i+'.'+(j+1),shown[j],'Point '+(i+1)+' '+cols[j])).join('')+
        tool('remove:'+i,'trash','Remove waypoint '+(i+1)+(name?' · '+name:''))+'</div>';
    }).join('');
    const markers=zone_geometry?.points.map(({row},i)=>btn('zone_point:'+i,math_name(row[0]),'',
      'title="'+esc(coord(axes.map(j=>frame.show(row.slice(1))[j])))+'" aria-label="Append '+esc(row[0])+'"')).join('');
    const L=suggested_grid(p);
    html+=block('Waypoints <small>('+momentum_units(frame)+')</small>',momentum_switch('path_basis',model,frame)+
      (markers?'<div class="zone-points">'+markers+'</div>':'')+
      (rows?'<div class="path-row muted"'+layout+'><span></span><span>Label</span>'+axes.map(i=>'<span>'+tex(component(cols[i]))+'</span>').join('')+'</div>'+rows:
        '<p class="hint">Click points in the Brillouin zone or enter coordinates below.</p>')+
      '<div class="row path-actions">'+plus('waypoint','Add point')+
      btn('add_break',icon('plus')+'Add break','action',p.path.length&&p.path_breaks?.at(-1)!==p.path.length?'':'disabled')+
      '</div>'+
      grid_controls(model,p)+SpiralUI.grid(p)+
      (L?btn('fit_grid','Use compatible grid '+grid_label(model,L),'small'):'')+grid_note(model,p),
      '<div class="inline">'+(model.cell.open&&axes.length===2?
        btn('slab_path','Zone path','small','title="Use the 2D zone of the periodic slab"'):'')+
      btn('clear_path','Clear all','small',rows?'':'disabled')+'</div>');
  }
  if (p.kind==='plane') html+=plane_panel(p,summary);
  if (p.kind==='powder') {
    const a=p.powder;
    html+=block('Radial sampling',rangeFields('|Q| ('+Units.inverse+')','powder.min','powder.max',a.min,a.max,tex(magnitude)+' ('+reciprocal_unit()+')')+
      field('Radial points',num('powder.n',a.n,'Radial points'))+
      field('Directions per point',num('powder.angles',a.angles,'Directions per point'))+
      '<p class="hint">Equal weights over a Fibonacci sphere. Increase the direction count to check convergence.</p>');
  }
  if (p.kind==='powder') html+=grid_controls(model,p)+SpiralUI.grid(p)+grid_note(model,p);
  return html+precisionNote(model,p);
}

// Result channels are immutable. Keep only the scalar across redraws, without
// retaining the sorted copy or keeping a closed comparison alive.
const plane_maxima=new WeakMap();
function plane_maximum(a,b,signed) {
  const first=a.channels[contribution],second=b?.channels[contribution];
  let cache=plane_maxima.get(first);
  if (!cache) plane_maxima.set(first,cache=new WeakMap());
  const key=second??first;
  let entry=cache.get(key);
  if (entry?.signed!==signed) {
    entry={signed,high:plane_colour_max(first,signed,second)};
    cache.set(key,entry);
  }
  return entry.high;
}
function current_limits(data=result) {
  const custom=limits[scale_key(data)];
  if (custom) return custom;
  const shared=Comparison.active&&scale_units(result.plan)===scale_units(Comparison.data.plan);
  const a=shared?result:data,b=shared?Comparison.data:null,signed=signed_scale();
  const high=a.plan.kind==='plane'?plane_maximum(a,b,signed):
    Math.max(spectrum_maximum(a,signed),b?spectrum_maximum(b,signed):0)||1;
  const low=signed?-high:logarithmic?Number((high*1e-4).toPrecision(3)):0;
  return [low,high];
}
function spectrum_maximum({plan:p,x,channels},signed) {
  const bin=v=>(v-p.lo)*p.nw/(p.hi-p.lo);
  const first=Math.max(0,Math.floor(bin(energy_limits[0])));
  const end=Math.min(p.nw,Math.ceil(bin(energy_limits[1])));
  return end<=first?0:colour_limits(channels[contribution],x.length,signed,first,end)[1];
}
function intensity_controls() {
  const signed=signed_scale();
  const hint=result.plan.kind==='plane'?
    'Rescale from the 90th percentile of all '+(signed?'absolute ':'')+'pixel values':
    'Rescale from the 60th percentile of column peaks';
  return '<div class="inline colour-tools">'+choose('palette',palette_options,signed?signed_palette:palette,'Colour scale')+
    '<div title="'+(signed?'Symmetric logarithmic scale for signed intensity':'Intensity scale')+'">'+
    switches('colour_scale',[['linear','Linear'],['log','Log']],logarithmic?'log':'linear')+'</div>'+
    btn('auto_colour',icon('check')+'Auto','','title="'+hint+'" aria-pressed="'+(!limits[scale_key()]&&(!Comparison.active||!limits[scale_key(Comparison.data)]))+'"')+'</div>';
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
  if (Comparison.active) axis_fields('-b','b_',range?current_limits(Comparison.data):null);
}
function axis_fields(suffix,prefix,range) {
  const axis=$('axis-window'+suffix),colour=$('colour-window'+suffix);
  axis.hidden=workspace!=='results'||!result||result.plan.kind==='plane'||line_result(result.plan);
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
  if (e.target.dataset.set==='path_view') return;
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

// A display choice in Results belongs to that pane only. Keep the saved
// calculation and its original coordinates available to Edit and History.
const path_views=new WeakMap();
function result_frame(data) {
  if (!path_views.has(data))
    path_views.set(data,Coordinates.reciprocal(data.model,data.plan.path_basis,true));
  return path_views.get(data);
}
function path_coordinates(data,label='') {
  const frame=result_frame(data),m=data.model;
  const items=[['primitive',frame.current+' hkl']];
  if (m.symmetry) items.push(['conventional','Conventional HKL']);
  items.push(['cartesian','Cartesian ('+Units.inverse+')']);
  return choose(label==='B'?'b_path_view':'path_view',items,frame.basis,'Path coordinates'+(label?' '+label:''));
}
document.addEventListener('change',e=>{
  const key=e.target.dataset.set;
  if (key!=='path_view'&&key!=='b_path_view') return;
  const data=key==='b_path_view'?Comparison.data:result;
  path_views.set(data,Coordinates.reciprocal(data.model,e.target.value,true));
  render();
});

function edited_plan(values) {
  const next=clone(plan),fields=Object.keys(values);
  const match=/^path\.(\d+)\.[123]$/.exec(fields[0]);
  if (match) {
    const row=next.path[+match[1]];
    const frame=Coordinates.reciprocal(model,next.path_basis,true);
    const h=edit_momentum(frame,row.slice(1),values,1);
    ensure(!h.some((v,i)=>model.cell.open?.[i] && v!==0),
      'The wave vector must lie in the periodic subspace. Edit the full row or press Escape to undo.');
    row.splice(1,3,...h);
    return validatePlan(next,model.cell.dimension);
  }
  for (const [key,v] of Object.entries(values))
    setValue(next,key,v);
  return validatePlan(next,model.cell.dimension);
}
function calculationInput(path,value,values={[path]:value}) {
  if (path==='path_view'||path==='b_path_view') return;
  if (workspace==='results'&&path==='part') return calculationAction('channel',value);
  if (workspace==='results') {
    const data=path.startsWith('b_')?Comparison.data:result;
    if (/^b_[yc]_/.test(path)) {
      path=path.slice(2);
      values=Object.fromEntries(Object.entries(values).map(([k,v])=>[k.slice(2),v]));
    }
    if (path==='palette') {
      if (signed_scale()) signed_palette=value;
      else palette=value;
    }
    if (path==='y_min'||path==='y_max') {
      const [a,b]=energy_limits;
      const lo=values.y_min??a,hi=values.y_max??b;
      const p=result.plan;
      const [start,end]=full_window();
      ensure(lo>=start && hi<=end && hi>lo && [p,Comparison.data?.plan].some(v=>v&&hi>v.lo&&lo<v.hi),
        'Choose increasing limits within '+energy_value(start)+' to '+energy_value(end)+' '+Units.energy+' that overlap the calculated range.');
      energy_limits=[lo,hi];
    }
    if (path==='c_min'||path==='c_max') {
      const [lo,hi]=current_limits(data),a=values.c_min??lo,b=values.c_max??hi;
      ensure(b>a && Number.isFinite(b-a),'Choose increasing colour limits.');
      ensure(!logarithmic||signed_scale()||a>0,'The logarithmic scale needs a positive minimum.');
      limits[scale_key(data)]=[a,b];
    }
    if (path==='cut_min'||path==='cut_max') {
      Cut.set_limit(values);
    }
    if (path==='b_cut_min'||path==='b_cut_max') {
      Comparison.other.set_limit({cut_min:values.b_cut_min,cut_max:values.b_cut_max});
    }
    render();return;
  }
  if (path==='resummation') {
    ensure(['dyson','vertex_product','mori','mori_angular'].includes(value),'Choose a resummation.');
    plan=edited_plan({vertex_product:value==='vertex_product'||undefined,
      resummation:value==='vertex_product'||value==='dyson'?undefined:value});
    persist();return render();
  }
  if (path==='observable') {
    plan=validatePlan(static_plan(plan,value),model.cell.dimension);
    persist();return render();
  }
  if (path==='dipolar_direction') {
    pending.delete('dipolar_axis');
    const axis=plan.dipolar_axis??Model.identity['xyz'.indexOf(plan.dipolar_direction??'x')];
    plan=edited_plan({dipolar_direction:value,dipolar_axis:axis.slice()});
    persist();return render();
  }
  if (path==='domain_mode') return set_domains(value);
  if (path==='workers') {
    worker_limit=Number(value);
    try {localStorage.setItem(storage+'.workers',value);} catch {}
    return render();
  }
  plan=edited_plan(values);persist();render();
}

function calculationAction(act,key) {
  switch (act) {
    case 'edit_ion':
      tab='sites';
      window.addEventListener('hashchange',()=>{
        if (workspace!=='model') return;
        StudioSheet.reveal();
        const ion=$('panel').querySelector('[data-set=ion]');
        ion.focus({preventScroll:true});
        ion.scrollIntoView({block:'center'});
      },{once:true});
      location.hash='model';return;
    case 'energy': {
      StudioSheet.reveal();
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
    case 'powder_output':return calculationInput('powder_integrated',key==='integral');
    case 'spiralSingle':return set_domains('single');
    case 'spiralPolicy':return calculationInput('spiral_q',key);
    case 'waypointPolicy':return calculationInput('waypoint_q',key);
    case 'reuse':return calculationInput('symmetry_reuse',key==='on');
    case 'bragg':return calculationInput('include_bragg',key==='on');
    case 'moment_form':return calculationInput('symmetrized',key==='symmetrized');
    case 'operators':return calculationInput('moments',key==='moments');
    case 'sc':return QuarticUI.select(key);
    case 'sc_csv':return QuarticUI.csv();
    case 'backend':return Backends.select(key);
    case 'theory':
      if (plan.linear!==(key==='linear')) Backends.reset();
      if (key==='linear'&&(plan.self_consistent||plan.vertex_product||plan.resume_vertex_product||
          Model.mori(plan)||plan.resume_resummation||plan.resume_quartic)) return QuarticUI.disable(true);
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
    case 'plane_ranges':return calculationInput('plane',Plane.ranges(plan.plane,key==='separate'));
    case 'plane_sampling':return calculationInput('plane.sampling',key);
    case 'plane_match':return calculationInput('plane.n',Number(key));
    case 'plane_view':plane_view=key;return render();
    case 'colour_scale':logarithmic=key==='log';return render();
    case 'auto_colour':
      delete limits[scale_key()];
      if (Comparison.active) delete limits[scale_key(Comparison.data)];
      return render();
    case 'fit_cut':return (key==='b'?Comparison.other:Cut).fit();
    case 'reset_cut':return (key==='b'?Comparison.other:Cut).auto();
    case 'path_basis':
      return calculationInput('path_basis',key);
    case 'clear_path':return update_path([]);
    case 'slab_path': {
      const path=slab_path(model.cell,plan);
      for (const key of pending.keys()) if (key.startsWith('path.')) pending.delete(key);
      return calculationInput('path',path,{path,path_breaks:[]});
    }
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
    case 'add_break':return update_path([...path_rows(plan),null],path_rows(plan).length);
    case 'remove_break':case 'remove': {
      const rows=path_rows(plan);
      rows.splice(act==='remove'?rows.indexOf(+key):+key,1);
      return update_path(rows);
    }
    case 'set_pinning':return set_pinning();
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
      const next=readProject(JSON.stringify({version:project_version(result.model,result.plan),model:result.model,plan:result.plan}));
      replace(next.model,true,next.plan);return;
    }
    case 'run_sunny':{const data=key==='b'?Comparison.data:result;return Backends.save(data.model,data.plan);}
    case 'run_python': {
      const data=key==='b'?Comparison.data:result;
      return save_python(data.model,data.plan,data.build??null,data);
    }
    case 'run_inputs':return download(slug(result.model.name)+mori_suffix(result.plan)+(result.backend?'-'+result.backend:'')+'.json',
      JSON.stringify({version:project_version(result.model,result.plan),model:result.model,plan:result.plan,backend:result.backend,displayUnits:Units.snapshot()},null,2),'application/json');
    case 'csv':return saveCSV(key==='b'?Comparison.data:result);
    case 'site_csv':return save_sites();
    case 'image':return PlotExport.open();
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
function track_ewald(job) {
  if (!job.model.dipolar?.enabled) return;
  job.ewald={done:0,total:0};
  job.on_ewald=(done,total)=>{
    if (job.cancelled||running!==job) return;
    job.ewald=done<total?{done,total}:null;
    show_progress(job);
  };
}
function show_progress(job) {
  const bar=$('progress');
  if (!bar) return;
  if (job.ewald) {
    const {done,total}=job.ewald;
    $('progress-label').textContent=total?'Ewald sums · '+done.toLocaleString()+' / '+total.toLocaleString():'Precomputing Ewald sums…';
    if (total) {bar.max=total;bar.value=done;}
    else bar.removeAttribute('value');
    $('percent').textContent=total?Math.floor(100*done/total)+'%':'';
    $('eta').textContent='';
    return;
  }
  if (!job.total||!job.done) {
    bar.removeAttribute('value');
    $('percent').textContent=$('eta').textContent='';
  }
  if (job.scan) {
    $('progress-label').textContent='Checking harmonic grid…';
    return;
  }
  if (QuarticUI.progress(job)) return;
  if (!job.total) {
    $('progress-label').textContent='Preparing calculation…';
    return;
  }
  bar.max=job.total;bar.value=job.done;
  const percent=100*job.done/job.total;
  $('percent').textContent=(percent>0&&percent<1?'<1':Math.floor(percent))+'%';
  $('eta').textContent=job.remaining>0?' · '+remaining_time(job.remaining)+' left':'';
  if (job.bragg&&job.done<=job.bragg) {
    $('progress-label').textContent='Bragg sum · '+job.done.toLocaleString()+' / '+job.bragg.toLocaleString();
    return;
  }
  const total=job.total-job.bragg,done=job.done-job.bragg;
  const unit=job.requested>total?'solves · '+job.requested.toLocaleString()+' grid points':'solver points';
  $('progress-label').textContent=done.toLocaleString()+' / '+total.toLocaleString()+' '+unit;
}
async function run() {
  if (running||pending.size) return guard_inputs();
  ensure(model.sites.length,'Add a basis site before running.');
  const job={model:clone(model),plan:clone(Backends.effective_plan(plan)),worker_limit,cancelled:false,backend:Backends.active(plan)?Backends.selected:null};
  // Record the effective solver, even for a plan with no explicit choice.
  if (job.plan.self_consistent) Object.assign(job.plan,quartic_options(job.plan));
  job.source_plan=plan;job.source_model=model;
  pin_report=null;
  if (!job.backend) {
    track_ewald(job);
    QuarticUI.attach(job);
  }
  running=job;render();
  let last=performance.now();
  async function progress(n,total,bragg=0) {
    // Exclude each worker's first point (setup), then wait for a full
    // round of completions before showing an initial throughput estimate.
    const now=performance.now(),workers=job.worker_count;
    if (bragg!==job.bragg) {
      job.bragg=bragg;job.first_at=undefined;job.remaining=undefined;
    }
    if (n>=workers&&job.first_at===undefined) {job.first_at=now;job.first_done=n;}
    if (n>=2*workers&&n>job.first_done) job.remaining=(now-job.first_at)*(total-n)/(n-job.first_done);
    if ((total && (job.total!==total || n===total || n===2*workers)) || now-last>32) {
      job.done=n;job.total=total;show_progress(job);
      await new Promise(resolve=>setTimeout(resolve,0));
      last=performance.now();
    }
    if (job.cancelled) throw Error('Calculation stopped.');
  }
  try {
    await new Promise(resolve=>requestAnimationFrame(()=>setTimeout(resolve,0)));
    if (job.cancelled) throw Error('Calculation stopped.');
    const data=await (job.backend?Backends.run:spectrumRun)(job.model,job.plan,job,progress);
    if (job.cancelled) throw Error('Calculation stopped.');
    const snapshot={model:job.model,plan:job.plan,displayUnits:Units.snapshot(),...data,build:globalThis.swim_build};
    const total=data.channels[0];
    let peak=0,lowest=0;
    for (const v of total) {
      if (v>peak) peak=v;
      if (v<lowest) lowest=v;
    }
    peak=Math.max(peak,-lowest);
    if (!off_diagonal(job.plan)&&lowest < -1e-8*peak) snapshot.negative=lowest;
    show_result(snapshot);
    RunHistory.save(snapshot);
    running=null;
    if (workspace==='calculation') location.hash='results';
    else render();
  } catch(e) {
    const unstable=/negative stiffness|unstable harmonic/i.test(e.message);
    const pin_error=!job.backend&&!job.cancelled&&workspace==='calculation'&&model===job.source_model&&plan===job.source_plan&&
      (unstable||/zero mode/i.test(e.message));
    if (pin_error) pin_report={model,plan,unstable,error:unstable?
      e.message.replace('Check order, fields and pinning.','Check the magnetic order and applied fields.'):e.message};
    const reported=!job.backend&&!pin_error&&QuarticUI.failure(job,e);
    running=null;render();
    if (pin_error) return show_pinning();
    if (reported) $('quartic-tools')?.scrollIntoView({block:'nearest'});
    if (job.cancelled||reported) return;
    if (Model.mori(job.plan)&&/not stationary|requires a stationary classical order/i.test(e.message)) {
      const reason=e.message.startsWith('Mori')?e.message:'Mori requires a stationary classical order.';
      return message(reason+' Use Quartic for a corrected order, or select Classical in Model → Magnetic order and use Find minimum.');
    }
    message(/supplied order is not stationary/.test(e.message)?
      e.message+' Select Classical in Model → Magnetic order and use Find minimum, or use Swim → Nonlinear → Quartic for a corrected order.':e);
  }
}
function show_result(snapshot) {
  Comparison.end();
  if (workspace==='results') pending.clear();
  result=snapshot;contribution=0;limits={};logarithmic=false;
  plane_view=snapshot?.plan.plane?.basis==='conventional'&&snapshot.model.symmetry?'conventional':'cartesian';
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
// Reuse the same controls across the editor, full-width results and comparison.
function results_layout(data) {
  const stage=$('stage'),main=stage.parentElement,cut=$('cut-panel'),aside=$('panel').parentElement;
  const plane=!!data&&!Comparison.active&&data.plan.kind==='plane';
  const path=!!data&&!plane;
  main.classList.toggle('curve-results',path&&!Comparison.active&&line_result(data.plan));
  main.classList.toggle('empty-results',workspace==='results'&&!data);
  $('waypoints').hidden=!data?.ticks;
  $('cut-title').hidden=!data?.ticks;
  $('run-header').hidden=!data;
  hide_waypoint();
  if (!data?.ticks) $('waypoints').replaceChildren();
  if (main.classList.contains('path-results')===path && main.classList.contains('plane-results')===plane) return;
  const body=$('plane-body');
  if (body) {
    stage.insertBefore($('plot'),body);
    main.append(aside);
    body.remove();
  }
  if (main.classList.contains('path-results')) stage.insertBefore(cut,$('visibility'));
  main.classList.toggle('path-results',path);
  main.classList.toggle('plane-results',plane);
  if (path) main.insertBefore(cut,aside);
  if (plane) {
    const wrapper=document.createElement('div');
    wrapper.id='plane-body';
    stage.insertBefore(wrapper,$('plot'));
    wrapper.append($('plot'),aside);
  }
  if (data) $('run-header').append($('foot'));
  else {
    aside.append($('foot'));
    $('run-info').replaceChildren();
    $('run-alerts').hidden=true;
    $('run-alerts').replaceChildren();
  }
}
function plane_coordinates(plane) {
  const cart=plane_view==='cartesian';
  const axes=momentum_headers(plane,'Q');
  const rows=['origin','u','v'].map((key,i)=>'<tr><th scope="row">'+tex(bold('Ouv'[i]))+'</th>'+
    plane[key].map(x=>'<td>'+tex(quantity(fmt(cart&&key==='origin'?q_value(x):x)))+'</td>').join('')+'</tr>').join('');
  return block('Coordinates <small>('+(cart?reciprocal_unit():'r.l.u.')+')</small>',
    '<div class="averages"><table aria-label="Plane coordinates"><thead><tr class="site-head"><th></th>'+
    axes.map(k=>'<th scope="col">'+tex(component(k))+'</th>').join('')+'</tr></thead><tbody>'+rows+'</tbody></table></div>',
    '<span class="muted">'+(plane.sampling==='cells'?'Grid cells':'Linear interpolation')+'</span>');
}
function energy_window(p) {
  return with_unit('['+quantity(energy_value(p.lo))+',\\,'+quantity(energy_value(p.hi))+')',Units.energy);
}
function export_menu(data,second) {
  const kind=data.plan.kind==='plane'?'Plane':line_result(data.plan)?'Curve':'Spectrum';
  const item=(key,title,format)=>btn(key,title+'<small>'+format+'</small>');
  let html='<div class="file-source">'+(second?'Comparison':'From this run')+'</div>'+
    item('image','Export plot…','PDF, PNG');
  for (const label of second?['A','B']:['']) {
    const key=label==='B'?':b':'',prefix=label?label+' · ':'';
    html+=item('csv'+key,prefix+kind+' data','CSV');
    if (!second&&data.residuals) html+=item('sc_csv','Convergence','CSV');
    if ((label==='B'?second:data).backend==='sunny') {
      if (Backends.unlocked) html+=item('run_sunny'+key,prefix+'Sunny script','.jl');
    } else if (!(label==='B'?second:data).backend) html+=item('run_python'+key,prefix+'Python script','PY');
  }
  return html+(second?'':item('run_inputs','Model and plan','JSON'));
}
function showCalculation() {
  const planning=workspace==='calculation';
  const tabs=$('tabs'),panel=$('panel'),foot=$('foot');
  $('plot-tools').classList.toggle('result-tools',!planning && !!result);
  $('plot-tools').classList.toggle('plane-tools',!planning && result?.plan.kind==='plane');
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
    $('formula').innerHTML=math_title(model.name,model);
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
        summary=plane_sampling(model,plan,innerWidth*innerHeight,true);
        if (summary.solves!==undefined) $('counts').textContent+=' · '+preview_count(summary,plan);
      }
      active_factor(plan,model);
      ensure(model.sites.length,'Add a site to the model first.');
    } catch (e) {problem=e;$('counts').textContent='Check inputs';}
    if (model.spiral) {
      try {Spiral.prepare(model,plan);}
      catch {problem=problem||true;$('counts').textContent='Check spiral pitch';}
    }
    plane_ready=!!summary;
    patch(panel,measurePanel(summary,domain_error));
    if (problem?.fields) {
      // Grid errors refer to primitive components. Other systems mix them.
      const frame=plan.kind==='path'&&Coordinates.reciprocal(model,plan.path_basis,true);
      const fields=problem.fields.flatMap(key=>frame&&frame.basis!=='primitive'&&key.startsWith('path.')?
        frame.axes.map(j=>key.slice(0,-1)+(j+1)):[key]);
      field_error([...new Set(fields)],problem);
    }
    else if (problem?.message) message(problem);
    // Blurring an input commits it between mousedown and click. Keep the
    // original button alive until the browser delivers that click.
    patch(foot,running?progress_bar():
      btn('back','Back to model')+(is_static(plan)?'':btn('energy','Energy'+icon('down'),'energy-jump','title="Show energy settings"'))+
      btn('run',icon('play')+' Run','primary',problem||Backends.issue(model,plan)?'disabled':''));
    if (running) show_progress(running);
  } else if (!result) {
    $('plot-tools').replaceChildren();
    $('title').textContent='Results';
    $('formula').innerHTML=math_title(model.name,model);
    $('counts').textContent='';
    RunHistory.restore();
    panel.innerHTML=block(RunHistory.loading?'Opening results…':'No results yet',
      RunHistory.loading?'':'<p>Plan a calculation or open a saved run.</p>'+RunHistory.notice());
    foot.innerHTML=RunHistory.button()+btn('plan','Plan calculation '+icon('arrow'),'primary');
  } else {
    const p=result.plan,stat=is_static(p),path=!stat&&p.kind==='path';
    const stale=JSON.stringify([model,{...plan,path_basis:undefined}])!==
      JSON.stringify([result.model,{...p,path_basis:undefined}]);

    const second=Comparison.data;
    const bases=p.kind==='plane'&&momentum_bases(result.model,Plane.frame(result.model,'primitive').current,second?.model);
    if (bases&&!bases.some(([key])=>key===plane_view)) plane_view='cartesian';
    const plane=bases?Plane.convert(result.model,p.plane,plane_view):null;
    const parts=contribution_names.slice(0,Math.min(result.channels.length,second?.channels.length??Infinity));
    const linear=p.linear||second?.plan.linear;
    const choices=parts.flatMap((name,i)=>linear&&i>0&&i<4?[]:[[String(i),name]]);
    const selector=choices.length===1?(plane||stat?'':'<b>'+(second?'Total':'LSWT')+'</b>'):
      stat?choose('part',choices,String(contribution),'Contribution'):
      '<div id="contribution" role="group" aria-label="Scattering contribution">'+
        switches('channel',parts.map((name,i)=>[i,name]),contribution)+'</div>';
    const compare=path&&(p.self_consistent==='quartic'||second?.plan.self_consistent==='quartic');
    const overlay=path?'<div class="inline overlays"><label class="inline overlay-choice" title="Show '+(compare?'self-consistent':'linear')+' spin-wave energies on the spectrum and cut">'+
      '<input type="checkbox" id="show-modes" '+(Cut.overlay?'checked':'')+'>'+(compare?'<span class="dressed-key"></span>'+(second&&!([p,second.plan].every(v=>v.self_consistent))?'Bands':'Dressed bands'):'<span class="linear-key"></span>'+(p.linear?'Bands':'LSWT'))+'</label>'+
      (compare?'<label class="inline overlay-choice" title="Show the original harmonic energies on the spectrum and cut">'+
        '<input type="checkbox" id="show-linear-modes" '+(!result.linear_modes&&!second?.linear_modes?'disabled':Cut.linear?'checked':'')+'>'+
        '<span class="linear-key"></span>Linear spin-wave bands</label>':'')+
      (result.edges||second?.edges?'<label class="inline overlay-choice" title="Shade the region between the lowest and highest two-magnon energies">'+
      '<input type="checkbox" id="show-continuum" aria-label="Two-magnon continuum" '+(Cut.continuum?'checked':'')+'> Continuum</label>':'')+
      (result.onsets||second?.onsets?'<label class="inline overlay-choice" title="Dashed thresholds for individual band pairs" '+(Cut.continuum?'':'hidden')+'>'+
        '<input type="checkbox" id="show-onsets" '+(Cut.onsets?'checked':'')+'> Onsets</label>':'')+'</div>':'';
    const downloadButton='<button id="export-plot" aria-label="Export" popovertarget="exports-menu">'+icon('save')+'<span>Export</span>'+icon('down')+'</button>';
    const basis=plane?switches('plane_view',bases,plane_view):p.kind==='path'&&!second?path_coordinates(result):'';
    patch($('plot-tools'),selector+'<div class="view-tools">'+basis+overlay+'</div>'+
      (line_result(p)?'':intensity_controls())+(second?downloadButton:''));
    chart.setAttribute('aria-label',contribution_names[contribution]+' · '+geometries[p.kind]);
    patch($('exports-menu'),export_menu(result,second));
    if (second) {
      Comparison.layout();
      axis_controls();Cut.setup();requestAnimationFrame(drawPlot);return;
    }
    const temperature=thermal_label(p.temperature);
    const parameters=[samples(result.model,p)];
    if (Model.local_fields(result.model)) parameters.push('Local fields');
    else if (result.model.sites[0]?.field.some(Boolean)) parameters.push(field_label(result.model.sites[0].field));
    const details=[tex('S = '+quantity(fmt(result.model.spin))),grid_label(result.model,p.L)];
    if (result.model.dipolar?.enabled) {
      const d=result.model.dipolar,{approach}=Model.ewald(result.model,p);
      details.push('Ewald cutoff '+d.cutoff,'λ '+(d.manual?'':'auto ')+decimal((d.manual?d.lambda:auto_splitting(result.model))*Units.q)+' '+Units.inverse,
        approach?'Γ limit ['+approach.map(decimal).join(', ')+']':dipole_geometry(result.model));
    }
    if (!p.temperature) details.push(temperature);
    if (p.temperature) {
      parameters.push(temperature);
      if (Units.temp==='K') details.push(with_unit('k_{\\mathrm B}T = '+quantity(decimal(energy_value(p.temperature))),Units.energy));
    }
    if (!stat) {
      parameters.push((plane||powder_integral(p)?'Integrated over ':'')+energy_window(p),
        with_unit('\\delta = '+quantity(energy_value(p.delta)),Units.energy));
      (plane?details:parameters).push(p.nw+' energies');
    }
    if (p.observable==='susceptibility') parameters.push('Response per '+Units.energy);
    if (p.observable==='first_moment') parameters.push(moment_units(p));
    if (result.solves!=null) details.push(result.backend&&p.linear?solver_count(result.solves)+' including opposites':solver_count(result.solves,result.requested_points));
    if (result.rotation) details.push('Spiral · '+titleCase(result.rotation.policy)+' · '+SpiralUI.details(result.rotation,result.model),
      'Normal '+tex(tuple(result.rotation.axis)));
    if (p.kind==='path') details.push('Path waypoints · '+titleCase(p.waypoint_q??'exact'));
    if (result.bragg_reused) details.push('Bragg sum reused');
    if (result.backend) details.push(Backends.label(result.backend)+' '+esc(result.backend_version)+' · Direct');
    details.push(worker_summary(result));
    if (result.build) details.push('Swim '+esc(result.build.version)+
      (result.build.revision?' · '+esc(result.build.revision.slice(0,10)):''));
    if (p.domains) {
      const d=p.domains,kind=d.mode==='symmetry'?'Domain average':d.mode+'-fold '+tex(tuple(d.axis));
      const axes=d.mode==='symmetry'?Domains.axis_labels(result.model,d.rotations):[];
      const equal=d.weights.every(w=>w===d.weights[0]);
      const populations=d.weights.map((w,i)=>(axes[i]?axes[i]+' ':'')+decimal(w)).join(' ∶ ');
      parameters.push(kind+' · '+(equal?plural(d.weights.length,'domain')+' · equal weights':populations));
    }
    const title='<div class="run-name"><h2>'+math_title(result.model.name,result.model)+'</h2><span class="muted">'+
      (p.kind==='powder'?'Powder · ':'')+(result.backend?Backends.method(result.backend,p):QuarticUI.label(p))+' · '+measurement_label(p,result.model)+'</span></div>';
    const meta=items=>'<div class="run-meta">'+items.map(s=>'<span>'+s+'</span>').join('')+'</div>';
    const summary='<div class="run-summary">'+title+'<div class="run-line-info">'+meta(parameters)+
      '<details id="run-details"'+($('run-details')?.open?' open':'')+'><summary>Run details '+icon('down')+'</summary>'+
      meta(details)+SpiralUI.adjustments(result.model,p,result)+'</details></div></div>';
    const warnings=QuarticUI.report(result)+RunHistory.notice()+
      (result.breakdown?.length?'<p class="hint sunny-breakdown">Sunny flags a one-loop breakdown at '+
        plural(result.breakdown.length,'path point')+'. Gray pixels within '+
        with_unit(quantity(energy_value(p.delta)),Units.energy)+' of zero are omitted from the cuts and marked NaN in the CSV.</p>':'')+
      (result.reuse_reason?'<p class="hint">Solved directly. '+esc(result.reuse_reason)+'</p>':'')+(stale?'<p class="hint">This run uses different inputs from the current draft.</p>':'')+precisionNote(result.model,p)+
      (compare&&!result.linear_modes?'<p class="hint">This saved run predates linear band overlays. Run it again to include them.</p>':'')+
      (result.linear_modes?.some(row=>row.some(Number.isNaN))?'<p class="hint">Linear bands are omitted at momenta where the harmonic spectrum is unstable or unavailable.</p>':'')+
      (p.pinning?'<p class="hint">Pinning '+with_unit('\\eta = '+quantity(energy_value(p.pinning)),Units.energy)+' · Check low-energy features against smaller pinning.</p>':'')+
      (result.negative&&p.observable==='first_moment'?'':result.negative&&stat&&!contribution?'<p class="error">Negative response ('+decimal(result.negative*Units.response(p))+'). Check the gap, pinning and size of the corrections.</p>':
      result.negative && !contribution?'<p class="hint">The total intensity reaches '+decimal(result.negative*Units.response(p))+
        '. Negative intensities are unphysical. The cut and CSV retain their signs.</p>':'');
    patch($('run-info'),summary);
    $('run-alerts').hidden=!warnings;
    patch($('run-alerts'),warnings);
    const radial=p.kind==='powder'?block('Radial sampling','<p>'+tex(magnitude+' = '+quantity(q_value(p.powder.min)))+
      ' to '+tex(quantity(q_value(p.powder.max))+'\\,'+inverse_unit())+'</p>', '<span class="muted">'+solver_count(result.solves,result.requested_points)+'</span>'):'';
    patch(panel,site_results(result)+(plane?plane_coordinates(plane):radial));
    patch(foot,RunHistory.button()+downloadButton+
      (stale?btn('load_inputs','Load inputs '+icon('arrow'),'primary','title="Replace the draft with this run’s model and plan. Undo restores your draft."'):
        btn('plan','Edit calculation '+icon('arrow'),'primary')));
  }
  axis_controls();Cut.setup();
  requestAnimationFrame(drawPlot);
}
function save_sites() {
  const {model,expectations,plan:p}=result;
  const rows=['site,S,delta_S,ordered_spin,ordered_fraction,one_real,one_imag,pair_real,pair_imag'+(p.temperature?',kBT_'+Units.eCSV:'')];
  for (const [i,{density,one,pair}] of expectations.entries()) {
    const spin=model.spin-density;
    rows.push(['"'+model.sites[i].name.replaceAll('"','""')+'"',model.spin,density,spin,spin/model.spin,...one,...pair].join(',')+
      (p.temperature?','+p.temperature*Units.e:''));
  }
  download(slug(model.name)+mori_suffix(p)+(p.linear?'-lswt':'')+'-sites.csv',new Blob([rows.join('\n')+'\n'],{type:'text/csv'}));
}
function saveCSV(result) {
  const {x,y,channels,plan:p,points}=result;
  const chunks=[];
  const plane=p.kind==='plane'?Plane.convert(result.model,p.plane,plane_view):null;
  const columns=plane&&Plane.frame(result.model,plane_view).columns;
  const frame=p.kind==='path'?result_frame(result):null;
  const split=frame&&p.path_breaks?.length;
  let segment=1;
  const momenta=frame&&Array.from(points,(q,i)=>{
    if (split&&i&&x[i]===x[i-1]) segment++;
    const v=frame.show(Model.grid_rlu(q,p.L));
    return [...(frame.basis==='cartesian'?v.map(t=>t*Units.q):v),x[i]*Units.q,...(split?[segment]:[])];
  });
  const header=(frame?frame.columns+',distance_A^-1'+(split?',segment':''):plane?columns:'Q_A^-1')+
    (is_static(p)?'':plane||powder_integral(p)?',lo_meV,hi_meV':',energy_meV')+(p.temperature?',kBT_'+Units.eCSV:'')+
    (is_static(p)?','+p.observable+'_'+(p.moments===false?'spin':'moment')+'_'+(p.component??'perpendicular')+
      (p.observable==='first_moment'?(p.symmetrized?'_symmetrized_meV':'_ordered_meV'):
        p.observable==='susceptibility'?'_per_meV':p.include_bragg?'_total':'_connected'):',total')+
    ',TT,LL,TL'+(channels.length===6?',connected,bragg':'')+(result.backend?',backend':'');
  const rows=[header.replaceAll('A^-1',Units.qCSV).replaceAll('_meV','_'+Units.eCSV)];
  const amplitude=Units.response(p);
  function flush() {
    if (rows.length) chunks.push(new Blob([rows.join('\n')+'\n']));
    rows.length=0;
  }
  for (let j=0;j<(y?.length??1);j++) for(let i=0;i<x.length;i++) {
    const index=j*x.length+i;
    const axis=frame?momenta[i]:plane?Plane.point(plane,x[i],y[j]).map(t=>plane_view==='cartesian'?t*Units.q:t):[x[i]*Units.q];
    const energies=is_static(p)?[]:plane||powder_integral(p)?[p.lo*Units.e,p.hi*Units.e]:[y[j]*Units.e];
    rows.push([...axis,...energies,...(p.temperature?[p.temperature*Units.e]:[]),...channels.map(c=>c[index]*amplitude),...(result.backend?[result.backend]:[])].join(','));
    if (rows.length>=4096) flush();
  }
  flush();
  const ion=active_factor(p,result.model)?ion_key(result.model,p)+'-':'';
  download(slug(result.model.name)+mori_suffix(result.plan)+(result.backend?'-'+result.backend:'')+(p.domains?'-domains':'')+(p.linear?'-lswt-':'-')+
    (is_static(p)?p.observable+'-':'')+ion+p.kind+'.csv',new Blob(chunks,{type:'text/csv'}));
}


const chart=$('chart');
new ResizeObserver(drawPlot).observe(chart);
document.fonts.ready.then(drawPlot);
function drawPlot() {
  if (workspace==='model') return;
  const horizontal=workspace==='results'&&Comparison.active&&getComputedStyle($('pair')).display==='grid';
  const share=horizontal?PlotStyle.comparison(result,Comparison.data):null;
  draw_chart(chart,result,Cut,'',share);
  if (Comparison.active) draw_chart($('chart-b'),Comparison.data,Comparison.other,'-b',share);
}
function draw_chart(chart,result,cut,suffix,share) {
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
    ctx.font=plot_font(size);ctx.textBaseline='middle';ctx.textAlign=align;ctx.fillStyle=c;ctx.fillText(scientific(text),x,y);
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
  const skipBar=share?.bar&&!suffix,skipY=share?.axis&&!!suffix;
  $('colour-window'+suffix).hidden=!result.y||skipBar;
  $('axis-window'+suffix).hidden=result.plan.kind==='plane'||line_result(result.plan)||skipY;
  drawData({ctx,w,h,label,line,chart,result,cut,suffix,skipBar,skipY,share});
  if (!line_result(result.plan)) cut.draw();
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
    const range=' = '+q_value(plan.powder.min)+' – '+q_value(plan.powder.max)+' ';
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
// Choose round ticks in the visible unit, then locate them in solver coordinates.
function display_ticks(factor,a,b,n) {
  return axis_ticks(a*factor,b*factor,n).map(t=>t/factor);
}
const map_top=27;
function colour_bar({ctx,w,label,suffix,result,skipBar,share},left,right,top,bottom,scale,signed) {
  const tick=v=>v!==0&&(Math.abs(v)<.01||Math.abs(v)>=1e4)?v.toExponential(1).replace('e+','e'):String(Number(v.toPrecision(3)));
  const bar=Math.round(right)+(w<460?7:15),width=11;
  top=Math.round(top);bottom=Math.round(bottom);
  const height=bottom-top;
  const plot=$('plot'+suffix).style;
  for (const [k,v] of Object.entries({left,bar,top,bottom})) plot.setProperty('--'+k,v+'px');
  if (skipBar) return;
  // One continuous fill avoids seams between rows at fractional display scales.
  const gradient=ctx.createLinearGradient(0,bottom,0,top),stops=active_stops(signed);
  stops.forEach((rgb,i)=>gradient.addColorStop(i/(stops.length-1),'rgb('+rgb.join(',')+')'));
  ctx.fillStyle=gradient;
  ctx.fillRect(bar,top,width,height);
  draw_tex(ctx,map_symbol(result.plan,share),bar+width/2,top-14,share?.both_forms?12:14);
  // Draw the frame and ticks on top of the gradient.
  ctx.strokeStyle='#000';ctx.lineWidth=1;
  ctx.strokeRect(bar+.5,top+.5,width-1,height-1);
  ctx.beginPath();
  const steps=height<120?2:4;
  for (let n=0;n<=steps;n++) {
    const y=top+.5+Math.round((height-1)*n/steps);
    ctx.moveTo(bar+width-.5,y);ctx.lineTo(bar+width+4,y);
    label(tick(scale.tick(1-n/steps)*Units.response(result.plan)),bar+width+8,y,13,'#4b4b4b','left');
  }
  ctx.stroke();
}

// Draw the actual affine image of the sample rectangle in the selected
// coordinates. No interpolation or solver calls are needed to change axes.
function draw_plane(view,planning) {
  const {ctx,w,h,label,line,result}=view;
  const m=planning?model:result.model,p=planning?plan:result.plan;
  const basis=planning?p.plane.basis:plane_view;
  const factor=basis==='cartesian'?Units.q:1;
  const {plane,labels,corners,inverse,aspect}=Plane.axes(m,p.plane,basis);
  const frame=Plane.frame(m,basis);
  const {min,max,min2,max2}=Plane.limits(plane),n=plane.n;
  const [x0,y0]=[0,1].map(k=>Math.min(...corners.map(q=>q[k])));
  const [x1,y1]=[0,1].map(k=>Math.max(...corners.map(q=>q[k])));
  const pad=view.skipY?28:w<460?56:78;
  const room=w-(planning?pad+30:map_margins(view));
  // In the stacked layout reserve only the height this affine map needs.
  if (!planning && !Comparison.active) {
    const height=map_top+62+room*aspect*(y1-y0)/(x1-x0);
    $('plot').style.setProperty('--map-height',Math.ceil(height)+'px');
  }
  const available=h-map_top-62;
  const size=Math.min(room/(x1-x0),available/(aspect*(y1-y0)));
  if (!Number.isFinite(size)||size<=0) return;
  const width=size*(x1-x0),height=size*aspect*(y1-y0);
  const left=pad+(room-width)/2,top=map_top+(available-height)/2;
  const right=left+width,bottom=top+height;
  const X=x=>left+size*(x-x0),Y=y=>bottom-size*aspect*(y-y0);
  const points=corners.map(([x,y])=>[X(x),Y(y)]);
  const [o,a,,b]=points;
  const img=document.createElement('canvas');
  // Keep the original node readout when inspecting an older saved map.
  const sampler=Plane.sampler(m,p,!planning&&!result.cell_ties);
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
    const row=new Array(r),xs=spaced(min,max,r),ys=spaced(min2,max2,r);
    const same=(a,b)=>a&&a.every((x,i)=>x===b[i]);
    const zone_at=zones===null?Plane.nearest_node(Model.reduced_cell(m.cell)):null;
    const lengths=periodic_lengths(m,p);
    const zone_row=[];
    for (let j=0;j<r;j++) for (let i=0;i<r;i++) {
      const q=sampler.grid(xs[i],ys[j]);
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
    const signed=signed_scale(),scale=intensity_scale(...current_limits(result),logarithmic,signed);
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
  for (const v of display_ticks(factor,x0,x1,Math.max(2,Math.min(8,Math.floor(width/65))))) {
    line([X(v),bottom],[X(v),bottom+4],'#333');label(String(Units.scale(v,factor)),X(v),bottom+16,14);
  }
  for (const v of display_ticks(factor,y0,y1,Math.max(2,Math.min(8,Math.floor(height/45))))) {
    line([left-4,Y(v)],[left,Y(v)],'#333');
    if (!view.skipY) label(String(Units.scale(v,factor)),left-8,Y(v),14,'#333','right');
  }
  draw_plane_axis(ctx,labels[0],(left+right)/2,bottom+41,room+36);
  if (!view.skipY) {
    ctx.save();ctx.translate(left-pad+13,(top+bottom)/2);ctx.rotate(-Math.PI/2);
    draw_plane_axis(ctx,labels[1],0,0,h-14);ctx.restore();
  }
  if (planning) return;
  view.chart.probe=(px,py)=>{
    const [s,t]=inverse(x0+(px-left)/size,y0+(bottom-py)/(size*aspect));
    if (s<min||s>max||t<min2||t>max2) return '';
    const index=lookup?lookup((s-min)*(n-1)/(max-min),(t-min2)*(n-1)/(max2-min2)):nearest(result.y,t)*n+nearest(result.x,s);
    const x=result.x[index%n],y=result.y[Math.floor(index/n)];
    const q=Plane.point(plane,x,y),grid=sampler.grid(x,y);
    const unit=basis==='cartesian'?' '+reciprocal_unit():' r.l.u.';
    let note='';
    if (!grid.every(Number.isInteger)) {
      if (sampler.nearest) {
        const node=sampler.nearest(grid);
        const phase=sampler.vector(x,y,node);
        const at=frame.show(m.cell.vectors.map(a=>dot(a,phase)/(2*Math.PI)));
        note='\nGrid '+math_coord(at.map(v=>Math.abs(v)<1e-12?0:Units.scale(v,factor)));
      } else note=' · interpolated';
    }
    return math_coord(q.map(v=>Units.scale(v,factor)),'Q')+unit+note+'\n'+tex(map_tex(p)+' = '+quantity(decimal(result.channels[contribution][index]*Units.response(p))));
  };
}
// Overlay focus and touch targets on the actual canvas ticks. Match by path
// index, since a repeated label can refer to a different reciprocal zone.
function tick_rows(ctx,ticks,X,size) {
  if (!ticks) return {rows:[],centres:[]};
  // Compact a crowded path without moving any of its actual momentum ticks.
  // Leave every tick focusable even if neither row can fit its full label.
  ctx.font=plot_font(size);
  const ends=[-Infinity,-Infinity],centres=[];
  const rows=ticks.map(([name,v],i)=>{
    const bounds=plot_tex.symbols['point:'+name]?.bounds;
    const half=(bounds?bounds[2]*size/1000:ctx.measureText(name).width)/2;
    const side=ticks[i+1]?.[1]===v?-1:ticks[i-1]?.[1]===v?1:0;
    const x=Math.min(ctx.canvas.clientWidth-half-2,Math.max(half+2,X(v)+side*(half+5)));
    centres.push(x);
    const row=ends.findIndex(right=>x-half>=right+5);
    if (row>=0) ends[row]=x+half;
    return row;
  });
  return {rows,centres};
}
function waypoint_labels(centres,bottom,result,suffix,rows) {
  const bar=$('waypoints'+suffix),info=$('waypoint-info'+suffix),ticks=result.ticks;
  const frame=result_frame(result),{axes,label:basis}=frame;
  const rowsUsed=waypoint_grid(result.model,result.plan).effective;
  const at=i=>{
    const q=frame.show(rowsUsed[i].slice(1));
    return axes.map(axis=>frame.basis==='cartesian'?q_value(q[axis]):q[axis]);
  };
  const coords=momentum_headers(frame,'Q');
  const coordinates=axes.map(i=>component(coords[i])).join(',');
  const units=frame.basis==='cartesian'?Units.inverse:'r.l.u.';
  const labels=ticks.map(([name,v],i)=>{
    const x=centres[i],q=at(i);
    const half=Math.max(1,Math.min(20,i?(x-centres[i-1])/2:Infinity,
      i+1<ticks.length?(centres[i+1]-x)/2:Infinity));
    const label=(name||'Point')+' · waypoint '+(i+1)+' · Q = '+coord(q)+' · '+basis+' '+units;
    const dy=rows[i]===1?18:0;
    return '<button aria-label="'+esc(label)+'" data-tick="'+i+'" style="top:'+dy+'px;left:'+x+'px;width:'+2*half+'px"></button>';
  });
  bar.style.top=bottom+'px';
  patch(bar,labels.join(''));
  function show(button) {
    const q=at(+button.dataset.tick);
    const i=+button.dataset.tick;
    info.innerHTML=(rows[i]<0?math_name(ticks[i][0])+' · ':'')+math_coord(q,'Q')+' <span>'+basis+' '+tex('('+coordinates+')')+' · '+momentum_units(frame)+'</span>';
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
  if (bar.contains(document.activeElement)) show(document.activeElement);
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
// The horizontal coordinate is accumulated physical distance along a path
// or the scattering radius for powder. There is no energy axis or cut.
function line_limits(p) {
  let lo=0,hi=0;
  // Share scales only for matching units. Chi and S have different dimensions.
  for (const run of [result,Comparison.data]) {
    if (!run||scale_units(run.plan)!==scale_units(p)) continue;
    for (const v of run.channels[contribution]) {lo=Math.min(lo,v);hi=Math.max(hi,v);}
  }
  const pad=(hi-lo)*.065||1;
  if (lo<0) lo-=pad;
  if (hi>0||!lo) hi+=pad;
  return [lo,hi];
}
function map_symbol(p,share) {
  if (share?.both_forms) return 'both_forms';
  return p.observable==='first_moment'&&p.symmetrized?'symmetrized':is_static(p)?p.observable:'I';
}
function map_tex(p) {
  return {I:'I',equal_time:'S',first_moment:'M_1',symmetrized:'F',susceptibility:'\\chi'}[map_symbol(p)];
}
function moment_units(p) {
  return tex('\\mathrm{'+Units.energy.replace('μ','\\mu ')+'}\\,'+(p.moments===false?'\\mathrm{spin}^2':'\\mu_{\\mathrm B}^2'));
}
function moment_axis(p,share) {
  return map_symbol(p,share)+(p.moments===false?'_spin':'_moment');
}
function draw_line_result({result:data,ctx,w,h,label,line,suffix,skipY,share}) {
  const {x,ticks,channels,plan:p}=data,values=channels[contribution];
  const small=w<480?12:14,size=w>500?16:small;
  ctx.font=plot_font(size);
  const last=ticks?.at(-1)[0]||'';
  const right=w-Math.max(23,6+ctx.measureText(last).width/2);
  const left=w<460?72:94,top=25;
  const X=v=>left+(right-left)*(v-x[0])/(x.at(-1)-x[0]);
  const {rows,centres}=tick_rows(ctx,ticks,X,size),bottom=h-(ticks?(share||rows.includes(1)?54:35):62);
  if (right<=left||bottom<=top) return;
  const [lo,hi]=line_limits(p);
  const Y=v=>bottom-(v-lo)/(hi-lo)*(bottom-top);
  for (const v of display_ticks(Units.response(p),lo,hi,Math.max(2,Math.min(8,Math.floor(h/55))))) {
    line([left,Y(v)],[right,Y(v)],v===0?'#777':'#e6e6e6');
    const val=Units.scale(v,Units.response(p));
    const text=String(val).length>7?val.toExponential(1):String(val);
    if (!skipY) label(text,left-8,Y(v),small,'#333','right');
  }
  const marks=ticks??display_ticks(Units.q,x[0],x.at(-1),w<480?3:6).map(v=>[decimal(q_value(v)),v]);
  for (const [i,[name,v]] of marks.entries()) {
    line([X(v),top],[X(v),bottom],ticks?'#bababa':'#e6e6e6');
    if (rows[i]<0) continue;
    const y=bottom+16+(rows[i]===1?18:0);
    if (ticks?.[i+1]?.[1]===v) line([X(v),top],[X(v),bottom+23],'#444');
    const pos=centres[i]??X(v);
    if (!ticks||!draw_tex(ctx,'point:'+name,pos,y,size)) label(name,pos,y,size);
  }
  ctx.strokeStyle='#222';ctx.lineWidth=1;ctx.strokeRect(left,top,right-left,bottom-top);
  ctx.save();ctx.translate(13,(top+bottom)/2);ctx.rotate(-Math.PI/2);
  if (!skipY) {
    if (is_static(p)) {
      const key=moment_axis(p,share);
      draw_tex(ctx,key,0,0,Math.min(size,1000*(h-6)/plot_symbol(plot_key(key)).bounds[2]));
    } else label('Integrated intensity',0,0,small);
  }
  ctx.restore();
  ctx.save();ctx.beginPath();ctx.rect(left-1,top-1,right-left+2,bottom-top+2);ctx.clip();
  ctx.strokeStyle=ctx.fillStyle='#b62321';ctx.lineWidth=1.9;ctx.lineJoin='round';ctx.beginPath();
  x.forEach((v,i)=>v===x[i-1]?ctx.moveTo(X(v),Y(values[i])):ctx.lineTo(X(v),Y(values[i])));
  ctx.stroke();
  if (x.length*6<right-left) x.forEach((v,i)=>{
    ctx.beginPath();ctx.arc(X(v),Y(values[i]),2.6,0,2*Math.PI);ctx.fill();
  });
  ctx.restore();
  if (ticks) waypoint_labels(centres,bottom,data,suffix,rows);
  else draw_tex(ctx,'powder',(left+right)/2,bottom+42,16);
}

// Reserve equal data widths when one colour bar sits to the right of B.
// Keep both canvases aligned with their headings and linked cuts.
function map_margins({w,share}) {
  const left=w<460?57:78,right=w<460?79:103;
  if (!share?.bar) return left+right;
  return Math.max(left+24,(share.axis?28:left)+right);
}
function drawData(view) {
  const {result,cut,suffix}=view;
  if (line_result(result.plan)) return draw_line_result(view);
  if (result.plan.kind==='plane') return draw_plane(view,false);
  const {ctx,w,h,label,line}=view;
  const {x,y,ticks,plan:p}=result;
  const data=result.channels[contribution];
  const signed=signed_scale();
  const [low,high]=current_limits(result);
  const scale=intensity_scale(low,high,logarithmic,signed);
  const left=view.skipY?28:w<460?57:78,right=left+w-map_margins(view);
  const width=right-left;
  const X=v=>left+width*(v-x[0])/(x.at(-1)-x[0]);
  const small=w<450?12:14,size=ticks&&w>500?16:small;
  const {rows,centres}=tick_rows(ctx,ticks,X,size);
  const top=map_top,bottom=h-(ticks?(view.share||rows.includes(1)?53:35):61);
  const height=bottom-top;
  if (width<5 || height<5) return;
  const [lo,hi]=energy_limits;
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
    const c=img.getContext('2d'),pixels=c.createImageData(img.width,img.height);
    PlotStyle.spectrum(result,data,scale,active_stops(signed),lo,hi,img.width,img.height,pixels.data,4);
    c.putImageData(pixels,0,0);
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(img,left,top,width,height);
    if (hi>p.hi) uncomputed(ctx,left,top,width,Y(p.hi)-top);
    if (lo<p.lo) uncomputed(ctx,left,Y(p.lo),width,bottom-Y(p.lo));
    colour_bar(view,left,right,top,bottom,scale,signed);
  }
  const marks=ticks||spaced(x[0],x.at(-1),w<480?3:5).map(v=>[decimal(q_value(v)),v]);
  for (const [i,[name,v]] of marks.entries()) {
    if (ticks?.[i+1]?.[1]===v) {
      line([X(v),top],[X(v),bottom],'#fff',3);
      line([X(v),top],[X(v),bottom+23],'#444');
    } else if (v>x[0]&&v<x.at(-1)&&ticks?.[i-1]?.[1]!==v) line([X(v),top],[X(v),bottom],'#8888');
    if (rows[i]<0) continue;
    const at=bottom+16+(rows[i]===1?18:0);
    const pos=centres[i]??X(v);
    if (!ticks || !draw_tex(ctx,'point:'+name,pos,at,size)) label(name,pos,at,size);
  }
  const values=display_ticks(Units.e,lo,hi,Math.min(7,Math.max(2,Math.floor(height/44))));
  values.splice(0,values.length,lo,...values.filter(v=>Y(v)-top>23&&bottom-Y(v)>23),hi);
  for (const v of values) {
    line([left-4,Y(v)],[left,Y(v)],'#282828');
    if (!view.skipY) label(String(energy_value(v)),left-8,Y(v),small,'#333','right');
  }
  ctx.strokeStyle='#303030';ctx.lineWidth=1;ctx.strokeRect(left,top,width,height);
  // The frame should not conceal a mode along the zero-energy axis.
  if (result.modes) cut.draw_modes(ctx,X,Y,left,top,width,height,scale,signed);
  if (!ticks) draw_tex(ctx,'powder',(left+right)/2,bottom+42,16);
  ctx.save();ctx.translate(13,(top+bottom)/2);ctx.rotate(-Math.PI/2);
  if (!view.skipY) label('Energy ('+Units.energy+')',0,0,16);
  ctx.restore();
  if (ticks) return waypoint_labels(centres,bottom,result,suffix,rows);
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
      if (best>=0) peak='\nColumn max at '+with_unit(quantity(decimal(energy_value(y[best]))),Units.energy);
    }
    return tex(magnitude+' = '+quantity(decimal(q_value(x[i])))+'\\,'+inverse_unit())+'\n'+with_unit(quantity(decimal(energy_value(y[j]))),Units.energy)+' · '+
      tex('I = '+quantity(decimal(data[j*x.length+i]*Units.response(p))))+peak;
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
