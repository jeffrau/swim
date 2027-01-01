"use strict";
const ion_table=typeof module!=='undefined'?require('./ions.js'):magnetic_ions;
const spiral_tools=typeof module!=='undefined'?require('./spiral.js'):Spiral;
const reuse_tools=typeof module!=='undefined'?require('./momentum-reuse.js'):MomentumReuse;
const domain_tools=()=>typeof module!=='undefined'?require('./domains.js'):Domains;
const members=(m,p)=>domain_tools().resolve(m,p);
const into_domain=(R,q)=>Model.cartesian({vectors:R},q);
const plane_tools=typeof module!=='undefined'?require('./plane.js'):Plane;
// Studio uses meV for energies, including the solver parameter k_B T.
const kb_mev_per_k=0.08617333262145;
const quartic_methods={anderson:'Anderson',broyden:'Broyden',mixing:'Linear mixing'};
const quartic_defaults={mf_iter:1000,mu:0,mixing:.5,mf_tol:1e-8,quartic_solver:'anderson'};
function quartic_options(p) {
  const cfg=Object.fromEntries(Object.entries(quartic_defaults).map(([key,v])=>[key,p[key]===undefined?v:p[key]]));
  if (cfg.quartic_solver==='auto') cfg.quartic_solver=quartic_defaults.quartic_solver;
  return cfg;
}
// Estimate how much independent work the Bragg sum can distribute.
// Cancellation of the total torque does not imply a vanishing cubic vertex.
function cubic_bond(m) {
  const {cross,dot,transpose,unit}=Model;
  const order=m.sites.map(s=>unit(s.order));
  const parallel=(u,v)=>cross(u,v).every(x=>x===0);
  function longitudinal(n,J,t) {
    if (parallel(n,J.map(row=>dot(row,t)))) return true;
    const [[a,b,c],[d,e,f],[g,h,i]]=J;
    // Keep the exact collinear identity for a tilted Heisenberg axis.
    return (n.every((v,k)=>v===t[k])||n.every((v,k)=>v===-t[k]))&&
      a===e&&e===i&&b===-d&&c===-g&&f===-h&&parallel([f,g,b],n);
  }
  for (const {group,link,J,onsite} of Model.interactions(m)) {
    const a=order[link.a],b=order[link.b];
    if (!longitudinal(a,J,b)||!longitudinal(b,transpose(J),a)) return {group,link,onsite};
  }
}
function check_quartic(p) {
  const {ensure}=Model;
  ensure(p.self_consistent===undefined||p.self_consistent===''||p.self_consistent==='quartic',
    'Choose Off or Quartic for self-consistency.');
  ensure(p.vertex_product===undefined||typeof p.vertex_product==='boolean','Invalid vertex product setting.');
  ensure(!p.vertex_product||!p.linear&&!is_static(p),'Vertex product requires an inelastic nonlinear calculation.');
  ensure(p.resummation===undefined||p.resummation==='dyson'||Model.mori(p),'Unknown spectral resummation.');
  if (Model.mori(p)) {
    ensure(!p.linear&&!is_static(p),'Mori requires an inelastic nonlinear calculation.');
    ensure(!p.vertex_product&&!p.resume_vertex_product,'Choose either Mori or Vertex product.');
    ensure(!p.self_consistent||p.corrections==='one_loop','For Mori, use one loop or turn self-consistency off.');
    ensure((p.statistics??'quantum')==='quantum'&&!p.refine_green,'Mori requires quantum statistics without Green function refinement.');
  }
  if (p.resume_resummation!==undefined)
    ensure(is_static(p)&&!p.linear&&!p.resume_vertex_product&&Model.mori({resummation:p.resume_resummation}),
      'Invalid suspended resummation.');
  ensure(p.corrections===undefined||p.corrections==='one_loop'&&p.self_consistent==='quartic',
    'One-loop corrections require a quartic reference.');
  ensure(p.corrections==='one_loop'?['perturbative','iterate'].includes(p.tadpole):p.tadpole===undefined,
    'Choose Quartic or Quartic + tadpole for a one-loop response.');
  ensure(!bare_response(p)||!p.self_consistent||p.corrections==='one_loop',
    (p.observable==='first_moment'?'First moment':'Static susceptibility')+' requires one-loop corrections on a quartic reference.');
  ensure(!p.linear||!p.self_consistent,'Quartic self-consistency requires nonlinear spin waves.');
  const {mu,mixing,mf_iter,mf_tol,quartic_solver}=quartic_options(p);
  ensure(typeof quartic_solver==='string'&&Object.hasOwn(quartic_methods,quartic_solver),'Choose a quartic solver.');
  ensure(Number.isInteger(mf_iter)&&mf_iter>0&&mf_iter<=0x7fffffff,'Use a positive 32-bit iteration count.');
  ensure(Number.isFinite(mu),'Enter a finite initial shift.');
  ensure(Number.isFinite(mixing)&&mixing>0&&mixing<=1,'Mixing must be greater than 0 and at most 1.');
  ensure(Number.isFinite(mf_tol)&&mf_tol>0,'Use a positive convergence tolerance.');
}
function defaultPlan(id,units=1) {
  // One reciprocal period either side of zero for a unit square cell.
  const extent=2*Math.PI/units;
  const path=['fcc','diamond','pyrochlore'].includes(id)?
    [['Γ',0,0,0],['X',.5,0,.5],['L',.5,.5,.5],['Γ',0,0,0]]:
    id==='bcc'?[['Γ',0,0,0],['H',-.5,.5,.5],['N',.5,0,0],['Γ',0,0,0]]:
    id==='hexagonal'?[['Γ',0,0,0],['M',.5,0,0],['K',1/3,1/3,0],['Γ',0,0,0]]:
    ['honeycomb','triangular','kagome'].includes(id)?
    [['Γ',0,0,0],['M',.5,0,0],['K',2/3,1/3,0],['Γ',0,0,0]]:
    ['chain','ladder'].includes(id)?[['Γ',0,0,0],['X',.5,0,0],['Γ',1,0,0]]:
    [['Γ',0,0,0],['X',.5,0,0],['M',.5,.5,0],['Γ',0,0,0]];
  // Leave room above the easy-axis starter bands. A custom Hamiltonian
  // keeps the user's requested range when they change an exchange.
  const hi=({chain:2.5,ladder:4,honeycomb:2.5,kagome:4,diamond:3,cubic:7,bcc:10,fcc:10,hexagonal:8})[id]??5;
  return {kind:'path',mode:'inelastic',linear:false,channel:'neutron',temperature:0,path,
    plane:{basis:'cartesian',sampling:'cells',origin:[0,0,0],u:[1,0,0],v:[0,1,0],min:-extent,max:extent,n:257},
    powder:{min:.1,max:7,n:49,angles:48},lo:0,hi,nw:200,delta:.035,L:id==='honeycomb'?36:['fcc','diamond','pyrochlore','bcc'].includes(id)?8:6};
}

function change_geometry(plan,kind) {
  if (kind===plan.kind) return plan;
  // Keep the last energy window and resolution for each geometry.
  const {lo,hi,nw}=plan;
  const windows={...plan.windows,[plan.kind]:{lo,hi,nw}};
  const next=windows[kind]??windows.path??{lo,hi,nw};
  delete windows[kind];
  return {...plan,kind,windows,lo:next.lo,hi:next.hi,nw:next.nw};
}
// Use the slab's zone markers without changing the requested grid.
// A hexagonal zone has three equivalent edge centres. When thirds are
// absent, connect two adjacent centres instead of crossing other zones.
function slab_path(cell,p) {
  const zone=typeof module!=='undefined'?require('./zone.js'):Zone;
  const axes=Model.periodic_axes(cell),L=Model.grid_lengths({cell},p);
  const rows=zone.geometry({cell}).points.map(point=>point.row);
  const [gamma,...markers]=rows.filter(row=>row[0]!=='K′');
  const fits=row=>axes.every(k=>Math.abs(row[k+1]*L[k]-Math.round(row[k+1]*L[k]))<1e-8);
  if (markers.every(fits)) return [gamma,...markers,[...gamma]];
  const [a,b]=axes;
  if (markers.some(row=>row[0]==='K') && !(L[a]%2||L[b]%2)) {
    const adjacent=['M₂',0,0,0];
    adjacent[b+1]=.5;
    if (Model.dot(cell.vectors[a],cell.vectors[b])>0) adjacent[a+1]=.5;
    return [gamma,markers[0],adjacent,[...gamma]];
  }
  // Odd grids can miss every edge. Use interior samples on the two
  // reciprocal axes and reserve high-symmetry labels for exact matches.
  const stops=axes.filter(i=>L[i]>1).map((i,j)=>{
    const row=['Q'+(j+1),0,0,0];
    row[i+1]=Math.floor(L[i]/2)/L[i];
    return markers.find(m=>m.slice(1).every((x,k)=>Math.abs(x-row[k+1])<1e-9))??row;
  });
  return stops.length?[gamma,...stops,[...gamma]]:[gamma,...markers,[...gamma]];
}
// Remember edited paths and planes for each choice of periodic translations.
// In a strip the path coordinate is q·T/(2π), even in a skew parent.
function boundary_plan(before,after,source) {
  const from=Model.periodic_axes(before),axes=Model.periodic_axes(after);
  if (from.join()===axes.join()) return source;
  let p=Model.clone(source);
  const paths=p.boundary_paths??={};
  if (from.length) {
    paths[from.join()]=p.path;
    if (p.path_breaks?.length) (p.boundary_breaks??={})[from.join()]=p.path_breaks;
    else if (p.boundary_breaks) delete p.boundary_breaks[from.join()];
  }
  delete p.path_breaks;
  if (before.dimension===3 || after.dimension===3) {
    const planes=p.boundary_planes??={};
    planes[from.join()]=p.plane;
    if (planes[axes.join()]) p.plane=planes[axes.join()];
    else if (axes.length===2 && after.open) p.plane=plane_tools.slab(after,p.plane);
    delete planes[axes.join()];
  }
  if (!axes.length) {
    p.path=[];
    if (p.kind==='path') {p=change_geometry(p,'powder');p.cluster_path=true;}
    return p;
  }
  if (p.cluster_path && p.kind==='powder') p=change_geometry(p,'path');
  delete p.cluster_path;
  function point(name,...values) {
    const q=[0,0,0];
    values.forEach((x,i)=>q[axes[i]]=x);
    return [name,...q];
  }
  const lengths=periodic_lengths({cell:after},p);
  const gamma=point('Γ');
  if (paths[axes.join()]) {
    p.path=paths[axes.join()];
    if (p.boundary_breaks?.[axes.join()]) p.path_breaks=p.boundary_breaks[axes.join()];
  }
  else if (axes.length===1) p.path=lengths[0]%2 ?
    [gamma,point('Γ′',1)]:[point('−π',-.5),gamma,point('π',.5)];
  else if (axes.length===2) p.path=slab_path(after,p);
  else {
    const zone=typeof module!=='undefined'?require('./zone.js'):Zone;
    p.path=[...zone.geometry({cell:after}).points.map(point=>point.row),gamma];
  }
  delete paths[axes.join()];
  if (p.boundary_breaks) delete p.boundary_breaks[axes.join()];
  return p;
}

// Older saved planes used primitive coordinates and linear interpolation.
function validatePlan(p,dimension) {
  const {ensure,triple,cross,norm}=Model;
  const bounded=(x,lo,hi=Number.MAX_SAFE_INTEGER)=>Number.isSafeInteger(x)&&x>=lo&&x<=hi;
  ensure(['exact','nearest'].includes(p.spiral_q??'exact'),'Choose Exact or Nearest for the spiral pitch.');
  ensure(['exact','nearest'].includes(p.waypoint_q??'exact'),'Choose Exact or Nearest for path waypoints.');
  delete p.spin;
  ensure(['x','y','z','custom'].includes(p.dipolar_direction??'x'),'Choose a dipolar Γ direction.');
  if (p.dipolar_direction==='custom') ensure(triple(p.dipolar_axis)&&norm(p.dipolar_axis)>0&&Number.isFinite(norm(p.dipolar_axis)),
    'Use a nonzero Cartesian dipolar Γ direction.');
  if (p.linear===undefined) p.linear=false;
  if (p.domains!=null) domain_tools().validate(p.domains);
  ensure(typeof p.linear==='boolean','Choose linear or nonlinear spin waves.');
  ensure(p.symmetry_reuse===undefined||typeof p.symmetry_reuse==='boolean','Choose whether to reuse symmetry.');
  ensure(p.observable===undefined||p.observable==='dynamic'||is_static(p),'Choose a measurement observable.');
  ensure(p.component===undefined||static_components.includes(p.component),'Choose a static component.');
  for (const flag of ['include_bragg','moments','symmetrized','resume_quartic','resume_vertex_product'])
    ensure(p[flag]===undefined||typeof p[flag]==='boolean','Invalid static response option.');
  ensure(p.form_factor===undefined||typeof p.form_factor==='boolean','Invalid form factor setting.');
  validate_ion(p.ion); // Older plans carried this field.
  check_quartic(p);
  ensure(bounded(p.order_starts??1,1,32),'Use 1 to 32 starting orders.');
  ensure(bounded(p.order_seed??19,0,0xffffffff),'Use a nonnegative 32-bit seed.');
  ensure(bounded(p.angular_steps??100,1,0x7fffffff),'Use a positive number of order steps.');
  ensure(Number.isFinite(p.angular_tol??1e-7)&&(p.angular_tol??1e-7)>0,'Use a positive torque tolerance.');
  if (p.self_consistent) Object.assign(p,quartic_options(p));
  if (p.temperature===undefined) p.temperature=0;
  ensure(Number.isFinite(p.temperature)&&p.temperature>=0,'Temperature must be nonnegative.');
  ensure(p.pinning===undefined || (Number.isFinite(p.pinning)&&p.pinning>=0),'Pinning must be a nonnegative energy.');
  // Display settings are local to the viewer. New calculations start linear.
  delete p.intensity;
  ensure(['path','plane','powder'].includes(p.kind) && ['neutron','trace'].includes(p.channel)
    && ['elastic','inelastic'].includes(p.mode),'Choose a measurement and a projection.');
  // A saved finite-crystal plan retains its geometry and energy bounds.
  p.mode='inelastic';
  delete p.path_mode;delete p.count;delete p.cells;
  for (const w of Object.values(p.windows||{}))
    ensure(w && Number.isFinite(w.lo)&&Number.isFinite(w.hi)&&Number.isFinite(w.hi-w.lo)&&w.hi>w.lo&&bounded(w.nw,2,0x7fffffff),'Invalid saved energy window.');
  ensure(p.powder_integrated===undefined||typeof p.powder_integrated==='boolean','Choose a powder output.');
  if (p.path_basis==='scaled') p.path_basis='cartesian';
  ensure(p.path_basis===undefined||['primitive','conventional','cartesian'].includes(p.path_basis),
    'Choose a reciprocal coordinate system for the path.');
  const valid_path=path=>Array.isArray(path) &&
    path.every(v=>Array.isArray(v)&&typeof v[0]==='string'&&triple(v.slice(1)));
  ensure(valid_path(p.path) && Object.values(p.boundary_paths??{}).every(valid_path),
    'Use a label and three coordinates for each waypoint.');
  // A break is before waypoint i. End breaks are allowed in drafts while
  // the next segment is still being entered or rearranged.
  const valid_breaks=(path,stops=[])=>Array.isArray(stops)&&stops.every((i,k)=>
    bounded(i,0,path.length)&&(!k||i>=stops[k-1]));
  ensure(valid_breaks(p.path,p.path_breaks)&&Object.entries(p.boundary_breaks??{}).every(
    ([key,stops])=>p.boundary_paths?.[key]&&valid_breaks(p.boundary_paths[key],stops)),
    'Invalid momentum path break.');
  for (const plane of [p.plane,...Object.values(p.boundary_planes??{})]) {
    plane.basis??='primitive';
    plane.sampling??='linear';
    ensure(['primitive','conventional','cartesian'].includes(plane.basis),'Choose a reciprocal coordinate system for the plane.');
    ensure(['cells','linear'].includes(plane.sampling),'Choose grid cells or linear interpolation.');
    const {origin,u,v,n}=plane;
    const {min,max,min2,max2}=plane_tools.limits(plane);
    ensure([origin,u,v].every(triple) && norm(cross(u,v))>1e-12*norm(u)*norm(v),'Choose independent plane directions.');
    ensure((plane.min2===undefined)===(plane.max2===undefined)&&[min,max,min2,max2].every(Number.isFinite)&&
      Number.isFinite(max-min)&&max>min&&Number.isFinite(max2-min2)&&max2>min2&&bounded(n,2),
      'Choose increasing plane limits and at least two points per axis.');
  }
  const powder=p.powder;
  ensure(Number.isFinite(powder.max-powder.min) && powder.max>powder.min && powder.min>=0 &&
    bounded(powder.n,2)&&bounded(powder.angles,1),'Use increasing nonnegative |Q| limits, at least two radii and a positive number of directions.');
  if (Array.isArray(p.L)) {
    ensure(p.L.length>=1 && p.L.length<=3 && (!dimension || p.L.length===dimension),
      'Specify one grid length per periodic direction.');
    if (p.L.length===1) p.L=p.L[0];
  }
  const lengths=Array.isArray(p.L)?p.L:[p.L];
  ensure(lengths.every(n=>bounded(n,1,0x7fffffff)),'Use a positive integer grid length.');
  if (is_static(p)) return p;
  ensure(bounded(p.nw,2,0x7fffffff),'Choose at least two energy points using a signed 32-bit count.');
  ensure(Number.isFinite(p.lo)&&Number.isFinite(p.hi)&&Number.isFinite(p.hi-p.lo)&&p.hi>p.lo&&Number.isFinite(p.delta)&&p.delta>0,
    'Use increasing energy limits and positive broadening.');
  return p;
}
function reciprocalPoint(m,hkl) {
  return Model.cartesian({vectors:Model.reciprocal(Model.momentum_cell(m.cell))},hkl);
}
function periodic_lengths(m,p) {
  const lengths=Model.grid_lengths(m,p);
  return Model.periodic_axes(m.cell).map(i=>lengths[i]);
}
// Necessary storage, excluding allocator overhead and the temporary
// moment workspace. Emscripten leaves one page free so the wasm32 byte
// length itself fits in size_t, even at maximum growth.
const heap_bytes=2**32-65536;
function worker_arrays(n,cells,nw,thermal,linear=false,band=false) {
  const per_k=16*n*n*16+(n+3+(thermal?n:0))*8;
  if (linear) {
    // After taking the site averages keep the modes and contractions.
    const retained=4*n*n*16+(n+3+(thermal?n:0))*8;
    const response=8*(2*n*(2+6*n)+2*nw+5+10*n);
    return {per_k,response,retained,minimum:Math.max(cells*per_k,cells*retained+response)};
  }
  // Mixed and thermal bands first assemble the sampled tensors. Only
  // one integrated tensor per channel is packed for the projection.
  const response=(nw+(band?1:nw))*3*(3*n)**2*16;
  return {per_k,response,minimum:per_k*cells+response};
}
function grid_count(m,p) {
  return Model.grid_lengths(m,p).reduce((count,n)=>count*n,1);
}
function grid_fields(p) {
  return Array.isArray(p.L)?p.L.map((_,i)=>'L.'+i):['L'];
}
function grid_bytes(m,p) {
  const data=solver_bytes(m,p);
  if (m.dipolar?.enabled) {
    const n=m.sites.length;
    data.ewald=(2*m.dipolar.cutoff+1)**Model.periodic_axes(m.cell).length*(96*n*n+32*n+32);
    data.minimum+=data.ewald;
  }
  return data;
}
function solver_bytes(m,p) {
  if (is_static(p)) {
    const n=m.sites.length,per_k=16*n*n*16+(2*n+3)*8;
    const response=2*(p.observable==='equal_time'&&p.include_bragg?4:3)*(3*n)**2*16;
    return {per_k,response,minimum:per_k*grid_count(m,p)+response};
  }
  return worker_arrays(m.sites.length,grid_count(m,p),p.nw||0,p.temperature>0,
    p.linear&&!m.dipolar?.enabled&&!m.spiral,!p.linear&&(p.kind==='plane'||powder_integral(p)));
}
// Even the smallest calculation needs a single momentum and two energies.
function largest_basis() {
  const fits=n=>worker_arrays(n,1,2,false,true).minimum<heap_bytes;
  let lo=1,hi=2;
  while (fits(hi)) {lo=hi;hi*=2;}
  while (hi-lo>1) {
    const mid=Math.floor((hi+lo)/2);
    if (fits(mid)) lo=mid; else hi=mid;
  }
  return lo;
}
// Reserve one logical processor for the page. The browser reports a coarse
// memory estimate on some systems. Auto budgets a quarter of that estimate,
// allowing room beyond the table sizes for the temporary moment workspace.
// This heuristic only selects a default. A manual choice overrides it.
function worker_settings(m,p,device=globalThis.navigator) {
  const available=device?.hardwareConcurrency||1;
  const budget=(device?.deviceMemory||4)*2**28;
  const per_worker=Math.max(256*2**20,4*grid_bytes(m,p).minimum);
  const auto=Math.max(1,Math.min(available-1,Math.floor(budget/per_worker)));
  return {available,auto};
}
function max_grid(m,p={},axis) {
  const {per_k,response,retained}=grid_bytes(m,{L:1,...p});
  const cells=Math.min((heap_bytes-1)/per_k,Math.max(0,heap_bytes-response-1)/(retained??per_k));
  const dims=Model.periodic_axes(m.cell).length;
  if (!dims || m.cell.open?.[axis]) return 1;
  if (axis===undefined) return Math.floor(cells**(1/dims));
  const others=Model.grid_lengths(m,p).reduce((prod,n,i)=>i===axis?prod:prod*n,1);
  return Math.floor(cells/others);
}
function require_inputs(ok,message,fields) {
  if (!ok) throw Object.assign(Error(message),{fields});
}
function check_grid(m,p) {
  Model.ensure(m.sites.length,'Add a site to the model first.');
  const {minimum,ewald}=grid_bytes(m,p);
  if (ewald>512*2**20) throw Error('Ewald table exceeds 512 MiB. Reduce the cutoff or the number of sites.');
  require_inputs(minimum<heap_bytes,'The grid and output alone need '+Math.ceil(minimum/2**20).toLocaleString()+
    ' MiB, beyond the 4 GiB wasm32 address space. Reduce the grid'+(is_static(p)?'.':' or energy count.'),
    is_static(p)?grid_fields(p):['nw',...grid_fields(p)]);
}
function gcd(a,b) { return b===0?Math.abs(a):gcd(b,a%b); }
// Rotate lifted Cartesian wavevectors before converting back into the
// reference magnetic cell. Each orientation may have a different grid.
function domain_waypoints(m,p,group=members(m,p)) {
  const cell=Model.momentum_cell(m.cell),dual={vectors:Model.reciprocal(cell)};
  return group.map(({R})=>p.path.map(row=>{
    const q=into_domain(R,Model.cartesian(dual,row.slice(1)));
    return cell.vectors.map(v=>Model.dot(v,q));
  }));
}
// Resolve the requested laboratory path once, before applying domain
// rotations. Never wrap the lifted indices or write them back to the plan.
function waypoint_grid(m,p) {
  const L=Model.grid_lengths(m,p),snap=p.waypoint_q==='nearest';
  const adjusted=[],invalid=new Set();
  const way=p.path.map((row,i)=>{
    const coords=row.slice(1);
    const fields=test=>coords.flatMap((x,k)=>test(x,k)?['path.'+i+'.'+(k+1)]:[]);
    const transverse=fields((x,k)=>(k>=m.cell.dimension||m.cell.open?.[k])&&x!==0);
    require_inputs(!transverse.length,'Use zero for nonperiodic directions on a solver path.',transverse);
    const grid=coords.map((x,k)=>x*(L[k]??1));
    const large=fields((x,k)=>grid[k]<-0x80000000 || grid[k]>0x7fffffff);
    require_inputs(!large.length,'Solver momentum indices must fit in a signed 32-bit integer.',large);
    const off=grid.flatMap((x,k)=>Math.abs(x-Math.round(x))>=1e-8?[k]:[]);
    if (off.length) {
      adjusted.push(i);
      for (const k of off) {
        invalid.add('path.'+i+'.'+(k+1));
        invalid.add(Array.isArray(p.L)?'L.'+k:'L');
      }
    }
    return snap?coords.map((x,k)=>spiral_tools.waypoint(x,L[k]??1)||0):grid.map(Math.round);
  });
  if (!snap&&adjusted.length) {
    const rows=adjusted.map(i=>(i+1)+(p.path[i][0]?' ('+p.path[i][0]+')':'')).join(', ');
    require_inputs(false,'A waypoint is off the solver grid. Check '+(adjusted.length===1?'row ':'rows ')+rows+
      '. Each grid length must be divisible by the corresponding coordinate denominator. Or choose Nearest for path waypoints.',[...invalid]);
  }
  const effective=snap?way.map((v,i)=>[p.path[i][0],...Model.grid_rlu(v,L)]):p.path;
  return {way,effective,adjusted};
}
function path_layout(m,p) {
  const {norm,sub,ensure}=Model,L=Model.grid_lengths(m,p);
  ensure(p.path.length>=2,'Choose at least two waypoints.');
  const breaks=new Set(p.path_breaks);
  let start=0;
  for (const stop of [...(p.path_breaks||[]),p.path.length]) {
    ensure(stop-start>=2,'Each path segment needs at least two waypoints.');
    start=stop;
  }
  const {way,effective,adjusted}=waypoint_grid(m,p);
  // Match the plotting scripts in Cartesian Q space. Preserve lifted Q
  // across zone boundaries, including equivalent but distinct Γ points.
  const vectors=Model.reciprocal(Model.momentum_cell(m.cell));
  const factor=2*Math.PI/m.units;
  const length=v=>norm(Model.cartesian({vectors},Model.grid_rlu(v,L)))*factor;
  const lengths=way.slice(1).map((to,i)=>length(sub(to,way[i])));
  const group=members(m,p);
  const images=p.domains?domain_waypoints(m,{...p,path:effective},group).map((path,j)=>path.map((q,i)=>q.map((x,k)=>{
    const z=x*(L[k]??1),v=Math.round(z);
    require_inputs(v>=-0x80000000&&v<=0x7fffffff&&Math.abs(v-z)<1e-8&&
      (!v||k<m.cell.dimension&&!m.cell.open?.[k]),'Waypoint '+(i+1)+' is off the grid in domain '+(group[j].index+1)+
      '. Choose a grid compatible with all active domains.',grid_fields(p));
    return v;
  }))):[way];
  const intervals=lengths.map((l,i)=>{
    if (breaks.has(i+1)) return 0;
    require_inputs(l>1e-10 && Number.isFinite(l),p.waypoint_q==='nearest'?
      'Waypoints '+(i+1)+' and '+(i+2)+' round to the same point. Increase the grid length or edit the path.':
      'Successive waypoints must differ.',[1,2,3].map(k=>'path.'+(i+1)+'.'+k));
    // Intersect the exact sampling intervals, keeping the lab waypoints.
    return images.reduce((n,path)=>sub(path[i+1],path[i]).reduce(gcd,n),sub(way[i+1],way[i]).reduce(gcd));
  });
  // Each break starts another segment with its own first sample.
  const count=intervals.reduce((a,b)=>a+b,1+breaks.size);
  require_inputs(count<=0xffffffff && Number.isSafeInteger(count*(is_static(p)?1:p.nw)*8),
    'This path exceeds JavaScript array indexing. Reduce the path length or grid.',grid_fields(p));
  return {way,effective,adjusted,length,intervals,count,images,group};
}
function pathSamples(m,p,layout=path_layout(m,p)) {
  const {add,mul,sub}=Model;
  const {way,length,intervals}=layout;
  const points=[],ticks=[],x=[0];
  function append(q,jump=false) {
    if (points.length) x.push(x.at(-1)+(jump?0:length(sub(q,points.at(-1)))));
    points.push(q);
  }
  append(way[0]);ticks.push([p.path[0][0],0]);
  way.slice(1).forEach((to,i)=>{
    const from=way[i],d=sub(to,from),count=intervals[i];
    for (let k=1;k<count;k++) {
      const q=add(from,mul(d,k/count));
      append(q.map(Math.round));
    }
    append(to,count===0);
    ticks.push([p.path[i+1][0],x.at(-1)]);
  });
  return {points,x,ticks};
}
// Boundaries of constant-intensity columns, clipped at the path ends.
function distance_edges(x) {
  return [x[0],...x.slice(1).map((v,i)=>(x[i]+v)/2),x.at(-1)];
}
function axis_ticks(lo,hi,count=6) {
  const step=(hi-lo)/count,base=10**Math.floor(Math.log10(step));
  const delta=base*[1,2,2.5,5,10].find(n=>base*n>=step*(1-1e-12));
  const first=Math.ceil(lo/delta-1e-9);
  const ticks=[];
  for (let i=0;i<=count+1;i++) {
    const tick=(first+i)*delta;
    if (tick>hi+delta*1e-9) break;
    ticks.push(Number(tick.toPrecision(12)));
  }
  return ticks;
}
const spaced=(lo,hi,n)=>Array.from({length:n},(_,i)=>lo+(hi-lo)*i/(n-1));
// The raw response is periodic. Basis phases and neutron polarization are
// functions of the full scattering vector, also for layers and chains.
function multiplicity(p) {
  return p.domains?p.domains.weights.filter(w=>w>0).length:1;
}
function map_corners(p,d) {
  return p.kind==='plane'&&p.plane.sampling==='cells'?1:2**d;
}
function check_map(m,p) {
  const plane=p.kind==='plane',d=Model.periodic_axes(m.cell).length;
  const samples=plane?p.plane.n**2:p.powder.n*p.powder.angles;
  const pixels=plane?samples:p.powder.n*(line_result(p)?1:p.nw);
  // One link per possible corner. The link index encodes sample and corner.
  const entries=multiplicity(p)*samples*map_corners(p,d);
  require_inputs(entries<=2**31 && Number.isSafeInteger(pixels*8),
    'The interpolation lists use signed 32-bit indices. Reduce the sample count.',
    plane?['plane.n']:['powder.n','powder.angles']);
  return samples;
}
// Page-side numeric arrays are shared across workers. Exclude object
// overhead, messages, rendering and exports, which vary by browser.
function sampling_bytes(m,p) {
  if (p.kind==='path') {
    const {count,group}=path_layout(m,p);
    const n=m.sites.length;
    if (is_static(p)) return 8*count*(10+group.length*9);
    const bands=p.self_consistent==='quartic'?2*n:n;
    return 8*(count*(6+4*p.nw+group.length*(bands+n*(n+1)/2+8))+p.nw);
  }
  const samples=check_map(m,p),plane=p.kind==='plane',d=Model.periodic_axes(m.cell).length;
  const pixels=plane?samples:p.powder.n*(line_result(p)?1:p.nw);
  // Per sample store d coordinates, one Int32 link and one Float64 weight per corner.
  const per_sample=8*d+12*map_corners(p,d);
  const axes=plane?2*p.plane.n:p.powder.n+(is_static(p)?0:p.nw);
  return 8*((p.observable==='equal_time'&&p.include_bragg?6:4)*pixels+axes)+
    samples*multiplicity(p)*per_sample+4*grid_count(m,p);
}
// Enumerate distinct tensor contributions, wrapping only the solver index.
function grid_uses(grid,L,weight,emit) {
  const d=grid.length;
  const terms=grid.every(Number.isInteger)?1:2**d;
  for (let mask=0;mask<terms;mask++) {
    let index=0,w=weight;
    for (let k=0;k<d;k++) {
      const low=Math.floor(grid[k]),frac=grid[k]-low,upper=(mask>>k)&1;
      w*=upper?frac:1-frac;
      const size=L[k];
      index=index*size+((low+upper)%size+size)%size;
    }
    if (w) emit(index,w,mask);
  }
}
// Plane parameters stay in the laboratory. Rotate the two directions
// and origin, then let each domain locate its own reciprocal grid cells.
function plane_samplers(m,p,group) {
  if (!p.domains) return [plane_tools.sampler(m,p)];
  const lab=plane_tools.convert(m,p.plane,'cartesian');
  return group.map(({R})=>{
    const plane={...lab};
    for (const k of ['origin','u','v']) plane[k]=into_domain(R,lab[k]);
    return plane_tools.sampler(m,{...p,plane});
  });
}
function plane_sampling(m,p,preview_pixels=Infinity,preview_reuse=false) {
  check_grid(m,p);
  const total=check_map(m,p),{n}=p.plane,L=periodic_lengths(m,p);
  const {min,max,min2,max2}=plane_tools.limits(p.plane);
  const samplers=plane_samplers(m,p,members(m,p));
  const corners=samplers.map(({grid})=>[grid(min,min2),grid(max,min2),grid(min,max2),grid(max,max2)]);
  let match;
  if (corners.flat(2).every(Number.isInteger)) {
    const intervals=corners.flatMap(c=>c.slice(1,3).flatMap(q=>Model.sub(q,c[0]))).reduce(gcd,0);
    if (intervals>0) {
      try {
        check_map(m,{...p,plane:{...p.plane,n:intervals+1}});
        match=intervals+1;
      } catch {} // The matching mesh may overflow the interpolation indices.
    }
  }
  // Count dense planes in the actual run, avoiding a full scan on every edit.
  if (total>preview_pixels) return {total,match};
  const seen=new Uint8Array(grid_count(m,p));
  let exact=0,solves=0;
  const ids=preview_reuse&&p.symmetry_reuse!==false&&m.sites.length?[]:null;
  const visit=i=>{if (!seen[i]) {seen[i]=1;solves++;ids?.push(i);}};
  const xs=spaced(min,max,n),ys=spaced(min2,max2,n);
  for (const y of ys) for (const x of xs) {
    let on_grid=true;
    for (const {grid,nearest} of samplers) {
      const q=grid(x,y);
      if (!q.every(Number.isInteger)) on_grid=false;
      grid_uses(nearest?nearest(q):q,L,1,visit);
    }
    if (on_grid) exact++;
  }
  const summary={exact,total,solves,match};
  if (ids) {
    // Visit only occupied nodes. Use the same source order as the run.
    ids.sort((a,b)=>a-b);
    const work=reuse_tools.plan(m,p,{L,ids,solves});
    summary.projected=work.count;
    summary.reason=work.reason;
  }
  return summary;
}
async function map_layout(m,p,progress,ion=active_factor(p,m)) {
  const {dot,mul}=Model,L=periodic_lengths(m,p),d=L.length,axes=Model.periodic_axes(m.cell);
  const plane=p.kind==='plane',a=plane?p.plane:p.powder;
  const group=members(m,p),arms=group.length;
  const count=check_map(m,p)*arms,x=spaced(a.min,a.max,a.n);
  const y=plane?spaced(a.min2??a.min,a.max2??a.max,a.n):null;
  const samplers=plane?plane_samplers(m,p,group):null;
  const cells=!!samplers?.[0].nearest,corners=map_corners(p,d);
  // Store either a snapped node or the fractional position in its grid box.
  const coords=new Float64Array(count*d);
  const steps=Model.reciprocal(Model.reduced_cell(m.cell)).slice(0,d)
    .map((b,k)=>mul(b,2*Math.PI/L[k]));
  // Interleave orientations so uses of a pixel/radius remain consecutive
  // within a grid node. The worker evaluates each periodic tensor once.
  const sample_at=i=>Math.floor(i/arms);
  // Q is in inverse model length units, matching the worker's site positions.
  function vector_at(i) {
    const t=sample_at(i);
    if (plane) return samplers[i%arms].vector(x[t%a.n],y[Math.floor(t/a.n)]);
    const j=t%a.angles,z=1-2*(j+.5)/a.angles,r=Math.sqrt(1-z*z),phi=j*Math.PI*(3-Math.sqrt(5));
    const q=mul([r*Math.cos(phi),r*Math.sin(phi),z],x[Math.floor(t/a.angles)]*m.units);
    return p.domains?into_domain(group[i%arms].R,q):q;
  }
  function phase_at(i) {
    const t=sample_at(i);
    return samplers[i%arms].vector(x[t%a.n],y[Math.floor(t/a.n)],coords.subarray(i*d,(i+1)*d));
  }
  // A translated basis site contributes a phase at the solved node. Cancel
  // it there, before interpolation. Move Q only in the periodic span and
  // keep the reciprocal lift even if two corners use the same solver row.
  function corner_phase(i,mask,q) {
    const phase=q.slice();
    for (let k=0;k<d;k++) {
      const offset=((mask>>k)&1)-coords[i*d+k];
      for (let j=0;j<3;j++) phase[j]+=offset*steps[k][j];
    }
    return phase;
  }
  // Group uses by grid node, in descending sample order within each node.
  const head=new Int32Array(grid_count(m,p)).fill(-1),size=count*corners;
  const next=new Int32Array(size),weight=new Float64Array(size);
  let solves=0;
  for (let i=0;i<count;i++) {
    let grid;
    if (plane) {
      const sampler=samplers[i%arms],t=sample_at(i);
      grid=sampler.grid(x[t%a.n],y[Math.floor(t/a.n)]);
      if (cells) grid=sampler.nearest(grid);
    } else {
      const q=vector_at(i);
      grid=axes.map((axis,k)=>{
        const z=dot(m.cell.vectors[axis],q)*L[k]/(2*Math.PI);
        Model.ensure(Number.isSafeInteger(Math.ceil(Math.abs(z))),'Momentum exceeds exact integer grid precision.');
        return Math.abs(z-Math.round(z))<1e-9?Math.round(z):z;
      });
    }
    for (let k=0;k<d;k++) coords[i*d+k]=cells?grid[k]:grid[k]-Math.floor(grid[k]);
    grid_uses(grid,L,group[i%arms].weight/(plane?1:a.angles),(index,w,mask)=>{
      const link=i*corners+mask;
      if (head[index]===-1) solves++;
      next[link]=head[index];head[index]=link;weight[link]=w;
    });
    if ((i+1)%2048===0) await progress(0,0);
  }
  // Different domains can choose different nearest lifted nodes. Weight
  // each contribution at its own momentum before summing the domains.
  const cell_weight=cells&&ion?q=>magnetic_weight(ion,Model.norm(q)/m.units):null;
  return {x,y,group,sample_at,vector_at,phase_at:cells?phase_at:null,corner_phase,corners,
    cell_weight,head,next,weight,solves,L,axes};
}
// Keep one request per worker in flight, including any replies waiting for
// earlier nodes. Merge in grid order so sums do not depend on scheduling.
async function solve_points(workers,count,request,consume,progress) {
  const pending=[];
  function submit(worker,i) {
    // Observe errors immediately, even if a different worker fails first.
    return request(worker,i).then(point=>({point}),error=>({error}));
  }
  for (let i=0;i<Math.min(workers.length,count);i++) pending.push(submit(workers[i],i));
  for (let i=0;i<count;i++) {
    const slot=i%workers.length;
    const {point,error}=await pending[slot];
    if (error) throw error;
    if (i+workers.length<count) pending[slot]=submit(workers[slot],i+workers.length);
    consume(point,i);
    await progress(i+1,count);
  }
}
async function map_spectrum(p,layout,workers,progress,work={count:layout.solves}) {
  const {x}=layout,solves=work.count,plane=p.kind==='plane';
  const band=plane||powder_integral(p);
  const length=x.length*(plane?x.length:band?1:p.nw);
  const channels=Array.from({length:4},()=>new Float64Array(length));
  let y,expectations,resolvent_only;
  const take=reuse_tools.requests(work,layout,node=>map_request(layout,p,node));
  function request(worker,i) {
    const {grid,uses,cells,images}=take(i);
    return worker.point(grid,{projection:{uses,images,plane:band,cells,neutron:p.channel==='neutron'}});
  }
  await solve_points(workers,solves,request,point=>{
    expectations??=point.expectations;resolvent_only||=point.resolvent_only;
    if (!band||plane) y??=plane?layout.y:point.ws;
    const nw=band?1:p.nw;
    for (const values of [point.projected,...(point.images||[])]) {
      for (let j=0;j<values.length;) {
        const index=values[j++];
        for (let h=1;h<=3;h++) for (let k=0;k<nw;k++) channels[h][index+k*x.length]+=values[j++];
      }
    }
  },progress);
  for (let i=0;i<length;i++) channels[0][i]=channels[1][i]+channels[2][i]+channels[3][i];
  return {x,y,channels,expectations,solves,resolvent_only};
}
// Use the same native model on every path. Pinning acts directly in spin
// space, including when the measured moment map has no inverse.
function solver_input(m,p,scan=false) {
  const rotation=m.spiral?spiral_tools.prepare(m,p,scan):null;
  const dipolar=Model.ewald(m,p),lengths=Model.grid_lengths(m,p);
  return {custom:Model.native(rotation?.periodic??m),
    ...(rotation?{sectors:rotation.sectors,rotation:rotation.info}:{}),
    ...(dipolar?{dipolar}:{}),
    spin:m.spin,temperature:p.temperature??0,pinning:p.pinning??0,
    grid:dipolar?.axes?Model.pack_axes(dipolar.axes,lengths,1):[...lengths,1,1].slice(0,3)};
}
// Relax the reference spins without preparing lab momentum sectors or
// inheriting a tadpole, vertex product or a spectrum from Calculation.
function gaussian_input(m,p) {
  check_grid(m,{...p,observable:'equal_time',include_bragg:false});
  const config={...solver_input(m,p,true),...quartic_options(p),
    angular_steps:p.angular_steps??100,angular_tol:p.angular_tol??1e-7,
    linear:false,self_consistent:'quartic',observable:'equal_time'};
  check_quartic(config);
  return config;
}
// Static jobs share the exact path and map sampling rules with spectra.
// Group lifted path points by periodic grid node too. In particular the
// expensive Bragg sum is then requested from just one prepared worker.
const static_components=['perpendicular','trace','xx','yy','zz','xy','xz','yz','im_xy','im_xz','im_yz'];
// The original Gaussian-only solver has no first moment or susceptibility.
// These two measurements can use an ordinary or a one-loop response.
function bare_response(p) {return p?.observable==='first_moment'||p?.observable==='susceptibility';}
function is_static(p) {return p?.observable==='equal_time'||bare_response(p);}
function validate_ion(key) {
  Model.ensure(key===undefined||key===''||typeof key==='string'&&Object.hasOwn(ion_table,key),'Unknown magnetic ion.');
}
// Archived runs can still carry the ion on the measurement plan.
function ion_key(m,p) {return m?.ion??p.ion??'';}
function active_factor(p,m) {
  if (!p.form_factor||bare_response(p)) return;
  const key=ion_key(m,p);
  require_inputs(typeof key==='string'&&Object.hasOwn(ion_table,key),'Choose a magnetic ion in Sites.',['ion']);
  return ion_table[key];
}
// Free-ion Landé factors here are independent of the site's moment map.
function magnetic_weight(ion,radius) {
  const s2=(radius/(4*Math.PI))**2;
  function radial(c) {
    let sum=0;
    for (let i=0;i<c.length-1;i+=2) sum+=c[i]*Math.exp(-c[i+1]*s2);
    return sum+c.at(-1);
  }
  let f=radial(ion.j??ion.j0);
  if (ion.g&&ion.g!==2) f+=(2/ion.g-1)*s2*radial(ion.j2);
  const weight=f*f;
  Model.ensure(Number.isFinite(weight),'Form factor outside its numerical range. Check momentum and model units.');
  return weight;
}
// Paths, interpolated planes and powder share |Q| across all contributions
// to one sample. Apply this common factor outside the solver caches.
function weight_measurement(m,p,data,ion) {
  const {points,x,y,channels}=data;
  const plane=p.kind==='plane'?plane_tools.convert(m,p.plane,'cartesian'):null;
  const L=points&&Model.grid_lengths(m,p);
  const dual=points&&{vectors:Model.reciprocal(Model.momentum_cell(m.cell))};
  const cols=x.length,rows=plane?1:y?.length??1;
  for (let i=0;i<(plane?cols*y.length:cols);i++) {
    const q=plane?Model.norm(plane_tools.point(plane,x[i%cols],y[Math.floor(i/cols)])):
      points?Model.norm(Model.cartesian(dual,Model.grid_rlu(points[i],L)))*2*Math.PI/m.units:x[i];
    const weight=magnetic_weight(ion,q);
    for (const c of channels) for (let j=0;j<rows;j++) c[j*cols+i]*=weight;
    if (data.pole_weights) for (const band of data.pole_weights) band[i]*=weight;
  }
}
function powder_integral(p) {return p?.kind==='powder'&&!is_static(p)&&p.powder_integrated===true;}
function line_result(p) {return powder_integral(p)||is_static(p)&&p.kind!=='plane';}
function static_plan(p,observable) {
  const next={...p,observable};
  if (is_static(next)) {
    if (p.vertex_product) next.resume_vertex_product=true;
    if (Model.mori(p)) next.resume_resummation=p.resummation;
    delete next.vertex_product;
    delete next.resummation;
  } else {
    if (!p.linear&&p.resume_vertex_product) next.vertex_product=true;
    if (!p.linear&&p.resume_resummation) next.resummation=p.resume_resummation;
    delete next.resume_vertex_product;
    delete next.resume_resummation;
  }
  if (bare_response(next)&&!p.corrections) {
    if (p.self_consistent) next.resume_quartic=true;
    delete next.self_consistent;
  } else if (p.resume_quartic) {
    if (!p.linear) next.self_consistent='quartic';
    delete next.resume_quartic;
  }
  return next;
}
function path_nodes(m,p,route,path) {
  const L=Model.grid_lengths(m,p),nodes=new Map(),stat=is_static(p);
  for (let arm=0;arm<route.group.length;arm++) {
    const {points}=p.domains?pathSamples(m,p,{...route,way:route.images[arm]}):path;
    const {R,weight}=route.group[arm];
    points.forEach((q,pixel)=>{
      const grid=q.map((v,i)=>((v%(L[i]??1))+(L[i]??1))%(L[i]??1));
      const key=grid.join(',');
      if (!nodes.has(key)) nodes.set(key,{grid,uses:[]});
      const uses=nodes.get(key).uses;
      const physical=Model.mul(reciprocalPoint(m,Model.grid_rlu(q,L)),2*Math.PI);
      if (stat) uses.push(pixel,weight,arm,...physical,...physical);
      else {
        // Keep both sides of a break and every domain's overlays distinct.
        const direction=q.some(Boolean)?physical:R[0];
        uses.push(pixel*route.group.length+arm,weight,...direction,...physical);
      }
    });
  }
  return Array.from(nodes.values());
}
function path_request(node) {
  return {grid:node.grid,uses:Float64Array.from(node.uses)};
}
function map_request(layout,p,node) {
  const {L,axes,head,next,weight,corners,corner_phase,group,vector_at,phase_at,cell_weight,sample_at}=layout;
  const momentum=phase_at??vector_at;
  const grid=reuse_tools.grid_at(node,L,axes);
  let count=0;
  for (let link=head[node];link!==-1;link=next[link]) count++;
  // The projection format with separate detector and phase vectors is
  // shared by linear poles, the full response and all static observables.
  const stat=is_static(p),size=stat?9:8;
  const uses=new Float64Array(size*count);
  let j=0;
  for (let link=head[node];link!==-1;link=next[link]) {
    const i=Math.floor(link/corners),t=sample_at(i),q=momentum(i),arm=i%group.length;
    const phase=phase_at?q:corner_phase(i,link%corners,q);
    uses[j]=p.kind==='plane'?t:Math.floor(t/p.powder.angles);
    uses[j+1]=weight[link]*(cell_weight?cell_weight(q):1);
    if (stat) uses[j+2]=arm;
    const origin=!stat&&p.domains&&Model.norm(q)<1e-12;
    uses.set(origin?group[arm].R[0]:q,j+(stat?3:2));
    uses.set(phase,j+(stat?6:5));
    j+=size;
  }
  return {grid,uses,cells:true};
}
// The origin is its own symmetry orbit. Find its slot in the actual
// submission order, including paths that visit other points before Γ.
function bragg_index(p,layout,nodes,work) {
  if (p.observable!=='equal_time'||!p.include_bragg||p.linear||p.self_consistent&&!p.corrections) return -1;
  const index=nodes?nodes.findIndex(t=>!t.grid.some(Boolean)):layout.head[0]<0?-1:0;
  if (index<0) return -1;
  return work.batches?work.batches.findIndex(batch=>batch.index===index):index;
}
// Only the completed raw density and torque columns are reusable. They
// precede all lab-frame projection, domain weights and form factors.
let last_bragg;
async function prepare_bragg(workers,index,solves,progress,config,job) {
  const owner=workers[index%workers.length];
  if (!owner.bragg) return progress; // Older offline bundle uses its serial sum.
  const {size,width}=await owner.bragg({});
  if (!size) return progress;
  const {custom,spin,grid,temperature,pinning}=config;
  const key=JSON.stringify([custom,spin,grid,temperature,pinning,config.dipolar,
    config.corrections,config.tadpole,config.self_consistent&&quartic_options(config)]);
  const cached=last_bragg?.key===key?last_bragg.columns:null;
  last_bragg=null;
  if (cached?.length===size*width) {
    const {columns}=await owner.bragg({columns:cached});
    last_bragg={key,columns};
    job.bragg_reused=true;
    return progress;
  }
  const columns=new Float64Array(size*width).fill(NaN);
  const total=size+solves;
  let next=0,done=0;
  await progress(0,total,size);
  await Promise.all(workers.map(async worker=>{
    let block=1;
    while (next<size) {
      const first=next,count=Math.min(size-next,block);
      next+=count;
      const start=performance.now();
      const reply=await worker.bragg({first,count});
      Model.ensure(reply.columns.length===width*count,'Incomplete Bragg block.');
      columns.set(reply.columns,first*width);
      done+=count;
      await progress(done,total,size);
      // Aim for ~125 ms of work per message after the initial setup.
      const elapsed=Math.max(1,performance.now()-start);
      block=Math.max(1,Math.min(2*count,Math.round(count*125/elapsed)));
    }
  }));
  // The native reduction sums in grid order independently of scheduling.
  const finished=await owner.bragg({columns});
  last_bragg={key,columns:finished.columns};
  return (n)=>progress(n+size,total,size);
}
async function static_response(p,path,layout,nodes,workers,progress,work) {
  const plane=p.kind==='plane',x=(path||layout).x;
  const bragg=p.observable==='equal_time'&&p.include_bragg;
  const channels=Array.from({length:bragg?6:4},()=>new Float64Array(plane?x.length*x.length:x.length));
  const solves=work.count;
  let expectations,residuals;
  const take=reuse_tools.requests(work,layout,i=>nodes?path_request(nodes[i]):map_request(layout,p,i));
  function request(worker,i) {
    const {grid,uses,images}=take(i);
    return worker.point(grid,uses,images);
  }
  await solve_points(workers,solves,request,point=>{
    expectations??=point.expectations;
    residuals??=point.residuals;
    for (const v of [point.projected,...point.images]) {
      for (let i=0;i<v.length;) {
        const pixel=v[i++];
        for (let h=1;h<=3;h++) channels[h][pixel]+=v[i++];
        if (bragg) channels[5][pixel]+=v[i++];
      }
    }
  },progress);
  for (let i=0;i<channels[0].length;i++) {
    const connected=channels[1][i]+channels[2][i]+channels[3][i];
    if (bragg) channels[4][i]=connected;
    channels[0][i]=connected+(bragg?channels[5][i]:0);
    Model.ensure(Number.isFinite(channels[0][i]),'Non-finite static response. Check the model and grid.');
  }
  return {...path,x,y:plane?layout.y:null,channels,expectations,residuals,solves};
}

// Keep one accepted mean field in this page. The native text captures all
// directed tensors, frames, fields, positions and the actual ordered state.
// A plot, projection, energy window or domain average is downstream of it.
const QuarticMemory=(()=>{
  let saved;
  function key(m,p,custom=solver_input(m,p,true).custom) {
    return JSON.stringify([custom,m.spin,Model.grid_lengths(m,p),p.temperature??0,p.pinning??0,
      quartic_options(p),p.tadpole==='iterate',Model.ewald(m,p)]);
  }
  function matches(m,p,custom) {
    if (m.spiral&&!custom) {
      try {custom=solver_input(m,p,true).custom;} catch {return false;}
    }
    return !!saved && p.self_consistent==='quartic' && saved.key===key(m,p,custom);
  }
  async function prepare(workers,m,p,config,job,checks) {
    const id=key(m,p,config.custom);
    const hit=saved?.key===id?saved:null;
    job.reusing=!!hit;
    // On a cold run only the first worker iterates. Every recipient
    // diagonalizes and checks the full residual before serving any points.
    const first=hit||await workers[0].prepare_quartic(undefined,checks);
    const {shifts}=first;
    if (!hit) {
      job.allowed.push(first.allowed);
      job.diagnostics=first.diagnostics;
    }
    if (!shifts) return; // No room for a snapshot. Others prepare normally.
    if (job.cancelled) throw new DOMException('Calculation stopped.','AbortError');
    try {
      const loaded=await Promise.all(workers.slice(hit?0:1).map(w=>w.prepare_quartic(shifts,checks)));
      if (hit) job.diagnostics=loaded[0].diagnostics;
      for (const w of loaded) job.allowed.push(w.allowed);
    } catch (e) {
      if (job.cancelled) throw e;
      if (hit===saved) saved=null;
      // Never count a rejected verification against the iteration budget.
      return false;
    }
    if (hit) job.residuals=Array.from(hit.residuals);
    else if (job.residuals.at(-1)<=config.mf_tol && !job.cancelled)
      saved={key:id,shifts,residuals:Float64Array.from(job.residuals)};
    return true;
  }
  // The minimizer has already solved the centred fixed point. The spin
  // directions in m are now the accepted ones. The iterated tadpole has
  // a different fixed point and must never inherit this entry.
  function remember(m,p,{shifts,residuals}) {
    const length=grid_count(m,p)*8*m.sites.length**2;
    if (shifts?.length!==length||!residuals?.length||
        !(residuals.at(-1)<=quartic_options(p).mf_tol)) return false;
    saved={key:key(m,{...p,tadpole:'perturbative'}),shifts,residuals};
    return true;
  }
  return {matches,prepare,remember};
})();

// A row contains six complex Cartesian entries for the common diagonal
// and for each unordered pair. The C++ solver applies the moment maps,
// order and directional Gamma limit after importing the uniform grid.
// Keep one completed table on this page, never in project or history data.
const EwaldMemory=(()=>{
  let saved;
  function plan(m,config,workers) {
    if (!config.dipolar) return;
    const {grid,dipolar:{cutoff,lambda}}=config;
    const total=grid.reduce((x,y)=>x*y,1),n=m.sites.length;
    const width=12*(1+n*(n-1)/2),bytes=8*total*width;
    // Reserve space for block assembly and transient worker copies, even
    // on browsers without shared memory. Otherwise stream rows natively.
    const budget=Math.min(512*2**20,(globalThis.navigator?.deviceMemory||4)*2**26);
    if (bytes>128*2**20 || (workers+2)*bytes>budget) return;
    const axes=Model.periodic_axes(m.cell);
    const key=JSON.stringify([grid,cutoff,lambda,m.units,axes,axes.map(i=>m.cell.vectors[i]),
      m.sites.map(s=>Model.cartesian(m.cell,s.position))]);
    return {key,total,width,hit:key===saved?.key?saved.table:null};
  }
  async function prepare(workers,plan,job) {
    if (!plan||!workers.every(w=>w.ewald_block&&w.use_ewald)) return;
    const {key,total,width,hit}=plan;
    let table=hit;
    job.ewald_reused=!!hit;
    if (!hit) {
      const count=Math.min(workers.length,total);
      const done=new Array(count).fill(0);
      if (count>1) {
        try {table=new Float64Array(total*width);}
        catch {return;} // native streaming, no shared allocation
      }
      job.on_ewald?.(0,total);
      await Promise.all(workers.slice(0,count).map(async(w,i)=>{
        const first=Math.floor(i*total/count),end=Math.floor((i+1)*total/count);
        const {block}=await w.ewald_block(first,end,value=>{
          done[i]=value;
          const completed=done.reduce((x,y)=>x+y,0);
          if (completed<total) job.on_ewald?.(completed,total);
        });
        if (!(block instanceof Float64Array)||block.length!==(end-first)*width)
          throw Error('Incomplete Ewald grid. Reload Studio and retry.');
        if (count===1) table=block;
        else table.set(block,first*width);
      }));
      if (job.cancelled) throw new DOMException('Calculation stopped.','AbortError');
      saved={key,table};
    }
    job.on_ewald?.(total,total);
    for (const worker of workers) worker.use_ewald(table);
    return table;
  }
  return {plan,prepare};
})();

async function spectrumRun(m,p,job,progress) {
  const {ensure}=Model;
  // A cached pre-rename worker can still serve the current page.
  const swim=globalThis.swim??globalThis.vertex;
  const stat=is_static(p),Solver=stat?globalThis.swim_static:swim?.solver;
  ensure(Solver,'Reload Studio with the current solver bundle.');
  ensure(p.observable!=='first_moment'||Solver.supports_first_moment,'Reload Studio with the first moment solver.');
  check_grid(m,p);
  const ion=active_factor(p,m);
  const config={...solver_input(m,p),linear:!!p.linear};
  if (config.sectors?.length) ensure(Solver.supports_spiral===true,'Reload Studio for rotating-frame calculations.');
  const route=p.kind==='path'?path_layout(m,p):null;
  const path=route?pathSamples(m,p,route):null;
  const layout=path?null:await map_layout(m,p,progress,ion);
  const tasks=path?path_nodes(m,p,route,path):null;
  let work=reuse_tools.plan(m,p,layout,tasks);
  const count=work.count;
  job.requested=work.requested;
  const {available,auto}=worker_settings(m,p);
  // On small jobs avoid spending most of the run starting workers.
  // A spiral may have more than one laboratory Bragg node. Let the
  // resident periodic solver cache its own sum for every shifted origin.
  const origin=config.sectors?.length?-1:bragg_index(p,layout,tasks,work);
  const pieces=origin>=0&&(m.dipolar?.enabled||cubic_bond(m))?Math.max(count,grid_count(m,p)):count;
  const limit=Math.min(pieces,available,job.worker_limit||Math.min(auto,Math.ceil(pieces/4)));
  const {lo,hi,nw,delta}=p;
  ensure(stat||!p.linear||swim.supports_linear,'Reload Studio to load the linear solver.');
  check_quartic(p);
  const quartic=p.self_consistent==='quartic';
  if (Model.mori(p)) {
    ensure(Solver.supports_mori&&(!(p.temperature||quartic)||Solver.supports_mori_thermal),
      'Reload Studio with the current Mori spectrum solver.');
    config.resummation=p.resummation;
  }
  if (p.vertex_product||p.corrections) {
    ensure(Solver.supports_one_loop,'Reload Studio with the current nonlinear solver.');
    if (p.vertex_product) config.vertex_product=true;
    if (p.corrections) Object.assign(config,{corrections:p.corrections,tadpole:p.tadpole});
  }
  if (config.dipolar) {
    ensure(Solver.supports_dipoles,'Reload Studio with the current dipolar solver.');
    config.on_ewald=job.on_ewald;
  }
  ensure(stat||!config.pinning||swim.supports_pinning,'Reload Studio with the current pinning solver.');
  if (!stat) Object.assign(config,{lo,hi,nw,delta});
  if (stat) Object.assign(config,{
    observable:p.observable,
    rotations:(route||layout).group.map(d=>d.R),
    component:p.component??'perpendicular',moments:p.moments!==false,
    symmetrized:p.observable==='first_moment'&&!!p.symmetrized,
    include_bragg:p.observable==='equal_time'&&!!p.include_bragg
  });
  if (quartic) {
    ensure(stat||swim.supports_quartic,'Reload Studio with the current quartic solver.');
    Object.assign(config,quartic_options(p),{self_consistent:p.self_consistent});
    job.residuals=[];
    // Keep the original convergence curve even when reusing the solution.
    config.on_iteration=(i,r)=>{
      if (job.cancelled) return;
      job.residuals.push(r);
      job.on_iteration?.(i,r);
    };
  }
  const maximum=Math.min(available,job.worker_limit||auto);
  const ew=EwaldMemory.plan(m,config,maximum);
  const pool=ew&&!ew.hit&&Solver.prototype.ewald_block?
    Math.max(limit,Math.min(ew.total,maximum)):limit;
  const workers=[];
  job.close=()=>{for (const worker of workers) worker.close();};
  function start(size) {
    for (let i=0;i<size;i++) {
      try {workers.push(new Solver(i===0?config:{...config,on_iteration:undefined,on_ewald:undefined}));}
      catch (error) {
        if (!workers.length || error.name!=='QuotaExceededError') throw error;
        break;
      }
    }
    job.worker_count=workers.length;
  }
  try {
    start(pool);
    const table=await EwaldMemory.prepare(workers,ew,job);
    while (workers.length>limit) workers.pop().close();
    job.worker_count=workers.length;
    const sharing=quartic&&!!workers[0]?.prepare_quartic;
    if (sharing) job.reusing=QuarticMemory.matches(m,p,config.custom);
    await progress(0,count);
    job.allowed=[];
    if (sharing&&await QuarticMemory.prepare(workers,m,p,config,job,work.checks)===false) {
      job.close();workers.length=0;
      job.reusing=false;
      job.allowed=[];
      job.residuals=[];
      start(limit);
      if (table) for (const worker of workers) worker.use_ewald(table);
    }
    if (work.verify) {
      // A rejected snapshot or insufficient space to transfer it can
      // leave workers unprepared. Validate their independent cold starts.
      if (sharing&&job.allowed.length<workers.length) {
        const cold=await Promise.all(workers.slice(job.allowed.length).map(w=>
          w.prepare_quartic(undefined,work.checks,false)));
        for (const w of cold) job.allowed.push(w.allowed);
      }
      work=work.verify(job.allowed.length===workers.length?job.allowed:[]);
      if (work.count!==count) await progress(0,work.count);
    }
    const report=origin>=0?await prepare_bragg(workers,origin,work.count,progress,config,job):progress;
    const data=stat?await static_response(p,path,layout,tasks,workers,report,work):layout?await map_spectrum(p,layout,workers,progress,work):
      await path_spectrum(m,p,path,workers,progress,route.group,tasks,work,config.sectors?.length||1);
    if (config.rotation) data.rotation=config.rotation;
    if (job.bragg_reused) data.bragg_reused=true;
    if (ion&&!layout?.cell_weight) weight_measurement(m,p,data,ion);
    data.solves=work.count;
    data.requested_points=work.requested;
    if (layout?.phase_at) {
      data.cell_ties='lexicographic';
      data.cell_q='node';
    } else if (layout) data.interpolation_phase='node';
    if (work.reason) data.reuse_reason=work.reason;
    // Wasm memory grows but cannot shrink. Each worker's last reply
    // therefore records its peak heap capacity, including allocator slack.
    if (quartic) {
      if (stat&&!job.residuals.length) job.residuals=data.residuals;
      if (job.reusing) data.quartic_reused=true;
      if (job.diagnostics&&p.corrections) data.reference=job.diagnostics;
      ensure(job.residuals.at(-1)<=config.mf_tol,'Missing quartic convergence data. Reload Studio and retry.');
      data.residuals=Float64Array.from(job.residuals);
    }
    return {...data,worker_count:workers.length,worker_heaps:workers.map(w=>w.heap_bytes)};
  } finally {job.close();}
}
// A path keeps one set of overlay rows per domain, even when many
// columns or arms use the same representative tensor.
async function path_spectrum(m,p,path,workers,progress,group,tasks,work,sectors=1) {
  const branches=m.sites.length*sectors;
  const {nw}=p,n=path.x.length;
  const channels=Array.from({length:4},()=>new Float64Array(n*nw));
  const bands=()=>Array.from({length:branches*group.length},()=>new Float64Array(n));
  const modes=bands(),linear_modes=p.self_consistent==='quartic'?bands():null;
  const edges=[new Float64Array(n).fill(Infinity),new Float64Array(n).fill(-Infinity)];
  let onsets,y,expectations,resolvent_only;
  const take=reuse_tools.requests(work,null,i=>path_request(tasks[i]));
  function request(worker,i) {
    const {grid,uses,images}=take(i);
    return worker.point(grid,{projection:{uses,images,cells:true,path:true,neutron:p.channel==='neutron'}});
  }
  await solve_points(workers,work.count,request,point=>{
    y=point.ws;expectations??=point.expectations;resolvent_only||=point.resolvent_only;
    contract(point.projected,point);
    point.images.forEach((row,i)=>contract(row,point.image_bands[i]));
    function contract(row,overlay) {
      // Sort at each Q without assigning eigenvectors at crossings.
      const energies=Array.from(overlay.energies);
      if (sectors===1) energies.sort((a,b)=>a-b); // keep separate spiral branches through crossings
      if (linear_modes) Model.ensure(overlay.linear_energies?.length===branches,
        'Reload Swim to load the solver with linear comparison bands.');
      for (let k=0;k<row.length;) {
        const slot=row[k++],i=Math.floor(slot/group.length),j=slot%group.length;
        // Only intensities are averaged. Keep individual branches and
        // the outer edges of the union of the contributing continua.
        energies.forEach((e,b)=>modes[j*branches+b][i]=e);
        // The harmonic eigensolver already returns energies in ascending order.
        if (linear_modes) overlay.linear_energies.forEach((e,b)=>linear_modes[j*branches+b][i]=e);
        if (point.edges) {
          edges[0][i]=Math.min(edges[0][i],point.edges[0]);
          edges[1][i]=Math.max(edges[1][i],point.edges[1]);
        }
        if (point.onsets?.length>1) {
          const skip=group.length===1?1:0,bands=point.onsets.length-skip;
          onsets??=Array.from({length:group.length*bands},()=>new Float64Array(n));
          for (let b=0;b<bands;b++) onsets[j*bands+b][i]=point.onsets[b+skip];
        }
        for (let h=1;h<=3;h++) for (let w=0;w<nw;w++) channels[h][w*n+i]+=row[k++];
      }
    }
  },progress);
  for (let i=0;i<n*nw;i++) channels[0][i]=channels[1][i]+channels[2][i]+channels[3][i];
  return {...path,channels,y,modes,linear_modes,edges:resolvent_only?null:edges,onsets,expectations,resolvent_only};
}
// Partial bins carry only their overlap with the visible energy window.
function integrate_window({plan:p,channels,x,y},lo,hi) {
  return channels.map(row=>{
    const out=new Float64Array(x.length);
    for (let j=0;j<y.length;j++) {
      const width=Math.min(hi,y[j+1]??p.hi)-Math.max(lo,y[j]);
      if (width>0) for (let i=0;i<x.length;i++) out[i]+=width*row[j*x.length+i];
    }
    return out;
  });
}
// Count the sampled pixels, including zeros, before the display transform.
// Interpolate between ranks as in NumPy's percentile. Never sort a result in place.
function plane_colour_max(data,signed=false,other=null) {
  const values=new Float64Array(data.length+(other?.length??0));
  let n=0;
  for (const map of [data,other]) if (map) {
    for (const value of map) if (Number.isFinite(value)) values[n++]=signed?Math.abs(value):value;
  }
  if (!n) return 1;
  values.subarray(0,n).sort();
  const rank=.9*(n-1),i=Math.floor(rank),f=rank-i;
  const high=values[i]*(1-f)+values[Math.ceil(rank)]*f;
  // A sparse map (e.g. Bragg alone) can have a zero 90th percentile.
  const top=high>0?high:values[n-1];
  return top>0?Number(top.toPrecision(3)):1;
}

// Use one vote per momentum, so a narrow divergent mode cannot set the
// brightness of the entire spectrum. Only the map uses these colour limits.
function colour_limits(data,columns,signed=false,first=0,end=data.length/columns) {
  const peaks=new Float64Array(columns);
  for (let j=first;j<end;j++) for (let i=0;i<columns;i++) {
    const v=data[j*columns+i];
    if (Number.isFinite(v)) peaks[i]=Math.max(peaks[i],signed?Math.abs(v):v);
  }
  peaks.sort();
  const start=peaks.findIndex(v=>v>0);
  const peak=start<0?1:peaks[start+Math.floor(.6*(columns-start-1))];
  const top=Number(peak.toPrecision(3))||peak;
  return [signed?-top:0,top];
}
// Colour and tick positions share the same transform. The mixed channel
// crosses zero. Use an odd, piecewise scale with exactly linear central
// values and a matching slope where the logarithmic wings begin.
function intensity_scale(low,high,log,signed) {
  const knee=Math.max(Math.abs(low),Math.abs(high))*1e-4;
  const symlog=v=>Math.abs(v)<=knee?v/knee:Math.sign(v)*(1+Math.log(Math.abs(v)/knee));
  const symexp=v=>Math.abs(v)<=1?v*knee:Math.sign(v)*knee*Math.exp(Math.abs(v)-1);
  const forward=!log?v=>v:signed?symlog:Math.log;
  const inverse=!log?v=>v:signed?symexp:Math.exp;
  const base=forward(low),span=forward(high)-base;
  return {
    position:v=>v<=low?0:v>=high?1:(forward(v)-base)/span,
    // Curves are clipped by the axes, so retain their off-screen coordinates.
    coordinate:v=>(forward(v)-base)/span,
    tick:t=>t===0?low:t===1?high:inverse(base+t*span)
  };
}

// Both the live cut and its printed version use this axis. The scale
// mode follows the map, but clipping the map never clips a peak in the cut.
function cut_axis([low,high],log,signed) {
  signed=log&&(signed||low<0);
  const positive=log&&!signed;
  if (positive&&low===0) low=Math.max(Number.MIN_VALUE,Number((high*1e-4).toPrecision(3)));
  const scale=intensity_scale(low,high,log,signed);
  // Zero has no finite logarithm. Place it at the bottom edge without
  // changing the sample, the cursor readout or the energy integral.
  const position=v=>positive&&v<=0?0:scale.coordinate(v);
  function log_ticks(factor,count) {
    // Prefer whole decades in the displayed intensity unit. Reserve space
    // for the two endpoint labels, including on short exported cuts.
    const a=low*factor,b=high*factor,marks=[a,b];
    const add=v=>{
      if (v<=a||v>=b) return;
      const y=position(v/factor);
      if (marks.every(t=>Math.abs(position(t/factor)-y)>=.8/count)) marks.push(v);
    };
    add(0);
    const peak=Math.max(Math.abs(a),Math.abs(b));
    const start=Math.max(Number.MIN_VALUE,signed?peak*1e-4:a);
    const last=Math.ceil(Math.log10(start));
    for (let e=Math.floor(Math.log10(peak));Number.isFinite(e)&&e>=last;--e) {
      const v=10**e;
      add(v);if (signed) add(-v);
    }
    if (marks.length===2) axis_ticks(a,b,count).forEach(add);
    return marks.sort((x,y)=>x-y);
  }
  return {limits:[low,high],log,signed,positive,position,log_ticks};
}

// Use a shared vertical scale while stepping along Q. If a few columns
// have exceptionally large peaks, keep the other traces readable. Passing
// a column explicitly fits that one trace, including its full signed range.
function cut_limits(arrays,columns,first,end,column=null) {
  const n=column===null?columns:1;
  const up=new Float64Array(n),down=new Float64Array(n);
  for (const a of arrays) for (let k=first;k<end;k++) {
    const base=k*columns+(column??0);
    for (let i=0;i<n;i++) {
      const v=a[base+i];
      if (v>up[i]) up[i]=v;
      if (-v>down[i]) down[i]=-v;
    }
  }
  function bound(peaks) {
    peaks.sort();
    const start=peaks.findIndex(v=>v>0);
    if (start<0) return 0;
    const typical=peaks[start+Math.floor(.85*(n-1-start))];
    const peak=peaks[n-1]>2*typical?typical:peaks[n-1];
    const unit=10**(Math.floor(Math.log10(peak))-1);
    return Number((Math.ceil(1.05*peak/unit)*unit).toPrecision(3));
  }
  const lower=bound(down),upper=bound(up);
  if (!lower && !upper) return [0,1];
  return [lower>upper*1e-10?-lower:0,upper];
}
if (typeof module!=='undefined') module.exports={EwaldMemory,ion_key,active_factor,magnetic_weight,weight_measurement,static_plan,is_static,line_result,powder_integral,cubic_bond,quartic_options,largest_basis,worker_settings,solve_points,intensity_scale,cut_axis,cut_limits,defaultPlan,change_geometry,boundary_plan,slab_path,validatePlan,grid_bytes,max_grid,check_grid,check_map,plane_sampling,map_layout,map_spectrum,integrate_window,waypoint_grid,path_layout,pathSamples,distance_edges,axis_ticks,solver_input,gaussian_input,spectrumRun,colour_limits,plane_colour_max};
