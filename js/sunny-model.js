"use strict";
const SunnyModel=(()=>{
// Takes a Swim Studio 0.7 version-3 project or a bare materialized model.
// Use the original editor validation and one-entry-per-bond iterator.
function pack(project) {
  if(!project || typeof project!=='object')throw Error("Expected a Swim model.");
  if ((project.model||project).spiral) throw Error('Sunny cannot use rotating frames. Choose Swim or remove the spiral.');
  if(project.model && project.version!==3)throw Error("Choose a version 3 Swim project.");
  const source=project.model||project;
  if(!Array.isArray(source.sites)||source.sites.length<1||source.sites.length>32)throw Error("Use 1–32 sites.");
  // Studio retains the cutoff when dipoles are switched off. Reject active
  // settings and legacy flags, without rejecting a disabled configuration.
  if ([project.plan?.dipolar,source.dipolar,source.ewald].some(d=>d && d.enabled!==false))
    throw Error("Sunny does not support long-range dipoles. Turn them off in Exchanges.");
  const m=Model.validate(Model.clone(source));
  if(!Number.isSafeInteger(2*m.spin)||m.spin>10000)throw Error("Sunny requires integer or half-integer spin for this adapter.");
  const sites=m.sites,n=sites.length;
  const cell=Model.momentum_cell(m.cell);
  const lat=cell.vectors.map(r=>r.slice());
  const positions=sites.map(s=>Model.fractional(cell,Model.cartesian(m.cell,s.position)));
  // Pad each omitted direction to avoid accidental periodic coincidences.
  // Scale its momentum by the same factor so that phases and lab Q agree.
  const pad=[1,1,1];
  for(let i=0;i<3;i++){
    if(i>=m.cell.dimension || m.cell.open?.[i]){
      pad[i]=2+2*Math.max(...positions.map(r=>Math.abs(r[i])));
      lat[i]=lat[i].map(x=>x*pad[i]);
      for(const pos of positions)pos[i]=pos[i]/pad[i]+0.5;
    }
  }
  const images=positions.map(r=>r.map(x=>Math.floor(x+1e-12)));
  if(Model.dot(lat[0],Model.cross(lat[1],lat[2]))<=0)throw Error("Use a right-handed cell for this adapter.");
  const values=lat.flat().map(x=>x*m.units);
  const col=M=>Model.transpose(M).flat();
  for(let i=0;i<n;i++){
    const s=sites[i];
    values.push(...positions[i].map((x,k)=>x-images[i][k]),...col(s.frame),...Model.unit(s.order),...s.field,...col(s.anisotropy||Model.matrix(0)));
  }
  let nb=0;
  for(const {link:l,J} of Model.exchanges(m)){
    if(++nb>16384)throw Error("The adapter allows 16,384 bonds.");
    const t=l.shift.map((x,k)=>x+images[l.b][k]-images[l.a][k]);
    if(!t.every(Number.isSafeInteger))throw Error("Bond shift is out of range.");
    values.push(l.a,l.b,...t,...col(J));
  }
  if(!values.every(Number.isFinite))throw Error("The input contains invalid numbers.");
  return {n,nb,spin:m.spin,name:m.name,dim:m.cell.dimension,values,pad};
}

// Only emit validated numeric data and static code. No strings from the input
// file (names, notes, etc.) are ever spliced into executable Julia.
function juliaSource({n,nb,spin,values:v,pad}){
  const f=x=>Number.isInteger(x)&&Math.abs(x)<1e21 ? x+".0" : String(x);
  const vec=o=>"["+v.slice(o,o+3).map(f).join(", ")+"]";
  const mat=o=>"["+[0,1,2].map(r=>[0,3,6].map(c=>f(v[o+r+c])).join(" ")).join("; ")+"]";
  const sites=Array.from({length:n},(_,i)=>9+27*i);
  const lines=["using Sunny","# Sunny 0.9.2 model. Set regularization=0 for a gapped linear calculation.","# Expanded Swim magnetic cell in angstroms. No further symmetry expansion.",
    "# To use Swim reciprocal coordinates, multiply componentwise by ["+pad.map(f).join(", ")+"].",
    "let","    positions = ["+sites.map(vec).join(", ")+"]","    cr = Crystal("+mat(0)+", positions, 1)",
    "    @assert all(isapprox.(cr.positions, positions, atol=1e-9))",
    "    sys = System(cr, [",...sites.map((o,i)=>"        "+(i+1)+" => Moment(s="+f(spin)+", g="+mat(o+3)+"),"),
    "    ], :dipole_uncorrected; seed=42)","", "    # Preserve the supplied order and reverse the Zeeman sign convention."];
  for(const [i,o] of sites.entries()){
    const site="(1,1,1,"+(i+1)+")";
    lines.push("    set_dipole!(sys, "+vec(o+12)+", "+site+")",
      "    set_field_at!(sys, -"+vec(o+15)+", "+site+")");
    const K=v.slice(o+18,o+27);
    const entries=K.map((x,j)=>x?"("+((j%3)+1)+","+Math.floor(j/3+1)+","+f(x)+")":"").filter(Boolean);
    if(entries.length)lines.push("    set_onsite_coupling!(sys, S -> sum(t*S[a]*S[b] for (a,b,t) in ["+entries.join(", ")+"]), "+(i+1)+")");
  }
  if(nb)lines.push("","    # Each physical bond appears once.");
  for(let j=0;j<nb;j++){
    const o=9+27*n+14*j;
    lines.push("    set_exchange!(sys, "+mat(o+5)+", Bond("+(v[o]+1)+", "+(v[o+1]+1)+", ["+v.slice(o+2,o+5).join(", ")+"]))");
  }
  return [...lines,"    sys","end",""].join("\n");
}

// Check the same torque as Studio, including both endpoints of self-images.
// A non-stationary state can still yield positive frequencies.
function checkSunnyOrder(m) {
  const u=m.sites.map(s=>Model.unit(s.order));
  const product=(M,x)=>M.map(r=>Model.dot(r,x));
  const h=m.sites.map(s=>Model.mul(product(Model.transpose(s.frame),s.field),1/m.spin));
  for (const {link:{a,b},J} of Model.interactions(m)) {
    h[a]=Model.sub(h[a],product(J,u[b]));
    h[b]=Model.sub(h[b],product(Model.transpose(J),u[a]));
  }
  h.forEach((v,i)=>Model.ensure(Model.norm(Model.cross(v,u[i]))<=1e-8*Math.max(1,Model.norm(v)),
    'The supplied order is not stationary. Use Find minimum in Magnetic order.'));
}

// The path already carries exact lifted magnetic-cell indices. Do not fold
// them into one zone: the basis phase and neutron projector would change.
async function spectrum(m,p,job,progress) {
  if (!p.linear) return loopSpectrum(m,p,job,progress);
  const path=pathSamples(m,p),L=Model.grid_lengths(m,p),queries=[],seen=new Map();
  function query(q) {
    const key=q.join(',');
    if (!seen.has(key)) {
      seen.set(key,queries.length);
      queries.push(Model.grid_rlu(q,L));
    }
    return seen.get(key);
  }
  const indices=path.points.map(q=>[query(q),query(q.map(x=>-x))]);
  job.requested=queries.length;
  const poles=[];
  Model.ensure(globalThis.sunny_worker_source,'Reload Studio with the current Sunny worker.');
  const url=URL.createObjectURL(new Blob([globalThis.sunny_worker_source],{type:'text/javascript'}));
  let worker,reject;
  job.close=()=>{worker?.terminate();reject?.(Error('Calculation stopped.'));};
  try {
    worker=new Worker(url);
    for (let start=0;start<queries.length;start+=32) {
      await progress(start,queries.length);
      const reply=await new Promise((resolve,fail)=>{
        reject=fail;
        worker.onmessage=({data})=>data.error?fail(Error(data.error)):resolve(data);
        worker.onerror=e=>fail(Error(e.message||'Sunny requires a browser with WebAssembly GC support.'));
        worker.postMessage({id:start,project:start?undefined:m,qs:queries.slice(start,start+32),channel:p.channel,pinning:p.pinning});
      });
      reject=null;
      poles.push(...reply.bands);
    }
  } finally {job.close();URL.revokeObjectURL(url);}
  const {lo,hi,nw,delta}=p,n=indices.length;
  const y=Float64Array.from({length:nw},(_,i)=>lo+i*((hi-lo)/nw));
  const modes=m.sites.map(()=>new Float64Array(n));
  const pole_weights=m.sites.map(()=>new Float64Array(n));
  const total=new Float64Array(n*nw);
  // T=0 retarded response, using the actual opposite-Q poles even for
  // nonreciprocal magnets. The unit and form-factor conversions stay shared.
  const line=(x,w)=>w*(delta/Math.PI)/(x*x+delta*delta);
  for (let i=0;i<n;i++) {
    const [positive,negative]=indices[i].map(j=>poles[j]);
    for (let k=0;k<modes.length;k++) {
      const [e,w]=positive[k],[em,wm]=negative[k];
      modes[k][i]=e;
      pole_weights[k][i]=w;
      for (let j=0;j<nw;j++) if (y[j]>=0)
        total[j*n+i]+=line(y[j]-e,w)-line(y[j]+em,wm);
    }
    if ((i+1)%64===0) await progress(queries.length-1,queries.length);
  }
  const data={...path,y,modes,pole_weights,channels:[total,total.slice(),new Float64Array(total.length),new Float64Array(total.length)],
    worker_count:1,solves:queries.length,requested_points:queries.length,backend:'sunny',backend_version:'0.9.2'};
  const ion=active_factor(p,m);
  if (ion) weight_measurement(m,p,data,ion);
  Model.ensure(total.every(Number.isFinite),'Non-finite Sunny spectrum. Check the order and energy settings.');
  await progress(queries.length,queries.length);
  return data;
}
// A Sunny grid controls both the loop sums and Studio's path sampling.
// Use one grid point in every padded or open direction.
function loopSettings(m,p) {
  const check=Model.ensure;
  check(p&&!p.linear&&p.mode==='inelastic'&&p.kind==='path'&&(!p.observable||p.observable==='dynamic'),
    'Sunny one-loop supports nonlinear inelastic paths only.');
  check(!p.temperature&&!p.domains&&(!p.statistics||p.statistics==='quantum'),
    'Choose a single quantum domain at zero temperature.');
  check(!p.self_consistent&&!p.vertex_product&&(!p.resummation||p.resummation==='dyson')&&!p.refine_green,
    'Sunny one-loop cannot be combined with Swim response options.');
  check(['trace','neutron'].includes(p.channel),'Choose neutron or trace.');
  const grid=[...Model.grid_lengths(m,p),1,1].slice(0,3);
  regularization(m,p);
  const step=(p.hi-p.lo)/p.nw;
  check(Number.isInteger(p.nw)&&p.nw>=2&&p.nw<=4096&&Number.isFinite(step)&&step>0&&
    Number.isFinite(p.delta)&&p.delta>0,'Use 2–4096 energies and positive broadening.');
  const N=grid.reduce((a,b)=>a*b,1);
  check(grid.every(x=>Number.isSafeInteger(x)&&x>0)&&N<=65536,
    'Reduce the grid for this Sunny one-loop preview (65,536 grid points maximum).');
  return {grid,step};
}

// The one-loop script is a complete numerical replay on the pinned Julia
// branch. Keep the model-only export independent of a valid calculation.
function loopSource(m,p) {
  const packed=pack(m);
  checkSunnyOrder(m);
  const {grid,step}=loopSettings(m,p),path=pathSamples(m,p);
  const qs=path.points.map(q=>Model.grid_rlu(q,grid).map((v,i)=>v*packed.pad[i]));
  const weight=new Float64Array(qs.length).fill(1),ion=active_factor(p,m);
  if(ion) weight_measurement(m,p,{...path,y:[0],channels:[weight]},ion);
  const model=juliaSource(packed).replace(/^# Sunny 0\.9\.2.*$/m,
    '# SunnySuite/Sunny.jl corrections d3a779fbcac47376d2edba5cfbcb36e8e56b9e15').replace('\nlet\n','\nsys = let\n');
  return model+[
    'using LinearAlgebra',
    juliaTheory(packed,p),
    'qs = '+JSON.stringify(qs),
    'energies = range(Float64('+Number(p.lo)+'); step='+step+', length='+p.nw+')',
    'grid = ('+grid.join(', ')+')',
    'η = '+p.delta,
    'res = Sunny.corrected_channels(swt, qs, :one_loop; energies, η, grid)',
    '# T = 0 occupation and the selected ion weight at each physical Q',
    'scale = (sign.(energies) .+ 1) ./ 2 .* transpose('+JSON.stringify(Array.from(weight))+')',
    'TT, LL, TL = (res.transverse .* scale, res.direct .* scale, res.cross .* scale)',
    '# Follow Sunny.corrected_intensities(mark_breakdown=true) for every plotted channel.',
    'for data in (TT, LL, TL)',
    '    data[abs.(energies) .<= η, res.breakdown] .= NaN',
    'end',
    'intensity = TT + LL + TL',''].join('\n');
}

async function loopSpectrum(m,p,job,progress) {
  loopSettings(m,p);
  const path=pathSamples(m,p),L=Model.grid_lengths(m,p);
  const {lo,hi,nw}=p,n=path.points.length,l=m.sites.length;
  const y=Float64Array.from({length:nw},(_,i)=>lo+i*((hi-lo)/nw));
  const modes=m.sites.map(()=>new Float64Array(n));
  const channels=Array.from({length:4},()=>new Float64Array(n*nw));
  const breakdown=[];
  const src=globalThis.sunny_loop_worker_source;
  Model.ensure(src,'Reload Studio with the current Sunny one-loop worker.');
  const url=URL.createObjectURL(new Blob([src],{type:'text/javascript'}));
  let worker,reject;
  job.requested=n;
  job.close=()=>{worker?.terminate();reject?.(Error('Calculation stopped.'));};
  try {
    worker=new Worker(url);
    for(let i=0;i<n;i++) {
      await progress(i,n);
      const {columns:[column],breakdown:flagged}=await new Promise((resolve,fail)=>{
        reject=fail;
        worker.onmessage=({data})=>data.error?fail(Error(data.error)):resolve(data);
        worker.onerror=e=>fail(Error(e.message||'Sunny requires WebAssembly GC support.'));
        worker.postMessage({id:i,project:i?undefined:m,plan:i?undefined:p,qs:[Model.grid_rlu(path.points[i],L)]});
      });
      reject=null;
      if(flagged.length)breakdown.push(i);
      for(let k=0;k<l;k++)modes[k][i]=column[l-1-k];
      for(let j=0;j<nw;j++) {
        const t=j*n+i;
        for(let a=1;a<=3;a++) channels[a][t]=column[l+3*j+a-1];
        channels[0][t]=channels[1][t]+channels[2][t]+channels[3][t];
      }
    }
  } finally {job.close();URL.revokeObjectURL(url);}
  const data={...path,y,modes,channels,worker_count:1,solves:n,requested_points:n,
    backend:'sunny',backend_version:'corrections d3a779f'};
  const ion=active_factor(p,m);
  if(ion)weight_measurement(m,p,data,ion);
  Model.ensure(channels[0].every(Number.isFinite),'Non-finite Sunny one-loop spectrum.');
  // Match Sunny.corrected_intensities. Only the flagged energy window
  // is missing. Preserve all other values, including their signs.
  if(breakdown.length) {
    data.breakdown=breakdown;
    for(let j=0;j<nw;j++) if(Math.abs(y[j])<=p.delta)
      for(const i of breakdown) for(const channel of channels) channel[j*n+i]=NaN;
  }
  await progress(n,n);
  return data;
}


// Pinning is specified per spin. Add Sη to the local boson diagonal.
// This avoids inverting a site's moment map, which may be singular.
function regularization(m,p) {
  const shift=m.spin*(p?.pinning??0);
  Model.ensure(Number.isFinite(shift)&&shift>=0,'Pinning must be a finite nonnegative energy.');
  return shift;
}
function juliaTheory(a,p) {
  const measure=p.channel==='trace'?'ssf_trace(sys)':
    'ssf_custom(sys) do q, ssf\n    v = iszero(q) ? [1.,0.,0.] : normalize(q)\n    tr(real(ssf)) - dot(v, real(ssf), v)\nend';
  return 'measure = '+measure+'\nswt = SpinWaveTheory(sys; measure, regularization='+regularization(a,p)+')';
}
function source(m,p) {
  if(p&&!p.linear) return loopSource(m,p);
  const a=pack(m),code=juliaSource(a);
  if(!p?.pinning) return code;
  return code.replace('Set regularization=0 for a gapped linear calculation.', 'Order pinning is applied in spin space.')
    .replace('\nlet\n','\nsys = let\n')+
    'using LinearAlgebra\n'+juliaTheory(a,p)+'\n';
}
return {pack,juliaSource,source,regularization,checkSunnyOrder,loopSettings,spectrum};
})();
