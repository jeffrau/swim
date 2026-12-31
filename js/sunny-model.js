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
        worker.postMessage({id:start,project:start?undefined:m,qs:queries.slice(start,start+32),channel:p.channel});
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
return {pack,juliaSource,checkSunnyOrder,spectrum};
})();
