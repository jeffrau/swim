"use strict";
// One editor link represents a pair of directed native terms. The cell is
// periodic, so a translated endpoint uses the same local spin as its basis site.
function classical_cell(model) {
  const {spin}=model;
  const M=typeof module!=='undefined'?require('./model.js'):Model;
  const order=model.sites.flatMap(s=>M.unit(s.order));
  const field=model.sites.flatMap(s=>M.transpose(s.frame).map(v=>-spin*M.dot(v,s.field)));
  const scale=model.sites.map((_,i)=>Math.hypot(...field.slice(i*3,i*3+3)));
  const bonds=[];
  for (const g of model.groups) for (const link of g.links) {
    if (M.cut_bond(model.cell,link)) continue;
    const J=M.matrix(model.symmetry?link.J:g.J).flat().map(x=>x*spin*spin);
    const weight=Math.hypot(...J);
    if (!weight) continue;
    const {a,b}=link;
    scale[a]+=weight;
    scale[b]+=weight;
    bonds.push({a:a*3,b:b*3,J});
  }
  M.ensure(order.length && scale.every(Number.isFinite),'Check the fields, exchange energies and spin length.');
  return {order,field,scale,bonds};
}

// Self-contained so the same code can run in a local blob worker and in tests.
// Follow simulation.cpp's scaled, tangent-plane torque update. Include every
// nonzero link, as in the spectrum bridge's stationarity check.
function minimize_order({order,field,scale,bonds},progress=()=>{},starts=5,max_iter=10000,tol=1e-14) {
  const u=Float64Array.from(order),g=new Float64Array(u.length);
  function gradient() {
    g.set(field);
    for (const {a,b,J} of bonds) {
      // Both contributions are needed even when a and b name the same spin.
      for (let i=0;i<3;i++) for (let j=0;j<3;j++) {
        const v=J[3*i+j];
        g[a+i]+=v*u[b+j];
        g[b+j]+=v*u[a+i];
      }
    }
  }
  function energy() {
    let value=0;
    for (let i=0;i<u.length;i++) value+=.5*u[i]*(g[i]+field[i]);
    if (!Number.isFinite(value)) throw Error('Nonfinite classical energy.');
    return value;
  }
  // A collinear maximum can have zero torque. Use the supplied order first,
  // then a nearby perturbation and independent reproducible directions.
  let seed=19;
  function random() {
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    return seed/4294967296;
  }
  function initialize(start) {
    u.set(order);
    if (!start) return;
    for (let i=0;i<u.length;i+=3) {
      if (!scale[i/3]) continue;
      const z=random()*2-1,r=Math.sqrt(1-z*z),phi=2*Math.PI*random();
      const v=[r*Math.cos(phi),r*Math.sin(phi),z];
      for (let k=0;k<3;k++) u[i+k]=start===1?u[i+k]+.08*v[k]:v[k];
      const length=Math.hypot(u[i],u[i+1],u[i+2]);
      for (let k=0;k<3;k++) u[i+k]/=length;
    }
  }
  let best,initial_energy;
  const step=new Float64Array(u.length);
  for (let start=0;start<starts;start++) {
    progress(start,starts);
    initialize(start);
    for (let iteration=0;iteration<=max_iter;iteration++) {
      gradient();
      if (!iteration && !start) initial_energy=energy();
      let residual=0;
      for (let i=0;i<u.length;i+=3) {
        const weight=scale[i/3];
        if (!weight) continue;
        const x=u[i],y=u[i+1],z=u[i+2];
        const tx=y*g[i+2]-z*g[i+1],ty=z*g[i]-x*g[i+2],tz=x*g[i+1]-y*g[i];
        step[i]=(ty*z-tz*y)/weight;
        step[i+1]=(tz*x-tx*z)/weight;
        step[i+2]=(tx*y-ty*x)/weight;
        residual=Math.max(residual,Math.hypot(step[i],step[i+1],step[i+2]));
      }
      if (!Number.isFinite(residual)) throw Error('Nonfinite torque. Check the model parameters.');
      if (residual<=tol || iteration===max_iter) {
        const value=energy(),converged=residual<=tol;
        const slack=64*Number.EPSILON*scale.reduce((a,b)=>a+b,0);
        if (!best || value<best.energy-slack ||
            (Math.abs(value-best.energy)<=slack && converged && !best.converged)) {
          best={initial_energy,energy:value,order:Array.from(u),start,iteration,residual,converged};
        }
        break;
      }
      for (let i=0;i<u.length;i+=3) {
        const x=u[i]-step[i],y=u[i+1]-step[i+1],z=u[i+2]-step[i+2],r=Math.hypot(x,y,z);
        u[i]=x/r;u[i+1]=y/r;u[i+2]=z/r;
      }
    }
  }
  return best;
}
if (typeof module!=='undefined') module.exports={classical_cell,minimize_order};
