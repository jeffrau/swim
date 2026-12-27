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
// Keep simulation.cpp's torque scaling. Include every nonzero link, as in
// the spectrum bridge's stationarity check.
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
  // Nonlinear conjugate gradients on the product of unit spheres. The
  // tangent projection keeps spin lengths fixed, and the local exchange
  // and field scales precondition the gradient without changing the energy.
  const vector=()=>new Float64Array(u.length);
  const tangent=vector(),direction=vector(),trial=vector(),delta=vector();
  const radial=new Float64Array(scale.length);
  // Hessian of the ambient quadratic energy, minus the radial part of
  // the gradient for the unit-length constraint.
  function curvature(v) {
    let c=0;
    for (let i=0;i<v.length;i+=3) c-=radial[i/3]*(v[i]**2+v[i+1]**2+v[i+2]**2);
    for (const {a,b,J} of bonds) {
      for (let i=0;i<3;i++) for (let j=0;j<3;j++) c+=2*v[a+i]*J[3*i+j]*v[b+j];
    }
    return c;
  }
  function advance(slope) {
    const c=curvature(direction);
    let max=0;
    for (let i=0;i<u.length;i+=3)
      max=Math.max(max,Math.hypot(direction[i],direction[i+1],direction[i+2]));
    // Bound the largest rotation by 45 degrees, including negative curvature.
    let t=c>0?Math.min(-slope/c,1/max):1/max;
    for (;t*max>=Number.EPSILON;t*=.5) {
      let linear=0;
      for (let i=0;i<u.length;i+=3) {
        const x=u[i]+t*direction[i],y=u[i+1]+t*direction[i+1],z=u[i+2]+t*direction[i+2];
        const length=Math.hypot(x,y,z);
        trial[i]=x/length;trial[i+1]=y/length;trial[i+2]=z/length;
        // Evaluate trial - u without losing a tiny spin rotation to rounding.
        for (let k=i;k<i+3;k++) {
          delta[k]=(t*direction[k]+(1-length)*u[k])/length;
          linear+=tangent[k]*delta[k];
        }
      }
      // Use the exact energy change in the Armijo test. For each spin
      // u·delta = -|delta|²/2, so near a minimum we can still resolve the
      // small change without subtracting two almost equal cell energies.
      if (linear+.5*curvature(delta)<=1e-4*t*slope) {
        u.set(trial);
        return true;
      }
    }
    return false;
  }
  let best,initial_energy;
  const slack=64*Number.EPSILON*scale.reduce((a,b)=>a+b,0);
  for (let start=0;start<starts;start++) {
    progress(start,starts);
    initialize(start);
    let prev=0;
    direction.fill(0);
    for (let iteration=0;iteration<=max_iter;iteration++) {
      gradient();
      if (!iteration && !start) initial_energy=energy();
      let residual=0,sq=0,change=0,slope=0;
      for (let i=0;i<u.length;i+=3) {
        const weight=scale[i/3];
        if (!weight) continue;
        const x=u[i],y=u[i+1],z=u[i+2];
        radial[i/3]=x*g[i]+y*g[i+1]+z*g[i+2];
        const tx=y*g[i+2]-z*g[i+1],ty=z*g[i]-x*g[i+2],tz=x*g[i+1]-y*g[i];
        residual=Math.max(residual,Math.hypot(tx,ty,tz)/weight);
        // Transport the previous direction to this tangent plane. The new
        // gradient is tangent, so its dot product projects the old one too.
        const normal=x*direction[i]+y*direction[i+1]+z*direction[i+2];
        const gx=ty*z-tz*y,gy=tz*x-tx*z,gz=tx*y-ty*x;
        for (let k=i;k<i+3;k++) {
          const h=k===i?gx:k===i+1?gy:gz;
          direction[k]-=normal*u[k];
          slope+=h*direction[k];
          change+=h*(h-tangent[k])/weight;
          tangent[k]=h;
          sq+=h*h/weight;
        }
      }
      if (!Number.isFinite(residual)) throw Error('Nonfinite torque. Check the model parameters.');
      const converged=residual<=tol;
      if (!converged && iteration<max_iter) {
        // Polak–Ribière+ with a restart if conjugacy loses descent.
        let beta=prev?Math.max(0,change/prev):0;
        if (beta*slope>=sq) beta=0;
        for (let i=0;i<u.length;i+=3) if (scale[i/3])
          for (let k=i;k<i+3;k++) direction[k]=beta*direction[k]-tangent[k]/scale[i/3];
        prev=sq;
        if (advance(beta*slope-sq)) continue;
      }
      const value=energy();
      // An unfinished trajectory cannot be sent to the spectrum solver.
      if (!best || (converged && !best.converged) ||
          (converged===best.converged && value<best.energy-slack))
        best={initial_energy,energy:value,order:Array.from(u),start,iteration,residual,converged};
      break;
    }
  }
  return best;
}
if (typeof module!=='undefined') module.exports={classical_cell,minimize_order};
