"use strict";
// Integer rows B give the new translations B A. The corresponding reciprocal
// coordinates are B h, so a saved path still samples the same physical Q.
const Supercell=(()=>{
const M=typeof module!=='undefined'?require('./model.js'):Model;
const {add,sub,mul,dot,cross,norm,cartesian,identity,clone,ensure}=M;
const zero=[0,0,0];
const mod=(x,n)=>((x%n)+n)%n;
const clean=x=>Math.abs(x-Math.round(x))<1e-11?Math.round(x)||0:x;
const too_large='Even one momentum and two energies for this supercell exceed the wasm32 address space.';

function repeats(counts,budget) {
  ensure(counts.every(n=>Number.isSafeInteger(n)&&n>0),'Use positive integer repeats.');
  const [a,b,c]=counts;
  ensure(a*b*c<=budget,too_large);
  const reps=[];
  for(let k=0;k<c;k++) for(let j=0;j<b;j++) for(let i=0;i<a;i++) reps.push([i,j,k]);
  const index=([x,y,z])=>mod(x,a)+a*(mod(y,b)+b*mod(z,c));
  return {rows:identity.map((v,i)=>mul(v,counts[i])),reps,index};
}

// For k=p/N the magnetic translations are precisely those with p·t=0 mod N.
// Add translations along each primitive axis until its next multiple belongs
// to the subgroup already covered. The product of diagonal periods is N.
function commensurate(cell,k,budget) {
  let n=1;
  while (n<=budget&&!k.every(x=>Math.abs(x*n-Math.round(x*n))<1e-9)) n++;
  ensure(n<=budget,'Enter a commensurate vector whose supercell fits in wasm32. Fractions such as 1/3 work.');
  const p=mul(k,n).map(x=>mod(Math.round(x),n));
  const index=t=>mod(dot(p,t),n);
  const images=new Map([[0,zero]]),rows=[];
  for (const e of identity) {
    let r=1;
    while (!images.has(index(mul(e,r)))) r++;
    rows.push(sub(mul(e,r),images.get(index(mul(e,r)))));
    const known=[...images.values()];
    for(let j=1;j<r;j++) for(const base of known) {
      const t=add(base,mul(e,j));
      images.set(index(t),t);
    }
  }
  ensure(images.size===n,'Unable to resolve the ordering period.');
  // Shorten long oblique basis vectors by whole rows. This preserves the
  // lattice and its handedness, e.g. a square (½,½) order becomes √2 × √2.
  for (;;) {
    let changed=false;
    for(let i=0;i<cell.dimension;i++) for(let j=0;j<cell.dimension;j++) if(i!==j) {
      const u=cartesian(cell,rows[i]),v=cartesian(cell,rows[j]);
      const next=sub(rows[i],mul(rows[j],Math.round(dot(u,v)/dot(v,v))));
      if (norm(cartesian(cell,next))<norm(u)*(1-1e-10)) {rows[i]=next;changed=true;}
    }
    if (!changed) break;
  }
  return {rows,index,reps:Array.from({length:n},(_,i)=>images.get(i))};
}

function geometry(m,mode,v) {
  const d=m.cell.dimension;
  ensure(m.sites.length,'Add a site before enlarging the cell.');
  ensure(M.triple(v),'Enter three finite components.');
  const ceiling=typeof module!=='undefined'?require('./scattering.js').largest_basis():largest_basis();
  const budget=Math.floor(ceiling/m.sites.length);
  const periodic=v.map((x,i)=>i<d?x:mode==='repeat'?1:0);
  return mode==='repeat'?repeats(periodic,budget):commensurate(m.cell,periodic,budget);
}
function rotate(v,axis,phase,n) {
  if (!phase) return [...v];
  if (n===2) return mul(v,-1);
  const u=M.unit(axis),angle=2*Math.PI*phase/n,c=Math.cos(angle);
  return add(add(mul(v,c),mul(cross(u,v),Math.sin(angle))),mul(u,(1-c)*dot(u,v))).map(x=>Math.abs(x)<1e-14*norm(v)?0:x);
}
function build(m,{rows,reps,index},axis) {
  ensure(!m.symmetry,'Expand the crystallographic orbits first.');
  const n=reps.length,ns=m.sites.length;
  ensure(n>1,'Choose a period larger than the current cell.');
  if (axis && n>2) ensure(norm(axis)>1e-12&&Number.isFinite(norm(axis)),'Choose a nonzero rotation axis.');
  const cell={dimension:m.cell.dimension,vectors:rows.map(row=>cartesian(m.cell,row))};
  if (m.cell.open) cell.open=[...m.cell.open];
  const dual=M.reciprocal({vectors:rows});
  const convert=t=>dual.map(r=>clean(dot(r,t)));
  const offsets=[],sites=[];
  for (const [i,t] of reps.entries()) for (const s of m.sites) {
    const position=convert(add(s.position,t)),offset=position.map((x,k)=>k<cell.dimension?Math.floor(x):0);
    offsets.push(offset);
    const next=clone(s);
    next.position=sub(position,offset);
    if (axis) next.order=rotate(s.order,axis,i,n);
    next.name=s.name+'·'+(i+1);
    sites.push(next);
  }
  const groups=m.groups.map(g=>{
    const links=[];
    for (const [i,t] of reps.entries()) for(const l of g.links) {
      const target=add(t,l.shift),j=index(target);
      const a=i*ns+l.a,b=j*ns+l.b;
      // Both sites were wrapped separately into the enlarged cell.
      const shift=add(convert(sub(target,reps[j])),sub(offsets[b],offsets[a]));
      links.push({a,b,shift});
    }
    return {...g,J:clone(g.J),links};
  });
  const expanded={...m,cell,sites,groups};
  delete expanded.source_symmetry;
  return M.validate(expanded);
}
function remapPlan(plan,rows) {
  const next=clone(plan);
  const q=v=>rows.map(row=>dot(row,v));
  next.path=plan.path.map(([title,...h])=>[title,...q(h)]);
  delete next.boundary_paths;
  delete next.boundary_planes;
  if (plan.plane.basis!=='cartesian')
    for(const key of ['origin','u','v']) next.plane[key]=q(plan.plane[key]);
  return next;
}
return {geometry,build,remapPlan};
})();
if (typeof module!=='undefined') module.exports=Supercell;
