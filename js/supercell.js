"use strict";
// Integer rows B give the new translations B A. The corresponding reciprocal
// coordinates are B h, so a saved path still samples the same physical Q.
const Supercell=(()=>{
const M=typeof module!=='undefined'?require('./model.js'):Model;
const {mul,dot,norm,clone,ensure}=M;
const too_large='Even one momentum and two energies for this supercell exceed the wasm32 address space.';

function geometry(m,mode,v) {
  ensure(!m.spiral,'Remove the spiral before changing the supercell.');
  const S=typeof module!=='undefined'?require('./symmetry.js'):Symmetry;
  const {dimension,vectors}=m.cell;
  ensure(m.sites.length,'Add a site before enlarging the cell.');
  const ceiling=typeof module!=='undefined'?require('./scattering.js').largest_basis():largest_basis();
  const max_cells=Math.floor(ceiling/m.sites.length);
  ensure(max_cells>0,too_large);
  const input={dimension,vectors,max_cells,positions:m.sites.map(s=>s.position),
    links:m.groups.flatMap(g=>g.links.map(({a,b,shift})=>({a,b,shift})))};
  if (mode==='repeat') {
    ensure(M.triple(v),'Enter a repeat count for each axis.');
    const counts=v.map((x,i)=>i<dimension?x:1);
    ensure(counts.every(n=>Number.isSafeInteger(n)&&n>0),'Use positive integer repeats.');
    ensure(counts.every(n=>n<=max_cells),too_large);
    input.transform=M.identity.map((row,i)=>mul(row,counts[i]));
  } else if (mode==='matrix') {
    ensure(v.length===3&&v.every(row=>M.triple(row)&&row.every(Number.isSafeInteger)),
      'Use integers for the new lattice vectors.');
    input.transform=v;
  } else {
    const waves=M.triple(v)?[v]:v;
    ensure(Array.isArray(waves)&&waves.length&&waves.every(M.triple),'Enter three finite components per ordering vector.');
    input.q=waves.map(k=>k.map((x,i)=>i<dimension?x:0));
  }
  try {
    const {transform:rows,translations:reps,...data}=S.request('supercell',input);
    return {rows,reps,...data,...(input.q?{q:input.q}:{})};
  } catch (err) {
    if (err.field==='max_cells') throw Error(too_large);
    if (err.field==='q') throw Error('Use commensurate ordering vectors with a common period of at most '+max_cells+' cells. Fractions such as 1/3 work.');
    throw err;
  }
}

const identity_step=rows=>rows.every((row,i)=>row.every((x,j)=>x===M.identity[i][j]));
const diagonal=rows=>rows.every((row,i)=>row.every((x,j)=>i===j?x>0:x===0));

function build(m,{rows,reps,vectors,positions,links,phases,q},axis) {
  const n=reps.length,ns=m.sites.length;
  ensure(!identity_step(rows),
    'Choose a larger period or a different lattice basis.');
  // Only a single wavevector fixes the phase for a spiral seed. The axis
  // is entered in the lab frame and the site directions use spin coordinates.
  const seed=axis&&phases[0].length===1;
  let rotations;
  if (seed&&n>2) {
    const S=typeof module!=='undefined'?require('./symmetry.js'):Symmetry;
    ensure(norm(axis)>1e-12&&Number.isFinite(norm(axis)),'Choose a nonzero rotation axis.');
    if (m.spin_axes) axis=M.cartesian({vectors:m.spin_axes},axis);
    rotations=S.request('spiral_rotations',{phases,axis});
  }
  const cell={dimension:m.cell.dimension,vectors};
  if (m.cell.open) cell.open=[...m.cell.open];
  const sites=positions.map((position,i)=>{
    const copy=Math.floor(i/ns),s=clone(m.sites[i%ns]);
    // Keep nested cell indices separate (A₁₍₂₎ and A₁₂ are distinct).
    const index=String(copy+1).replace(/\d/g,d=>'₀₁₂₃₄₅₆₇₈₉'[d]);
    s.name+=/[₀-₉]$/.test(s.name)?'₍'+index+'₎':index;
    s.position=position;
    // Period two has its own collinear reversal preset, with no axis input.
    if (seed&&copy) s.order=n===2?mul(s.order,-1):
      rotations[copy].map(row=>dot(row,s.order)).map(x=>Math.abs(x)<1e-14?0:x);
    return s;
  });
  // Native links are copy-major, in the flattened parent group order.
  // Keep every link, including images across currently open faces.
  const groups=m.groups.map(g=>({...g,J:clone(g.J),links:[]}));
  let k=0;
  for (let i=0;i<n;i++) for (const [j,g] of groups.entries()) {
    for (const original of m.groups[j].links) {
      const link=links[k++];
      g.links.push(m.symmetry?{...link,J:clone(original.J)}:link);
    }
  }
  const expanded={...m,cell,sites,groups};
  if (m.symmetry) {
    expanded.symmetry=clone(m.symmetry);
    (expanded.symmetry.supercells??=[]).push(q?{q:clone(q)}:{transform:clone(rows)});
  }
  delete expanded.source_symmetry;
  return M.validate(expanded);
}
// Retain copy order for nested cells. A spiral seeds the initial build
// only, never a rebuild after the user has edited magnetic directions.
// A recovered crystal can use arbitrary input site indices and translated
// images. The native recovery supplies this permutation in copy-major order.
function reorder(m,layout) {
  const sites=[];
  ensure(layout.length===m.sites.length,'Incomplete magnetic site mapping.');
  for (const [i,{index,shift,name}] of layout.entries()) {
    ensure(Number.isInteger(index)&&index>=0&&index<layout.length&&!sites[index]&&
      M.triple(shift)&&shift.every(Number.isSafeInteger),'Invalid magnetic site mapping.');
    const t=m.sites[i];
    sites[index]={...t,name:name??t.name,position:M.sub(t.position,shift)};
  }
  m.sites=sites;
  for (const g of m.groups) for (const l of g.links) {
    const a=layout[l.a],b=layout[l.b];
    l.a=a.index;l.b=b.index;l.shift=M.add(l.shift,M.sub(b.shift,a.shift));
  }
  M.validate(m);
}
function replay(parent,steps) {
  let m=parent;
  for (const step of steps) {
    ensure(step&&!!step.q!==!!step.transform,'Choose ordering vectors or an integer transform.');
    const shape=geometry(m,step.q?'vector':'matrix',step.q||step.transform);
    m=build(m,shape);
    if (step.layout) reorder(m,step.layout);
  }
  return m;
}
// Retain the last construction, not a second editable Hamiltonian. A
// symmetry model already carries the full chain of parent transformations.
// An explicit cell only needs the original topology and wrapped positions.
function step_of(m) {
  return m.symmetry?m.symmetry.supercells?.at(-1):m.cell.supercell;
}
function record(parent,next,shape,method,axis,basis) {
  if (!next.symmetry) {
    next.cell.supercell={
      ...(shape.q?{q:clone(shape.q)}:{transform:clone(shape.rows)}),
      parent:{cell:clone(parent.cell),sites:parent.sites.map(({name,position})=>({name,position:clone(position)})),
        links:parent.groups.map(g=>clone(g.links))}
    };
  }
  const step=step_of(next);
  step.method=method;
  if (shape.q) {
    if (axis) step.axis=clone(axis);
    if (basis) step.basis=basis;
  }
  if (parent.cell.open) step.open=parent.cell.open.slice();
  return next;
}
function previous(m) {
  const S=typeof module!=='undefined'?require('./symmetry.js'):Symmetry;
  const step=step_of(m);
  ensure(step,'No stored supercell construction.');
  const parent=clone(m);
  const changed='Independent edits no longer match the original repetition. No changes were applied.';
  if (m.symmetry) {
    parent.symmetry.supercells.pop();
    if (!parent.symmetry.supercells.length) delete parent.symmetry.supercells;
    parent.sites=[];
    delete parent.cell.open;
    S.rebuild(parent);
    // Recovered cells can interleave sites or choose translated images.
    parent.sites.forEach((s,i)=>{
      const original=m.sites[step.layout?.[i].index??i];
      s.order=clone(original.order);s.field=clone(original.field);
    });
  } else {
    const {cell,sites,links}=step.parent;
    ensure(sites.length&&m.sites.length%sites.length===0&&links.length===m.groups.length,changed);
    parent.cell=clone(cell);
    parent.sites=sites.map(({name,position},i)=>({...parent.sites[i],name,position:clone(position)}));
    parent.groups.forEach((g,i)=>g.links=clone(links[i]));
    M.validate(parent);
  }
  if (step.open) parent.cell.open=step.open.slice();
  if (step.rename?.to===m.name) parent.name=step.rename.from;
  const shape=geometry(parent,step.q?'vector':'matrix',step.q||step.transform);
  if (!m.symmetry) {
    // Explicit sites and bonds can be edited independently. Never silently
    // collapse inequivalent copies or restore obsolete interaction lists.
    const original=build(parent,shape);
    const signature=x=>JSON.stringify([x.cell.vectors,x.sites.map(({order,field,...s})=>s),x.groups]);
    ensure(signature(original)===signature(m),changed);
  }
  return {parent,step,rows:shape.rows,reps:shape.reps};
}
function matching_repeats(previous,shape) {
  return previous&&!previous.step.q&&!shape.q&&diagonal(previous.rows)&&diagonal(shape.rows);
}
// Edits replace the last construction. An identity request removes it, so
// never pass the parent through the copy builder or store an empty step.
function resize(m,previous,shape,method,axis,basis) {
  const base=previous?.parent??m;
  if (identity_step(shape.rows)) return clone(base);
  const next=record(base,build(base,shape,axis),shape,method,axis,basis);
  if (!previous) return next;
  const {step,reps}=previous;
  if (step.rename?.to===m.name) {
    next.name=m.name;
    step_of(next).rename=clone(step.rename);
  }
  // Matching flat indices would move spins between rows when the number
  // of copies along a changes. Match the parent translations instead.
  if (matching_repeats(previous,shape)) {
    const ns=base.sites.length,old=new Map(reps.map((t,i)=>[t.join(),i]));
    for (const [i,t] of shape.reps.entries()) {
      const j=old.get(t.join());
      if (j===undefined) continue;
      for (let k=0;k<ns;k++) {
        const index=j*ns+k,source=m.sites[step.layout?.[index].index??index];
        const target=next.sites[i*ns+k];
        target.order=clone(source.order);
        target.field=clone(source.field);
      }
    }
  }
  return next;
}
function change_plan(before,after,plan,rows) {
  const boundary=typeof module!=='undefined'?require('./scattering.js').boundary_plan:boundary_plan;
  const closed=cell=>({dimension:cell.dimension,vectors:cell.vectors});
  if (identity_step(rows))
    return boundary(before.cell,after.cell,plan);
  // Map the full periodic path first. Open strips and slabs have their
  // own reduced paths and boundary_plan retains the corresponding bulk path.
  const bulk=boundary(before.cell,closed(before.cell),plan);
  return boundary(closed(after.cell),after.cell,remapPlan(bulk,rows,after));
}
function remapPlan(plan,rows,copy) {
  const next=clone(plan);
  const q=v=>rows.map(row=>dot(row,v));
  next.path=plan.path.map(([title,...h])=>[title,...q(h)]);
  delete next.boundary_paths;
  delete next.boundary_breaks;
  delete next.boundary_planes;
  if ((plan.plane.basis??'primitive')==='primitive')
    for(const key of ['origin','u','v']) next.plane[key]=q(plan.plane[key]);
  if (copy&&next.domains?.mode==='symmetry') {
    const D=typeof module!=='undefined'?require('./domains.js'):Domains;
    next.domains=D.repeated_domains(copy,next.domains);
  }
  return next;
}
return {geometry,build,replay,remapPlan,step_of,record,previous,resize,identity_step,diagonal,matching_repeats,change_plan};
})();
if (typeof module!=='undefined') module.exports=Supercell;
