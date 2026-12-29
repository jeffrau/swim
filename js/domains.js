"use strict";
// Distinguish the declared magnetic cell's order permutations from
// orientations of the Hamiltonian modulo chemical translations.
const Domains=(()=>{
  const M=typeof module!=='undefined'?require('./model.js'):Model;
  const S=typeof module!=='undefined'?require('./symmetry.js'):Symmetry;
  const {transpose,dot,cross,mul,norm,sub,unit}=M;
  const apply=(A,x)=>A.map(row=>dot(row,x));
  const product=(A,B)=>A.map(row=>apply(transpose(B),row));
  const det=A=>dot(A[0],cross(A[1],A[2]));
  const near=(u,v,tol=1e-8)=>norm(sub(u,v))<=tol;
  const match=(A,B)=>A.every((row,i)=>near(row,B[i]));
  const same=(a,b)=>a.every((v,i)=>near(v,b[i],1e-6));
  // Put periodic translations first for the native search. Reindex the
  // fractional data with the same permutation, retaining Cartesian positions.
  // Cut bonds never enter the Hamiltonian. The stored model is unchanged.
  function decorated(m) {
    const active=M.periodic_axes(m.cell),axes=[...active,...[0,1,2].filter(i=>!active.includes(i))];
    const reorder=v=>axes.map(i=>v[i]);
    const ops=m.symmetry&&m.sites.length?S.cell_operations(m):[];
    const sites=m.sites.map(({position,frame,order,field,time},i)=>({
      position:reorder(position),frame,order:unit(order),field,time:ops.length?S.time_map(ops[0],i):time
    }));
    const bonds=Array.from(M.interactions(m),({link:{a,b,shift},J,onsite})=>({a,b,shift:reorder(shift),
      tensor:onsite?J.map(row=>mul(row,2)):J}));
    const operations=[];
    for (const op of ops) {
      // A slab can move by one common lattice translation along a cut
      // direction. Its sites cannot wrap independently across that face.
      if (m.cell.open?.some((open,k)=>open&&op.sites.some(s=>s.shift[k]!==op.sites[0].shift[k]))) continue;
      const offset=op.t.map((_,k)=>m.cell.open?.[k]?op.sites[0].shift[k]:0);
      operations.push({r:op.R,w:reorder(op.W).map(reorder),t:reorder(sub(op.t,offset)),spin:op.spin,
        sites:op.sites.map(({i,shift})=>({i,shift:reorder(sub(shift,offset))}))});
    }
    return {dimension:active.length,vectors:reorder(m.cell.vectors),sites,bonds,operations};
  }

  function cell_orbit(m,reverse=false,h=decorated(m)) {
    const order=m.sites.map(s=>unit(s.order));
    const orders=[order],rotations=[M.identity];
    const add=(state,R)=>{
      if (orders.some(a=>same(a,state))) return;
      orders.push(state);
      if (R) rotations.push(R);
    };
    const fields=m.sites.map(s=>apply(transpose(s.frame),s.field));
    const zero=fields.every(v=>v.every(x=>x===0));
    let operations=0;
    if (m.symmetry&&m.sites.length) {
      const accepted=S.request('declared_operations',h);
      for (const k of accepted) {
        const op=h.operations[k],state=[];
        op.sites.forEach(({i},j)=>state[i]=unit(apply(op.spin[j],order[j])));
        add(state,op.r);
      }
      operations=accepted.length;
      M.ensure(operations,'No symmetry operation preserved the model.');
    }
    const spatial=orders.length;
    if (zero && reverse) {
      const op=m.symmetry?S.cell_operations(m)[0]:null;
      for (const state of orders.slice()) add(state.map((v,j)=>op?apply(S.time_map(op,j),v):m.sites[j].time?apply(m.sites[j].time,v):mul(v,-1)));
    }
    return {orders,rotations,operations,spatial,zero};
  }

  // R maps the reference crystal to the laboratory. Its transpose takes
  // a measured Cartesian Q back to the reference spin-wave calculation.
  function rotation(axis,turns) {
    const n=unit(axis),c=Math.cos(2*Math.PI*turns),s=Math.sin(2*Math.PI*turns);
    return transpose(M.identity.map(e=>M.add(M.add(mul(e,c),mul(cross(n,e),s)),mul(n,(1-c)*dot(n,e)))))
      .map(row=>row.map(x=>Math.abs(x-Math.round(x))<1e-14?Math.round(x)||0:x));
  }

  const axial=R=>det(R)<0?R.map(row=>mul(row,-1)):R;
  function preserves(m,R) {
    return S.request('preserves',{...decorated(m),rotation:R});
  }

  // The planner asks for this orbit when drawing the controls, checking
  // the grid and running. Edits replace the model; also guard against
  // in-place changes made by callers outside the editor.
  const searches=new WeakMap();
  function orbit(m,reverse=false) {
    const signature=JSON.stringify([m.cell,m.sites,m.groups,m.symmetry,m.spin_axes,reverse]);
    const prior=searches.get(m);
    if (prior?.signature===signature) return prior.result;
    const result=discover(m,reverse);
    searches.set(m,{signature,result});
    return result;
  }
  function discover(m,reverse) {
    const h=decorated(m),local=cell_orbit(m,reverse,h);
    if (m.cell.dimension<2||m.cell.open?.some(Boolean)||m.sites.length<2) return local;
    let d;
    try { d=S.request('domain_orbit',h); }
    catch (e) {
      // An explicitly detached singular frame has no declared spin action.
      if (!m.symmetry&&e.field==='frames') return local;
      throw e;
    }
    // Without hidden translations the declared orbit is authoritative.
    // Its order also fixes the domain populations of saved plans.
    if (d.translations.length<2) return local;
    const ops=d.operations.map(op=>{
      const mapped=[];
      for(const [i,{i:j}] of op.sites.entries()) mapped[j]=unit(apply(op.spin[i],m.sites[i].order));
      // A bijection of just the basis can still send a magnetic translation
      // to a chemical translation that reverses the order.
      const order=op.preserves_cell&&mapped.filter(Boolean).length===m.sites.length?mapped:null;
      // The same rotation can reverse the order at a different origin.
      return {R:op.r,order,opposite:op.opposite||!!op.opposite_mapping};
    });
    const view=orientations(m,local,reverse,ops,d.representatives.map(i=>ops[i]),d.translations.length);
    view.stabilizer=d.operations.filter(op=>op.fixed).map(op=>op.r);
    return view;
  }
  function orientations(m,local,reverse,ops,distinct,translations) {
    const rotations=[],orders=[],cells=[];
    for (const {R,order} of distinct) {
      const index=local.rotations.findIndex(A=>match(A,R));
      const transform=index<0&&!order?R:null;
      const U=m.spin_axes||M.identity,P=product(transpose(U),product(axial(R),U));
      orders.push(index>=0?local.orders[index]:order||m.sites.map(s=>unit(apply(P,s.order))));
      rotations.push(R);cells.push(transform);
    }
    const spatial=orders.length,zero=local.zero;
    if (reverse&&zero&&!ops.some(op=>op.opposite)) {
      for (let i=0;i<spatial;i++) {
        const member=select(m,{orders,cells},i);
        const op=member.symmetry?S.cell_operations(member)[0]:null;
        orders.push(member.sites.map((s,j)=>op?apply(S.time_map(op,j),s.order):
          s.time?apply(s.time,s.order):mul(s.order,-1)));
        cells.push(cells[i]);
      }
    }
    return {orders,rotations,cells,operations:ops.length,spatial,zero,translations};
  }
  // Keep the chemical Hamiltonian in laboratory coordinates. Change the
  // primitive magnetic translations only when no periodic assignment of
  // the transformed order to the original basis exists.
  function select(base,view,index) {
    const m=M.clone(base),R=view.cells?.[index];
    m.sites.forEach((s,i)=>s.order=[...view.orders[index][i]]);
    if (!R) return m;
    const O=axial(R),U=m.spin_axes||M.identity,P=product(transpose(U),product(O,U));
    const carry=(A,F,B)=>product(A,product(F,transpose(B)));
    const Q=m.cell.dimension===2?[R[0],R[1],M.identity[2]]:R;
    for (const site of m.sites) {
      if (site.anisotropy) site.anisotropy=M.symmetric(carry(P,site.anisotropy,P));
      site.frame=carry(O,site.frame,P);
      site.field=apply(O,site.field);
      if (site.axes) site.axes=product(site.axes,transpose(O));
      if (site.time) site.time=carry(P,site.time,P);
      if (m.cell.dimension===2) site.position[2]*=R[2][2];
    }
    if (!m.symmetry) {
      m.cell.vectors=product(m.cell.vectors,transpose(Q));
      for (const g of m.groups) g.J=carry(P,M.matrix(g.J),P);
      delete m.source_symmetry;
      return M.validate(m);
    }
    const s=m.symmetry,terms=s.terms,target=m.sites;
    s.setting??={};
    s.setting.orientation=product(s.setting.orientation||M.identity,transpose(Q));
    const tensors=s.orbits.map((o,k)=>{
      const site=target.find(v=>v.orbit===k);
      if (o.axes) o.axes=site.axes;
      if (!o.g&&!o.doublet) return;
      delete o.g;
      return product(site.frame,transpose(U));
    });
    s.terms=[];S.rebuild(m);
    tensors.forEach((F,k)=>{if (F) s.orbits[k].g=S.project(S.moment_basis(m,k),F);});
    const ops=S.context(m);
    s.orbits.forEach((o,i)=>{
      if (!o.anisotropy) return;
      const ref=S.parent(base).sites.find(t=>t.orbit===i);
      o.anisotropy=S.project(S.single_ion(m,i).basis,carry(P,ref.anisotropy,P));
    });
    const expected=base.groups.map(g=>carry(P,g.links[0].J,P));
    const refs=S.parent(base).groups;
    terms.forEach((t,k)=>t.values=S.project(S.analyse(refs[k].links[0],ops).basis,expected[k]));
    s.terms=terms;S.rebuild(m);
    M.ensure(m.sites.every((site,i)=>match(site.frame,target[i].frame))&&
      m.groups.every((g,k)=>match(g.links[0].J,expected[k])),
      'The rotated tensors could not be represented in the current symmetry setting.');
    return m;
  }
  // A scan is specified relative to the old magnetic primitive basis.
  // Preserve the measured laboratory Q when selecting another domain.
  function change_cell(plan,before,after) {
    if (!plan||match(before.cell.vectors,after.cell.vectors)) return plan;
    const planes=typeof module!=='undefined'?require('./plane.js'):Plane;
    const dual={vectors:M.reciprocal(before.cell)},next=M.clone(planes.change_parent(before,after,plan));
    function convert(v) {
      const q=M.cartesian(dual,v);
      return after.cell.vectors.map(a=>{
        const x=dot(q,a);
        return Math.abs(x-Math.round(x))<1e-12?Math.round(x)||0:x;
      });
    }
    next.path=next.path.map(([label,...v])=>[label,...convert(v)]);
    if (next.plane.basis==='primitive') for (const k of ['origin','u','v']) next.plane[k]=convert(next.plane[k]);
    const d=next.domains;
    if (d?.mode==='symmetry') {
      const fresh=settings(after,'symmetry');
      const prior=axis_labels(before,d.rotations),labels=axis_labels(after,fresh.rotations);
      if (labels.length&&labels.every(label=>prior.includes(label))) {
        fresh.weights=labels.map(label=>d.weights[prior.indexOf(label)]);
        next.domains=fresh;
      } else if (d.weights.every(w=>w===d.weights[0])) next.domains=fresh;
    }
    return next;
  }
  function direction(m,R) {
    const moments=m.sites.map(s=>apply(axial(R),apply(s.frame,s.order)));
    const axis=M.identity.findIndex(e=>moments.every(v=>norm(v)>0&&norm(cross(e,unit(v)))<1e-6));
    return 'XYZ'[axis];
  }
  function axis_labels(m,rotations) {
    const labels=rotations.map(R=>direction(m,R));
    return labels.every(Boolean)&&new Set(labels).size===labels.length?labels:[];
  }
  function settings(m,mode) {
    if (mode==='symmetry') {
      const {rotations}=orbit(m);
      return {mode,rotations:M.clone(rotations),weights:rotations.map(()=>1)};
    }
    const axis=mode==='3'&&m.cell.dimension===3?[1,1,1]:[0,0,1];
    return {mode,axis,weights:Array(Number(mode)).fill(1)};
  }
  // A supercell can give the same orientations different representatives.
  // Use the native order stabilizer to transfer populations only for a
  // bijection. A changed orbit still needs explicit review in resolve().
  function repeated_domains(m,d) {
    const {rotations,stabilizer}=orbit(m);
    if (!stabilizer||rotations.length!==d.rotations.length) return d;
    const indices=rotations.map(R=>d.rotations.findIndex(A=>{
      const relative=product(transpose(R),A);
      return stabilizer.some(B=>match(B,relative));
    }));
    if (indices.includes(-1)||new Set(indices).size!==indices.length) return d;
    return {...d,rotations:M.clone(rotations),weights:indices.map(i=>d.weights[i])};
  }
  function validate(d) {
    if (!d) return;
    const {ensure}=M,{mode,axis,weights,rotations}=d;
    ensure(Array.isArray(weights)&&weights.length>0&&weights.every(w=>Number.isFinite(w)&&w>=0),
      'Use nonnegative domain weights.');
    if (mode==='symmetry') {
      ensure(Array.isArray(rotations)&&rotations.length===weights.length&&rotations.every(R=>
        Array.isArray(R)&&R.length===3&&R.every(M.triple)),'Check the saved domain rotations.');
    } else {
      ensure(['2','3','4','6'].includes(mode)&&weights.length===Number(mode)&&M.triple(axis),
        'Choose a crystallographic rotation and a Cartesian axis.');
    }
  }
  function resolve(m,p) {
    const d=p.domains;
    if (!d) return [{R:M.identity,index:0,weight:1}];
    validate(d);
    const {mode,axis,weights}=d,{ensure}=M;
    const scale=Math.max(...weights);
    ensure(scale>0,'Give at least one domain a positive weight.');
    const sum=weights.reduce((a,w)=>a+w/scale,0);
    let rotations;
    if (mode==='symmetry') {
      rotations=orbit(m).rotations;
      ensure(rotations.length===weights.length&&rotations.every((R,i)=>match(R,d.rotations[i])),
        'The order orbit changed. Refresh the symmetry domains or choose Single.');
    } else {
      ensure(norm(axis)>0&&Number.isFinite(norm(axis)),'Enter a nonzero domain axis.');
      rotations=weights.map((_,i)=>rotation(axis,i/weights.length));
      ensure(preserves(m,rotations[1]),'This rotation does not preserve the lattice, moment frames, fields and exchanges.');
    }
    return rotations.flatMap((R,index)=>weights[index]?[{R,index,weight:weights[index]/scale/sum}]:[]);
  }
  return {decorated,orbit,cell_orbit,select,change_cell,axis_labels,settings,repeated_domains,validate,resolve,rotation,preserves};
})();
if (typeof module!=='undefined') module.exports=Domains;
