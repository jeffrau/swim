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
  function cell_orbit(m,reverse=false) {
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
    if (m.symmetry) {
      const bonds=new Map();
      for (const g of m.groups) for (const l of g.links)
        if (!M.cut_bond(m.cell,l)) bonds.set(M.key(l),l);
      for (const op of S.context(m)) {
        // An operation must preserve the periodic span and carry the
        // entire finite basis into one copy of the same strip or slab.
        if (m.cell.open?.some((open,k)=>open && (
          M.periodic_axes(m.cell).some(j=>op.W[k][j]!==0) ||
          op.sites.some(s=>s.shift[k]!==op.sites[0].shift[k])))) continue;
        const sign=Math.sign(det(op.R));
        const lab=op.R.map(v=>mul(v,sign)),axial=j=>S.spin_map(op,j);
        // The frame maps spin components to lab moments. No inverse g is required.
        if (op.sites.some(({i},j)=>!match(product(lab,m.sites[j].frame),product(m.sites[i].frame,axial(j))) ||
            !near(apply(axial(j),fields[j]),fields[i]))) continue;
        let preserves=true;
        for (const bond of bonds.values()) {
          const image=S.transform(bond,op),target=bonds.get(M.key(image));
          if (!target) {preserves=false;break;}
          const forward=target.a===image.a && near(target.shift,image.shift);
          const J=product(axial(bond.a),product(bond.J,transpose(axial(bond.b))));
          if (!match(J,forward?target.J:transpose(target.J))) {preserves=false;break;}
        }
        if (!preserves) continue;
        const state=[];
        op.sites.forEach(({i},j)=>state[i]=unit(apply(axial(j),order[j])));
        add(state,op.R);operations++;
      }
      M.ensure(operations,'No symmetry operation preserved the model.');
    }
    const spatial=orders.length;
    if (zero && reverse) {
      const op=m.symmetry?S.context(m)[0]:null;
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

  // The chemical lattice can have higher symmetry than the magnetic
  // translation lattice. Check a generator on the infinite decorated
  // lattice, including translated copies of the magnetic basis. Each
  // possible image of the origin is a site in the finite target basis.
  const axial=R=>det(R)<0?R.map(row=>mul(row,-1)):R;
  function relation(m,R) {
    const O=axial(R);
    const {cell,sites}=m,active=M.periodic_axes(cell);
    const parity=m.symmetry?S.context(m)[0]:null;
    const reversed=sites.map((s,i)=>parity?apply(S.time_map(parity,i),s.order):
      s.time?apply(s.time,s.order):mul(s.order,-1));
    const pos=sites.map(s=>M.cartesian(cell,s.position)),dual=M.reciprocal(cell);
    const rotate=x=>apply(R,x),images=pos.map(x=>rotate(sub(x,pos[0])));
    const steps=active.map(k=>rotate(cell.vectors[k]));
    function locate(r) {
      const f=apply(dual,r);
      return sites.findIndex(s=>sub(f,s.position).every((x,k)=>
        Math.abs(x-(active.includes(k)?Math.round(x):0))<1e-8));
    }
    // Expand both endpoints, including translated self-bonds.
    const bonds=sites.map(()=>[]);
    for (const g of m.groups) for (const l of g.links) {
      if (M.cut_bond(cell,l)) continue;
      const {a,b,shift}=l,J=m.symmetry?l.J:M.matrix(g.J);
      const dr=M.add(sub(pos[b],pos[a]),M.cartesian(cell,shift));
      bonds[a].push({b,dr,J});bonds[b].push({b:a,dr:mul(dr,-1),J:transpose(J)});
    }
    const close=(a,b)=>norm(sub(a,b))<=1e-8*Math.max(norm(a),norm(b));
    const maps=sites.map(()=>new Map());
    function spin(i,j) {
      if (maps[i].has(j)) return maps[i].get(j);
      const F=sites[i].frame,G=sites[j].frame,left=product(O,F);
      let U=O;
      if (!close(left.flat(),product(G,O).flat())) {
        try {U=product(transpose(M.reciprocal({vectors:G})),left);}
        catch {return null;}
      }
      if (!match(product(U,transpose(U)),M.identity)||!(det(U)>0)||
          !close(apply(U,apply(transpose(F),sites[i].field)),apply(transpose(G),sites[j].field))) U=null;
      maps[i].set(j,U);
      return U;
    }
    function compatible(i,j) {
      const U=spin(i,j);
      if (!U||bonds[i].length!==bonds[j].length) return false;
      return bonds[i].every(({b,dr,J})=>{
        const r=rotate(dr);
        return bonds[j].some(target=>{
          if (!near(target.dr,r)) return false;
          const V=spin(b,target.b);
          return V&&close(product(U,product(J,transpose(V))).flat(),target.J.flat());
        });
      });
    }
    const origins=[];
    let order;
    let fixed=false,opposite=false;
    function covers(start) {
      let same_order=true,reverse_order=true,fits=true;
      const image=[];
      const pending=new Set([start]);
      for (const anchor of pending) {
        for (const [i,r] of images.entries()) {
          const j=locate(M.add(pos[anchor],r));
          if (j<0||!compatible(i,j)) return false;
          const mapped=apply(spin(i,j),sites[i].order);
          if (image[j]&&!near(image[j],mapped,1e-6)) fits=false;
          image[j]=mapped;
          if (!near(mapped,sites[j].order,1e-6)) same_order=false;
          if (!near(mapped,reversed[j],1e-6)) reverse_order=false;
        }
        for (const step of steps) {
          const j=locate(M.add(pos[anchor],step));
          if (j<0) return false;
          pending.add(j);
        }
      }
      if (fits&&image.filter(Boolean).length===sites.length) order??=image;
      fixed||=same_order;opposite||=reverse_order;
      return true;
    }
    for (let j=0;j<sites.length;j++) if (covers(j)) origins.push(j);
    return {R,origins,fixed,opposite,order};
  }
  function preserves(m,R) {return relation(m,R).origins.length>0;}

  // Magnetic translations together with the fractional translations
  // preserving the entire Hamiltonian generate the chemical lattice.
  // Its index n makes every generator integral in units of 1/n.
  function parent_vectors(m,origins) {
    const {cell,sites}=m,d=cell.dimension,n=origins.length;
    const rows=M.identity.slice(0,d).map(v=>mul(v,n));
    for (const i of origins.slice(1)) {
      let v=sub(sites[i].position,sites[0].position).map(x=>Math.round(x*n));
      for (let j=0;j<d;j++) {
        let a=rows[j],b=v;
        while (b[j]) {
          const r=sub(a,mul(b,Math.trunc(a[j]/b[j])));
          a=b;b=r;
        }
        rows[j]=a[j]<0?mul(a,-1):a;
        v=b;
      }
    }
    return rows.map(v=>M.cartesian(cell,mul(v,1/n)));
  }
  // Images of two shortest independent translations determine a spatial
  // rotation up to handedness. Both are Voronoi-relevant. Selling
  // reduction supplies all their possible images without a radius cutoff.
  function lattice_operations(vectors) {
    const zone=typeof module!=='undefined'?require('./zone.js'):Zone;
    const list=zone.normals(vectors).sort((a,b)=>norm(a)-norm(b));
    const a=list[0],b=list.find(v=>norm(cross(a,v))>1e-9*norm(a)*norm(v));
    const frame=(x,y)=>{const u=unit(x),w=unit(cross(x,y));return [u,cross(w,u),w];};
    const base=frame(a,b),ops=[];
    const clean=x=>Math.abs(x-Math.round(x))<1e-12?Math.round(x)||0:x;
    for (const x of list) for (const y of list) {
      if (Math.abs(norm(x)-norm(a))>1e-8*norm(a)||Math.abs(norm(y)-norm(b))>1e-8*norm(b)||
          Math.abs(dot(x,y)-dot(a,b))>1e-8*norm(a)*norm(b)) continue;
      const [u,v,w]=frame(x,y);
      for (const sign of [1,-1]) {
        const R=product(transpose([u,v,mul(w,sign)]),base).map(row=>row.map(clean));
        if (!ops.some(op=>match(op,R))) ops.push(R);
      }
    }
    // Prefer proper, axis-preserving representatives of equivalent cosets.
    const score=R=>R.flat().reduce((s,x)=>s+Math.min(x,0),0)+(det(R)>0?10:0)+
      (vectors.length===2&&R[2][2]>0?20:0);
    return ops.sort((a,b)=>score(b)-score(a)||b[0][2]-a[0][2]);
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
    const local=cell_orbit(m,reverse);
    if (m.cell.dimension<2||m.cell.open?.some(Boolean)||m.sites.length<2) return local;
    const identity=relation(m,M.identity);
    if (identity.origins.length<2) return local;
    const ops=[identity];
    for (const R of lattice_operations(parent_vectors(m,identity.origins))) {
      if (match(R,M.identity)) continue;
      const op=relation(m,R);
      if (op.origins.length) ops.push(op);
    }
    const stabilizer=ops.filter(op=>op.fixed);
    const rotations=[],orders=[],cells=[];
    for (const {R,order} of ops) {
      // Two orientations differ only by a translation if their relative
      // operation fixes the ordered structure for some choice of origin.
      if (rotations.some(A=>{
        const relative=product(transpose(A),R);
        return stabilizer.some(op=>match(relative,op.R));
      })) continue;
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
        const op=member.symmetry?S.context(member)[0]:null;
        orders.push(member.sites.map((s,j)=>op?apply(S.time_map(op,j),s.order):
          s.time?apply(s.time,s.order):mul(s.order,-1)));
        cells.push(cells[i]);
      }
    }
    return {orders,rotations,cells,operations:ops.length,spatial,zero,translations:identity.origins.length};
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
    const expected=base.groups.map(g=>carry(P,g.links[0].J,P));
    terms.forEach((t,k)=>t.values=S.project(S.analyse(base.groups[k].links[0],ops).basis,expected[k]));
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
    const dual={vectors:M.reciprocal(before.cell)},next=M.clone(plan);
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
  return {orbit,cell_orbit,select,change_cell,axis_labels,settings,validate,resolve,rotation,preserves};
})();
if (typeof module!=='undefined') module.exports=Domains;
