"use strict";
// Finite orbit of the supplied periodic order, modulo primitive translations.
// Follow spinwaves/domains.py for axial spins, local frames and directed bonds.
// Here we compare full site permutations, including operations sharing a rotation.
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
  function orbit(m,reverse=false) {
    const order=m.sites.map(s=>unit(s.order));
    const orders=[order];
    const add=state=>{if (!orders.some(a=>same(a,state))) orders.push(state);};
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
        add(state);operations++;
      }
      M.ensure(operations,'No symmetry operation preserved the model.');
    }
    const spatial=orders.length;
    if (zero && reverse) {
      const op=m.symmetry?S.context(m)[0]:null;
      for (const state of orders.slice()) add(state.map((v,j)=>op?apply(S.time_map(op,j),v):m.sites[j].time?apply(m.sites[j].time,v):mul(v,-1)));
    }
    return {orders,operations,spatial,zero};
  }
  return {orbit};
})();
if (typeof module!=='undefined') module.exports=Domains;
