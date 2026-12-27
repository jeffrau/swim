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
      const inverse=m.sites.map(s=>transpose(M.reciprocal({vectors:s.frame})));
      const bonds=new Map();
      for (const g of m.groups) for (const l of g.links) bonds.set(M.key(l),l);
      for (const op of S.context(m)) {
        const axial=op.R.map(v=>mul(v,Math.sign(det(op.R))));
        const T=op.sites.map(({i},j)=>product(inverse[i],product(axial,m.sites[j].frame)));
        if (T.some((t,j)=>!match(product(t,transpose(t)),M.identity) || det(t)<0 ||
            !near(apply(t,fields[j]),fields[op.sites[j].i]))) continue;
        let preserves=true;
        for (const bond of bonds.values()) {
          const image=S.transform(bond,op),target=bonds.get(M.key(image));
          if (!target) {preserves=false;break;}
          const forward=target.a===image.a && near(target.shift,image.shift);
          const J=product(T[bond.a],product(bond.J,transpose(T[bond.b])));
          if (!match(J,forward?target.J:transpose(target.J))) {preserves=false;break;}
        }
        if (!preserves) continue;
        const state=[];
        op.sites.forEach(({i},j)=>state[i]=unit(apply(T[j],order[j])));
        add(state);operations++;
      }
      M.ensure(operations,'No symmetry operation preserved the model.');
    }
    const spatial=orders.length;
    if (zero && reverse) for (const state of orders.slice()) add(state.map(v=>mul(v,-1)));
    return {orders,operations,spatial,zero};
  }
  return {orbit};
})();
if (typeof module!=='undefined') module.exports=Domains;
