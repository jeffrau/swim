"use strict";
// Rau, Moessner & McClarty (2019), Eqs. 17 and A2. The stored variables
// are dual spins in cubic axes. Only the displayed directions change.
const Pyrochlore=(()=>{
  const M=typeof module!=='undefined'?require('./model.js'):Model;
  const {unit,sub,mul,dot}=M;
  function axis(position) {
    // The tetrahedron centre in the 16c setting is (1,1,1)/8.
    return unit(sub([.125,.125,.125],M.cartesian({vectors:M.lattices.fcc[2]},position)));
  }
  function frame(position) {
    const z=axis(position);
    // Apply the local pi rotation and then the axial g tensor.
    return z.map((v,i)=>z.map((w,j)=>(4.17+2.14)*v*w-(i===j?4.17:0)));
  }
  function display(m,mode) {
    if (!m.symmetry?.dual_pyrochlore || mode==='dual') return m;
    return {...m,sites:m.sites.map(s=>{
      if (s.orbit!==0) return s;
      const z=axis(s.position),u=s.order;
      const v=mode==='moment'?s.frame.map(row=>dot(row,u)):sub(mul(z,2*dot(z,u)),u);
      return {...s,order:unit(v)};
    })};
  }
  function basis() {
    return [
      {label:'J',tensor:M.identity},
      {label:'K',tensor:[[1,0,0],[0,0,0],[0,0,0]]},
      {label:'Γ',tensor:M.gamma([0,0,0,0,1])},
      {label:'D',tensor:M.dm([0,-Math.SQRT1_2,Math.SQRT1_2])}
    ];
  }
  function example() {
    const S=typeof module!=='undefined'?require('./symmetry.js'):Symmetry;
    const minimum=typeof module!=='undefined'?require('./minimum.js'):{classical_cell,minimize_order};
    const m=S.create(3,227);
    m.name='Yb₂Ti₂O₇ · dual model';
    m.units=10.026;
    m.symmetry.dual_pyrochlore=true;
    m.symmetry.orbits.push({letter:'c',xyz:[0,0,0]});
    S.rebuild(m);
    const first=S.available(m,M.findShells(m,1))[0];
    S.addExchange(m,first,'J1',[.272,.002,.0279,-.143]);
    S.rebuild(m);
    const {order}=minimum.minimize_order(minimum.classical_cell(m,.5),undefined,1);
    m.sites.forEach((s,i)=>s.order=order.slice(3*i,3*i+3));
    return m;
  }
  return {frame,display,basis,example};
})();
if (typeof module!=='undefined') module.exports=Pyrochlore;
