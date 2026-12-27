"use strict";
// Rau, Moessner & McClarty (2019), Eqs. 17 and A2. The coefficient
// convention and the interpretation of the spin coordinates are independent.
const Pyrochlore=(()=>{
  const M=typeof module!=='undefined'?require('./model.js'):Model;
  const {unit,sub,mul,dot}=M;
  function eligible(m,i) {
    return m.cell.dimension===3 && m.symmetry?.number===227 &&
      ['c','d'].includes(m.symmetry.orbits[i]?.letter);
  }
  function spin_basis(m,i) {
    if (!eligible(m,i)) return 'global';
    return m.symmetry.orbits[i].spin_basis??(m.symmetry.dual_pyrochlore && i===0?'yb':'global');
  }
  function has_dual(m) {
    return m.symmetry?.orbits.some((_,i)=>spin_basis(m,i)!=='global');
  }
  function axis(m,i,position) {
    // 16d is the translated 16c orbit, wrapped into the primitive cell.
    const p=m.symmetry.orbits[i].letter==='d'?position.map(v=>.5-v):position;
    return unit(sub([.125,.125,.125],M.cartesian({vectors:M.lattices.fcc[2]},p)));
  }
  function frame(m,i,position) {
    const mode=spin_basis(m,i);
    M.ensure(['global','dual','yb'].includes(mode),'Unknown spin basis.');
    if (mode==='global') return M.clone(M.identity);
    const z=axis(m,i,position);
    const [perp,parallel]=mode==='yb'?[4.17,2.14]:[1,1];
    // The physical field and neutron projections need the same rotation.
    return z.map((v,j)=>z.map((w,k)=>(perp+parallel)*v*w-(j===k?perp:0)));
  }
  function display(m,mode) {
    if (!has_dual(m) || mode==='dual') return m;
    return {...m,sites:m.sites.map(s=>{
      if (spin_basis(m,s.orbit)==='global') return s;
      const z=axis(m,s.orbit,s.position),u=s.order;
      const v=mode==='moment'?s.frame.map(row=>dot(row,u)):sub(mul(z,2*dot(z,u)),u);
      return {...s,order:unit(v)};
    })};
  }
  // Only the standard first → second sublattice reference has the
  // signs used below. Both translated images of this pair are equivalent.
  function reference(m,{a,b,shift}) {
    const i=m.sites[a].orbit;
    if (!eligible(m,i) || m.sites[b].orbit!==i || a!==m.sites.findIndex(s=>s.orbit===i) ||
        b!==a+1 || shift[1] || shift[2]) return false;
    const other=m.symmetry.orbits[i].letter==='c'?-1:1;
    return shift[0]===0 || shift[0]===other;
  }
  function to_paper([isotropic,dy,xx,yz]) {
    return [isotropic-xx/2,1.5*xx,yz,-Math.SQRT2*dy];
  }
  function to_cartesian([j,k,g,d]) {
    return [j+k/3,-d/Math.SQRT2,2*k/3,g];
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
  return {eligible,spin_basis,has_dual,frame,display,reference,to_paper,to_cartesian,basis,example};
})();
if (typeof module!=='undefined') module.exports=Pyrochlore;
