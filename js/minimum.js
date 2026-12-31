"use strict";
// One editor link represents a pair of directed native terms. The cell is
// periodic, so a translated endpoint uses the same local spin as its basis site.
function classical_cell(model) {
  if (model.spiral) model=(typeof module!=='undefined'?require('./spiral.js'):Spiral).periodic(model);
  const {spin}=model;
  const M=typeof module!=='undefined'?require('./model.js'):Model;
  const order=model.sites.flatMap(s=>M.unit(s.order));
  const field=model.sites.flatMap(s=>M.transpose(s.frame).map(v=>-spin*M.dot(v,s.field)));
  const bonds=[];
  for (const {link,J:tensor} of M.interactions(model)) {
    const J=tensor.flat().map(x=>x*spin*spin);
    if (J.every(x=>x===0)) continue;
    const {a,b}=link;
    bonds.push({a:a*3,b:b*3,J});
  }
  M.ensure(order.length && field.every(Number.isFinite) && bonds.every(b=>b.J.every(Number.isFinite)),'Check the fields, exchange energies and spin length.');
  const cell={order,field,bonds};
  if (model.dipolar?.enabled) cell.dipolar={...M.ewald(model),spin,units:model.units,
    vectors:M.periodic_axes(model.cell).map(i=>model.cell.vectors[i]),
    positions:model.sites.map(s=>M.cartesian(model.cell,s.position)),
    frames:model.sites.map(s=>s.frame)};
  return cell;
}

// Instantiate the embedded module only in the worker or in a Node test.
function minimize_order(cell,progress=()=>{},starts=5,max_iter=10000,tol=1e-14) {
  const solver=typeof module!=='undefined'?require('../swim-minimum.js'):swim_minimum();
  const result=solver.minimize(cell,progress,starts,max_iter,tol);
  if (result.error) throw Error(result.error);
  return result;
}
if (typeof module!=='undefined') module.exports={classical_cell,minimize_order};
