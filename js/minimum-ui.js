"use strict";
let minimum_job=null,minimum_result=null;

function minimum_controls() {
  if (!model.sites.length || (!model.groups.length&&!model.sites.some(s=>norm(s.field)))) return '';
  const info=minimum_result?.model===model && minimum_result.spin===plan.spin?minimum_result:null;
  const label=info?'<i>E</i> = '+Number(info.energy.toPrecision(7))+' meV/cell':
    'Classical order · <i>S</i> = '+fmt(plan.spin);
  return '<div class="minimum"><div class="row">'+
    (minimum_job?'<span id="relaxing">Finding minimum…</span>'+btn('stop_minimum','Stop','small'):
      '<span class="muted">'+label+'</span>'+btn('find_minimum','Find minimum','small',
        'title="Relax the spins in this periodic cell from the current order and four more starting points"'))+
    '</div>'+(info?'<div class="minimum-info" role="status">'+esc(info.message)+'</div>':'')+'</div>';
}

function stop_minimum() {
  minimum_job?.worker.terminate();
  minimum_job=null;
}
function find_minimum() {
  if (minimum_job || draft) return;
  const cell=classical_cell(model,plan.spin);
  const source=minimize_order.toString()+'\nself.onmessage=({data})=>{'+
    'try {const result=minimize_order(data,(start,count)=>postMessage({start,count}));postMessage({result});}'+
    'catch(e){postMessage({error:e.message});}}';
  const url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
  let worker;
  try {worker=new Worker(url);} finally {URL.revokeObjectURL(url);}
  const job=minimum_job={worker,model,spin:plan.spin};
  minimum_result=null;
  render();
  function finish(result,error) {
    if (job!==minimum_job) return;
    stop_minimum();
    if (job.model!==model || job.spin!==plan.spin) return;
    if (error) {render();message(error);return;}
    const {order,initial_energy,energy,residual,converged}=result;
    if (!converged || energy>initial_energy+Math.abs(initial_energy)*1e-12) {
      render();
      message('No converged improvement. Order unchanged. Residual '+residual.toExponential(2)+'.');
      return;
    }
    try {
      const changed=order.some((v,i)=>Math.abs(v-cell.order[i])>1e-13);
      if (changed) edit(m=>m.sites.forEach((s,i)=>s.order=order.slice(3*i,3*i+3)));
      minimum_result={model,spin:plan.spin,energy,message:(changed?'Order updated':'Order unchanged')+
        ' · Local search at S = '+fmt(plan.spin)+' · Residual '+residual.toExponential(1)};
      render();
    } catch(e) {render();message(e);}
  }
  worker.onmessage=({data})=>{
    if (job!==minimum_job) return;
    if (data.count) {
      const status=$('relaxing');
      if (status) status.textContent='Start '+(data.start+1)+' of '+data.count+'…';
    } else finish(data.result,data.error);
  };
  worker.onerror=e=>finish(null,e.message||'The local minimizer could not start.');
  try {worker.postMessage(cell);} catch (e) {finish(null,e.message);}
}
