"use strict";
let minimum_job=null;
const minima=new WeakMap(),domain_views=new WeakMap();
const small_editor=matchMedia('(max-width:850px), (max-height:925px)');
let compact_order=small_editor.matches;

function toggle_order(compact=!compact_order) {
  const pane=$('order-tools');
  compact_order=compact;
  pane.classList.toggle('compact-order',compact_order);
  pane.querySelector('.order-toggle')?.setAttribute('aria-expanded',String(!compact_order));
}
small_editor.addEventListener('change',()=>toggle_order(small_editor.matches));

function domain_label(order,index) {
  const name='Domain '+(index+1);
  const mean=mul(order.reduce(add),1/order.length);
  if (norm(mean)<1e-6) return name;
  const direction=unit(mean);
  const axis=direction.findIndex(x=>Math.abs(x)>1-1e-10);
  return axis<0?name:name+' · '+(direction[axis]>0?'+':'−')+'xyz'[axis];
}

function show_order_tools() {
  const pane=$('order-tools');
  pane.hidden=workspace!=='model' || !!draft;
  if (pane.hidden) {pane.replaceChildren();return;}
  const result=minima.get(model);
  const active=minimum_job?.visible,view=domain_views.get(model);
  const spin=$('panel').querySelector('[data-set=spin]');
  if (spin) spin.disabled=!!active;
  const can_run=model.dipolar?.enabled || model.groups.length || model.sites.some(s=>norm(s.field)||s.anisotropy);
  const status=active?'<span id="relaxing">Finding minimum…</span>':
    result?'<span class="minimum-info" title="Local search in the current cell · '+plural(model.sites.length,'spin')+' · S = '+fmt(model.spin)+' · Residual '+scientific(result.residual.toExponential(2))+'">'+
      '<span>'+result.message+'</span><span class="minimum-energy">'+with_unit('E = '+quantity(Number(energy_value(result.energy).toPrecision(7))),Units.energy)+'/cell</span></span>':
    '';
  pane.classList.toggle('compact-order',compact_order);
  let html='<div class="row order-head"><h2>Magnetic order</h2><div class="inline">'+
    (model.spiral?'':btn('domains','Domains','small','aria-expanded="'+!!view+'" '+(active||!model.sites.length?'disabled':'')))+
    (active?btn('stop_minimum','Stop','small search'):
      btn('find_minimum','Find minimum','small search',(can_run?'':'disabled ')+
        'title="Relax the spins in the current cell from five starting points. Use a supercell for longer periods."'))+
    btn('toggle_order',icon('down'),'icon order-toggle','title="Magnetic order settings" aria-label="Magnetic order settings" aria-expanded="'+!compact_order+'"')+
    '</div></div><div class="order-status muted" role="status">'+status+'</div>';
  if (view) {
    const {orders,index,operations,reverse,zero}=view,n=orders.length;
    const axes=Domains.axis_labels(view.base,view.rotations);
    const description=operations?plural(operations,'spatial operation')+' preserve'+(operations===1?'s':'')+' the model':
      'No symmetry group specified';
    html+='<div class="domain-choices"><div class="row"><b>'+plural(n,'distinct order')+'</b><div class="inline">'+
      btn('domain_step:-1',icon('right'),'icon previous','aria-label="Previous domain" '+(n<2||active?'disabled':''))+
      '<select id="domain-index" aria-label="Domain" '+(n<2||active?'disabled':'')+'>'+
      orders.map((order,i)=>{
        const axis=axes[i];
        const label=axis&&view.translations?'Domain '+(i+1)+' · '+axis:domain_label(order,i);
        return '<option value="'+i+'" '+(i===index?'selected':'')+'>'+label+'</option>';
      }).join('')+
      '</select>'+btn('domain_step:1',icon('right'),'icon','aria-label="Next domain" '+(n<2||active?'disabled':''))+
      '</div></div><div class="muted">'+description+'</div>'+
      (zero?'<label><input id="reverse-domains" type="checkbox" '+(reverse?'checked ':'')+(active?'disabled':'')+'> Include time reversal</label>':
        '<span class="muted">Time reversal excluded by the field.</span>')+'</div>';
  }
  patch(pane,html);
}
function open_domains(reverse) {
  // Preserve numbering while toggling time reversal. When leaving a
  // reversed-only coset, start the spatial orbit at the current order.
  const prior=domain_views.get(model);
  const keep=prior && prior.index<prior.spatial;
  const base=keep?prior.base:model;
  const orbit=Domains.orbit(base,reverse);
  domain_views.set(model,{...orbit,base,index:keep?prior.index:0,reverse:orbit.zero&&reverse});
  show_order_tools();
}
function toggle_domains() {
  if (minimum_job) return;
  if (domain_views.delete(model)) return show_order_tools();
  open_domains(!model.symmetry);
}
function select_domain(delta) {
  const view=domain_views.get(model);
  if (!view || minimum_job) return;
  const n=view.orders.length,index=(view.index+delta+n)%n;
  if (index===view.index) return;
  const next=Domains.select(view.base,view,index),info=minima.get(model);
  domain_views.set(next,{...view,index});
  if (info) minima.set(next,{...info,message:'Symmetry-related order'});
  const next_plan=Domains.change_cell(plan,model,next);
  Examples.equivalent_order(view.base,next);
  replace(next,false,next_plan);
}
document.getElementById('order-tools').onkeydown=e=>$('panel').onkeydown(e);
document.getElementById('order-tools').onchange=e=>{
  try {
    if (e.target.id==='domain-index') select_domain(Number(e.target.value)-domain_views.get(model).index);
    if (e.target.id==='reverse-domains') open_domains(e.target.checked);
  } catch (error) {message(error);}
};

function stop_minimum() {
  clearTimeout(minimum_job?.timer);
  minimum_job?.worker.terminate();
  minimum_job=null;
}
function find_minimum() {
  if (minimum_job || draft) return;
  const cell=classical_cell(model);
  const source=swim_minimum.toString()+'\n'+minimize_order.toString()+'\nself.onmessage=({data})=>{'+
    'try {const result=minimize_order(data,(start,count)=>postMessage({start,count}));postMessage({result});}'+
    'catch(e){postMessage({error:e.message});}}';
  const url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
  let worker;
  try {worker=new Worker(url);} finally {URL.revokeObjectURL(url);}
  const job=minimum_job={worker,model};
  // Fast jobs should make just one visible edit. Longer jobs update only
  // the fixed order controls, leaving the editor, camera and focus alone.
  job.timer=setTimeout(()=>{
    if (minimum_job===job) {job.visible=true;compact_order=false;show_order_tools();}
  },120);
  function finish(result,error) {
    if (job!==minimum_job) return;
    stop_minimum();
    if (job.model!==model) return;
    compact_order=false;
    if (error) {show_order_tools();message(error);return;}
    const {order,initial_energy,energy,residual,converged}=result;
    if (result.unstable) {
      show_order_tools();
      message('The search stopped at an unstable stationary point. Order unchanged.');
      return;
    }
    if (!converged || energy>initial_energy+Math.abs(initial_energy)*1e-12) {
      show_order_tools();
      message(converged?'The converged order had higher energy. Order unchanged.':
        'Search did not converge. Order unchanged. Residual '+scientific(residual.toExponential(2))+
        ' after '+result.iteration+' steps in the lowest-energy trial.');
      return;
    }
    try {
      const changed=order.some((v,i)=>Math.abs(v-cell.order[i])>1e-13);
      const next=changed?clone(model):model;
      if (changed) next.sites.forEach((s,i)=>s.order=order.slice(3*i,3*i+3));
      minima.set(next,{energy,residual,message:changed?'Order updated':'No lower energy found'});
      const view=domain_views.get(model);
      if (changed && view) domain_views.set(next,{...Domains.orbit(next,view.reverse),base:next,reverse:view.reverse,index:0});
      if (changed) replace(next);
      else show_order_tools();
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
