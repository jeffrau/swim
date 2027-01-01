"use strict";
let minimum_job=null,gaussian_order=false,order_settings_open=false,use_corrected=true;
function toggle_minimum_settings() {
  if (minimum_job||order_settings_open&&[...pending.values()].some(p=>p.error)) return;
  order_settings_open=!order_settings_open;
  show_order_tools();
  $('order-tools').scrollTop=0;
}
function corrected_plan(p) {
  const next={...p,...quartic_options(p),linear:false,self_consistent:'quartic',
    corrections:'one_loop',tadpole:'perturbative'};
  delete next.resume_quartic;
  return validatePlan(next,model.cell.dimension);
}
function order_settings(active) {
  const p=plan,starts=p.order_starts??1;
  const summary=grid_label(model,p.L)+' · '+plural(starts,'start');
  const toggle=btn('order_settings','Search settings'+icon('down'),'small order-toggle',
    'aria-expanded="'+order_settings_open+'"'+(active?' disabled':''));
  const header='<div class="row search-options">'+toggle+'<span class="muted">'+summary+'</span></div>';
  const use='<label class="minimum-apply"><input type="checkbox" id="use-corrected" '+
    (use_corrected?'checked ':'')+(active?'disabled':'')+'>Use Swim · Nonlinear · Quartic</label>';
  if (!order_settings_open) return header+use;
  const entry=(k,title,v)=>'<label><span>'+title+'</span>'+num(k,v,title,false,String)+'</label>';
  const temperature=Units.temp==='K'?'Temperature (K)':'kᵦT ('+Units.energy+')';
  return header+'<fieldset class="order-options" '+(active?'disabled':'')+'>'+
    '<div class="iteration-grid">'+entry('order_starts','Starting orders',starts)+
    entry('order_seed','Random seed',p.order_seed??19)+entry('angular_steps','Max order steps',p.angular_steps??100)+
    entry('angular_tol','Torque tolerance ('+Units.energy+')',p.angular_tol??1e-7)+'</div>'+
    '<p class="hint">Start from the displayed spins. Extra starts relax random spins classically first. Keep the lowest converged free energy.</p>'+
    '<b>Shared with Calculation</b>'+grid_controls(model,p)+
    '<div class="iteration-grid">'+entry('temperature',temperature,p.temperature??0)+
    '<label><span>Order pinning ('+Units.energy+')</span>'+pin_input(p)+'</label></div>'+
    QuarticUI.iteration_fields(p,'Quartic solver')+
    '<p class="hint">During the search, the solver tightens the field tolerance to at most '+with_unit(quantity(energy_value(1e-10)),Units.energy)+
    ' and 1% of the torque tolerance.'+(model.spiral?' The effective pitch stays fixed.':'')+'</p></fieldset>'+use;
}
function order_objective(key) {
  if (minimum_job) return;
  gaussian_order=key==='gaussian';
  show_order_tools();
}
const minima=new WeakMap(),domain_views=new WeakMap();
const small_editor=matchMedia('(max-width:850px), (max-height:925px)');
let compact_order=small_editor.matches;

function toggle_order(compact=!compact_order) {
  const pane=$('order-tools');
  compact_order=compact;
  pane.classList.toggle('compact-order',compact_order);
  pane.classList.toggle('editing-search',gaussian_order&&order_settings_open&&!compact_order);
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
  const saved=minima.get(model);
  const result=saved&&!!saved.gaussian===gaussian_order&&
    (!saved.gaussian||saved.plan===plan)?saved:null;
  const active=minimum_job?.visible,view=domain_views.get(model);
  const spin=$('panel').querySelector('[data-set=spin]');
  if (spin) spin.disabled=!!active;
  const can_run=model.dipolar?.enabled || model.groups.length || model.sites.some(s=>norm(s.field)||s.anisotropy);
  const toggle=(key,label,selected)=>btn('objective:'+key,label,'',
    'aria-pressed="'+selected+'"'+(active?' disabled':''));
  const objective='<div class="field order-objective"><span>Minimize</span>'+
    '<div class="switch" role="group" aria-label="Order objective">'+
    toggle('classical','Classical',!gaussian_order)+toggle('gaussian','Corrected',gaussian_order)+'</div></div>';
  const details=gaussian_order?'<div class="gaussian-settings">'+order_settings(active)+'</div>':'';
  const status=active?'<span id="relaxing">Finding minimum…</span>':
    result?'<span class="minimum-info" title="Local search in the current cell · '+plural(model.sites.length,'spin')+' · S = '+fmt(model.spin)+' · Residual '+scientific(result.residual.toExponential(2))+'">'+
      '<span>'+result.message+'</span><span class="minimum-energy">'+with_unit((result.gaussian?'F':'E')+' = '+quantity(Number(energy_value(result.energy).toPrecision(7))),Units.energy)+'/cell</span></span>':
    '';
  pane.classList.toggle('compact-order',compact_order);
  pane.classList.toggle('editing-search',gaussian_order&&order_settings_open&&!compact_order);
  let html='<div class="row order-head"><h2>Magnetic order</h2><div class="inline">'+
    (model.spiral?'':btn('domains','Domains','small','aria-expanded="'+!!view+'" '+(active||!model.sites.length?'disabled':'')))+
    (active?btn('stop_minimum','Stop','small search'):
      btn('find_minimum',gaussian_order?'Minimize '+tex('F'):'Find minimum','small search',(can_run?'':'disabled ')+
        (gaussian_order?'title="Relax the current order using the centred quartic free energy and Calculation settings."':
          'title="Relax the spins in the current cell from five starting points. Use a supercell for longer periods."')))+
    btn('toggle_order',icon('down'),'icon order-toggle','title="Magnetic order settings" aria-label="Magnetic order settings" aria-expanded="'+!compact_order+'"')+
    '</div></div>'+objective+details+'<div class="order-status muted" role="status">'+status+'</div>';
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
  if (result?.note) html+='<div class="order-note muted">'+esc(result.note)+'</div>';
  patch(pane,html);
  if ($('use-corrected')) $('use-corrected').checked=use_corrected;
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
    if (e.target.id==='use-corrected') use_corrected=e.target.checked;
    if (e.target.dataset.set&&e.target.tagName==='SELECT') return $('panel').onchange(e);
    if (e.target.id==='domain-index') select_domain(Number(e.target.value)-domain_views.get(model).index);
    if (e.target.id==='reverse-domains') open_domains(e.target.checked);
  } catch (error) {message(error);}
};

function stop_minimum() {
  clearTimeout(minimum_job?.timer);
  minimum_job?.close();
  minimum_job=null;
}
function classical_worker() {
  const source=swim_minimum.toString()+'\n'+minimize_order.toString()+'\nself.onmessage=({data})=>{'+
    'try {const result=minimize_order(data,(start,count)=>postMessage({start,count}),data.starts);postMessage({result});}'+
    'catch(e){postMessage({error:e.message});}}';
  const url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
  try {return new Worker(url);} finally {URL.revokeObjectURL(url);}
}
// Keep candidate orders and large trial fields out of the project and history.
// Exactly one accepted order and its matching plan become a single Undo step.
async function corrected_search(job,cell,iteration) {
  const {model:m,plan:p}=job,starts=p.order_starts??1;
  let state=p.order_seed??19,success=0,best,failure;
  const uniform=()=>((state=(Math.imul(1664525,state)+1013904223)>>>0)/4294967296);
  const random=()=>{
    const z=2*uniform()-1,a=2*Math.PI*uniform(),r=Math.sqrt(1-z*z);
    return [r*Math.cos(a),r*Math.sin(a),z];
  };
  const base=starts>1?classical_cell(m.spiral?Spiral.periodic(m,p):m):null;
  for (let i=0;i<starts;++i) {
    if (job!==minimum_job) return;
    job.start=i;
    let worker;
    try {
      let config=cell;
      if (i) {
        // A random, unrelaxed seed often has an indefinite bare Hamiltonian.
        // Warm it up independently, then rank by corrected free energy only.
        const w=classical_worker();
        const trial=await new Promise((resolve,reject)=>{
          job.close=()=>{w.terminate();reject(new DOMException('Stopped','AbortError'));};
          w.onerror=e=>reject(Error(e.message));
          w.onmessage=({data})=>{
            if (data.error) reject(Error(data.error));
            if (data.result) resolve(data.result);
          };
          w.postMessage({...base,order:m.sites.flatMap(random),starts:1});
        }).finally(()=>w.terminate());
        if (job!==minimum_job) return;
        const seed=clone(m);
        seed.sites.forEach((s,k)=>s.order=trial.order.slice(3*k,3*k+3));
        config=gaussian_input(seed,p);
      }
      worker=new swim_static({...config,on_iteration:iteration});
      job.close=()=>worker.close();
      const candidate=await worker.relax_order();
      if (job!==minimum_job) return;
      ensure(candidate.converged&&Number.isFinite(candidate.energy)&&candidate.order.every(Number.isFinite)&&
        candidate.energy<=candidate.initial_energy+Math.abs(candidate.initial_energy)*1e-12,
        'The corrected search did not find a stable descending solution.');
      ++success;
      if (!best||candidate.energy<best.energy-1e-13*Math.max(1,Math.abs(best.energy)))
        best={...candidate,start:i+1};
    } catch (error) {
      if (job!==minimum_job) return;
      failure??=error;
    } finally {worker?.close();}
  }
  if (!best) throw failure;
  return {...best,success,starts};
}
function find_minimum() {
  if (minimum_job || draft) return;
  const gaussian=gaussian_order;
  const cell=gaussian?gaussian_input(model,plan):classical_cell(model);
  if (gaussian) ensure(globalThis.swim_static?.prototype.relax_order,'Reload Studio with the current order solver.');
  const initial=model.sites.flatMap(s=>Model.unit(s.order));
  let trial=0,last=0;
  const iteration=(step,r)=>{
    if (step===1) ++trial;
    if (job!==minimum_job||!job.visible||performance.now()-last<90) return;
    last=performance.now();
    const status=$('relaxing');
    if (status) status.textContent=(plan.order_starts>1?'Start '+(job.start+1)+' / '+plan.order_starts+' · ':'')+'Trial '+trial+' · Iteration '+step+' · Residual '+
      energy_value(r).toExponential(2)+' '+Units.energy;
  };
  const worker=gaussian?null:classical_worker();
  const job=minimum_job={model,plan,apply:gaussian&&use_corrected,close:()=>worker?.terminate()};
  $('order-tools').scrollTop=0;
  // Fast jobs should make just one visible edit. Longer jobs update only
  // the fixed order controls, leaving the editor, camera and focus alone.
  job.timer=setTimeout(()=>{
    if (minimum_job===job) {job.visible=true;compact_order=false;show_order_tools();}
  },120);
  function finish(result,error) {
    if (job!==minimum_job) return;
    stop_minimum();
    if (job.model!==model||job.plan!==plan) return;
    compact_order=false;
    if (error) {
      if (gaussian) {
        order_settings_open=true;
        $('order-tools').scrollTop=0;
      }
      show_order_tools();message(error);return;
    }
    const {order,initial_energy,energy,residual,converged}=result;
    if (result.unstable) {
      show_order_tools();
      message('The search stopped at an unstable stationary point. Order unchanged.');
      return;
    }
    if (!converged || !Number.isFinite(energy) || energy>initial_energy+Math.abs(initial_energy)*1e-12) {
      show_order_tools();
      message(converged?'The converged order had higher energy. Order unchanged.':
        'Search did not converge. Order unchanged. Residual '+scientific(residual.toExponential(2))+
        ' after '+result.iteration+' steps in the lowest-energy trial.');
      return;
    }
    try {
      ensure(order.length===initial.length&&order.every(Number.isFinite),'Invalid relaxed order. Order unchanged.');
      const changed=order.some((v,i)=>Math.abs(v-initial[i])>1e-13);
      const nextPlan=job.apply?corrected_plan(plan):plan;
      const next=changed||job.apply?clone(model):model;
      if (changed) next.sites.forEach((s,i)=>s.order=order.slice(3*i,3*i+3));
      let note='';
      if (gaussian) {
        if (next.symmetry) Symmetry.rebuild(next);
        else Model.validate(next);
        const cached=QuarticMemory.remember(next,nextPlan,result);
        if (result.starts>1) note=result.success+' of '+result.starts+' converged · Best start '+result.start+'. ';
        if (!job.apply) note+='Calculation unchanged. Use Swim with Quartic to expand about this order.';
        else if (!cached) note+='Fields could not be cached. Run will recompute them.';
        if (job.apply) Backends.reset();
        order_settings_open=false;
        $('order-tools').scrollTop=0;
      }
      minima.set(next,{energy,residual,gaussian,plan:gaussian?nextPlan:null,note,
        message:changed?'Order updated':gaussian?'Stationary order':'No lower energy found'});
      const view=domain_views.get(model);
      if (changed && view) domain_views.set(next,{...Domains.orbit(next,view.reverse),base:next,reverse:view.reverse,index:0});
      if (changed||job.apply) replace(next,false,nextPlan);
      else show_order_tools();
    } catch(e) {render();message(e);}
  }
  if (gaussian) {
    corrected_search(job,cell,iteration).then(result=>finish(result),error=>finish(null,error));
    return;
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
