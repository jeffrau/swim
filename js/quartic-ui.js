"use strict";
// Quartic iterations belong to a calculation. They leave the order and
// fields in the model alone, including when the iteration fails.
const QuarticUI=(()=>{
  const pane=$('quartic-tools');
  pane.onkeydown=e=>$('panel').onkeydown(e);
  let expanded=true,last_attempt;
  const blocked=new WeakMap();
  const energy=x=>tex(quantity(Number(x.toPrecision(3))))+' meV';
  function conflict(m) {
    if (!blocked.has(m)) blocked.set(m,cubic_bond(m));
    return blocked.get(m);
  }
  function explain(bond) {
    const {group,link:{a,b}}=bond;
    return math_name(group.name)+' on '+esc(model.sites[a].name)+'–'+esc(model.sites[b].name)+
      ' couples longitudinal and transverse components. Quartic iteration would omit these three-boson terms.';
  }
  function clear_inputs() {
    for (const k of Object.keys(quartic_defaults)) pending.delete(k);
  }
  function select(value) {
    if (running) return;
    if (value==='toggle') {
      if (Object.keys(quartic_defaults).some(k=>pending.get(k)?.error)) return;
      expanded=!expanded;
      return render();
    }
    if (value==='quartic' && (plan.linear||conflict(model))) return;
    clear_inputs();
    expanded=true;
    const settings=value==='reset'?quartic_defaults:quartic_options(plan);
    calculationInput('self_consistent',value,{...settings,self_consistent:value==='off'?'':'quartic'});
  }
  function editor() {
    pane.hidden=workspace!=='calculation'||plan.linear||!model.sites.length;
    pane.inert=!!running;
    if (pane.hidden) {pane.replaceChildren();return false;}
    const bond=conflict(model),active=plan.self_consistent==='quartic';
    const heading='<h2>Self-consistency</h2>';
    if (bond) {
      const reason=explain(bond);
      patch(pane,active?'<div class="row">'+heading+btn('sc:off','Turn off','small')+
        '</div><p class="error">'+reason+'</p>':
        '<details class="cell-info"><summary>'+heading+'<span class="muted">'+tex('H_3\\ne 0')+'</span>'+
        icon('down')+'</summary><p>'+reason+'</p></details>');
      return active;
    }
    const cfg=quartic_options(plan);
    const input=(key,label,aria)=>'<label><span>'+label+'</span>'+num(key,cfg[key],aria,false,String)+'</label>';
    const toggle=active?btn('sc:toggle',icon('down'),'icon order-toggle',
      'aria-label="Iteration settings" aria-expanded="'+expanded+'"'):'';
    const controls=switches('sc',[['off','Off'],['quartic','Quartic']],active?'quartic':'off');
    const settings=active&&expanded?
      '<div class="iteration-grid">'+input('mf_iter','Max iterations','Maximum iterations')+
      input('mu','Initial shift '+tex('\\mu')+' (meV)','Initial diagonal shift in meV')+
      input('mixing','Mixing','Mixing fraction')+input('mf_tol','Tolerance (meV)','Residual tolerance in meV')+'</div>'+
      '<div class="row sc-help"><span>'+tex('\\mu')+' seeds the first solve only.</span>'+
      btn('sc:reset',icon('undo')+' Reset','small','title="Restore iteration defaults"')+'</div>':'';
    const failed=active&&last_attempt?.model===model&&last_attempt.plan===plan;
    patch(pane,'<div class="row sc-heading">'+heading+'<div class="inline">'+controls+toggle+'</div></div>'+
      settings+(failed?'<p class="error" role="alert">'+esc(last_attempt.error)+'</p>':''));
    return false;
  }
  function attach(job) {
    last_attempt=null;
    if (!job.plan.self_consistent) return;
    let last=-Infinity;
    job.on_iteration=(i,r)=>{
      if (job!==running||job.done) return;
      const now=performance.now();
      if (now-last>40||r<=job.plan.mf_tol||i===job.plan.mf_iter) {
        last=now;
        show_progress(job);
      }
    };
  }
  function progress(job) {
    if (!job.plan.self_consistent||job.done) return false;
    const history=job.residuals||[],r=history.at(-1);
    const converged=r<=job.plan.mf_tol;
    $('progress-label').textContent=converged?'Converged · preparing spectrum':
      history.length?'Iteration '+history.length+' / '+job.plan.mf_iter:'Preparing quartic iteration…';
    $('percent').innerHTML=history.length?'Residual '+energy(r):'';
    $('progress').removeAttribute('value');
    return true;
  }
  function failure(job,e) {
    if (!job.plan.self_consistent||job.cancelled||!(/quartic iteration|quartic self-energy/i.test(e.message))) return false;
    const r=job.residuals?.at(-1);
    const error=/did not converge/i.test(e.message)?
      'No convergence after '+plural(job.residuals.length,'iteration')+'. Residual '+r.toExponential(3)+' meV.':
      e.message.replace('initial mu','initial shift');
    last_attempt={model:job.source_model,plan:job.source_plan,error};
    return model===job.source_model&&plan===job.source_plan&&workspace==='calculation';
  }
  function report(data) {
    const r=data.residuals;
    if (!r?.length) return '';
    const {mu,mixing,mf_iter,mf_tol}=quartic_options(data.plan);
    const heading='Quartic · '+plural(r.length,'iteration')+' · Residual '+energy(r.at(-1));
    return '<details class="sc-report" '+($('sc-detail')?.open?'open':'')+' id="sc-detail">'+
      '<summary>'+heading+'</summary><div>Initial '+tex('\\mu = '+quantity(mu))+' meV · Mixing '+mixing+
      ' · Limit '+mf_iter+' · Tolerance '+energy(mf_tol)+'</div></details>';
  }
  function csv() {
    const rows=['iteration,residual_meV'];
    result.residuals.forEach((r,i)=>rows.push([i+1,r].join(',')));
    download(slug(result.model.name)+'-convergence.csv',rows.join('\n')+'\n','text/csv');
  }
  return {editor,select,clear_inputs,attach,progress,failure,report,csv};
})();
