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
  function choice(p) {
    if (p.linear||!model.sites.length) return '';
    const bond=conflict(model);
    if (bond) return '<details class="cell-info cubic-info"><summary>Self-consistency'+
      '<span>'+tex('H_3\\ne 0')+'</span>'+icon('down')+'</summary><p>'+explain(bond)+'</p></details>';
    return '<div class="field"><span>Self-consistency</span>'+
      switches('sc',[['off','Off'],['quartic','Quartic']],p.self_consistent?'quartic':'off')+'</div>';
  }
  function disable(linear=false) {
    for (const k of Object.keys(quartic_defaults)) pending.delete(k);
    const next={...plan,linear};
    delete next.self_consistent;
    for (const k of Object.keys(quartic_defaults)) delete next[k];
    plan=next;persist();render();
  }
  function select(value) {
    if (running) return;
    if (value==='toggle') {
      if (Object.keys(quartic_defaults).some(k=>pending.get(k)?.error)) return;
      expanded=!expanded;
      return render();
    }
    if (value==='off') return disable();
    if (plan.linear||conflict(model)) return;
    const suggestion=Examples.quartic_suggestion(model);
    if (value==='suggestion'&&(!plan.self_consistent||!suggestion)) return;
    const settings=value==='reset'?quartic_defaults:value==='suggestion'?suggestion:quartic_options(plan);
    for (const k of Object.keys(settings)) pending.delete(k);
    expanded=true;
    calculationInput('self_consistent',value,{...settings,self_consistent:'quartic'});
  }
  function editor() {
    pane.hidden=workspace!=='calculation'||!plan.self_consistent||!model.sites.length;
    pane.inert=!!running;
    if (pane.hidden) {pane.replaceChildren();return false;}
    const bond=conflict(model),off=btn('sc:off','Turn off','small');
    const heading='<h2>Quartic iteration</h2>';
    if (bond) {
      patch(pane,'<div class="row">'+heading+off+'</div><p class="error">'+explain(bond)+'</p>');
      return true;
    }
    const cfg=quartic_options(plan),hint=Examples.quartic_suggestion(model);
    const input=(key,label,aria)=>'<label><span>'+label+'</span>'+num(key,cfg[key],aria,false,String)+'</label>';
    const toggle=btn('sc:toggle',icon('down'),'icon order-toggle',
      'aria-label="Iteration settings" aria-expanded="'+expanded+'"');
    const suggest=hint?btn('sc:suggestion','Use '+tex('\\mu='+quantity(hint.mu))+' meV, mixing '+hint.mixing,
      'small','title="Use the suggested initial shift and mixing for this example"'):tex('\\mu')+' seeds the first solve only.';
    const settings=expanded?
      '<div class="iteration-grid">'+input('mf_iter','Max iterations','Maximum iterations')+
      input('mu','Initial shift '+tex('\\mu')+' (meV)','Initial diagonal shift in meV')+
      input('mixing','Mixing','Mixing fraction')+input('mf_tol','Tolerance (meV)','Residual tolerance in meV')+'</div>'+
      '<div class="row sc-help">'+suggest+
      btn('sc:reset',icon('undo')+' Reset','small','title="Restore iteration defaults"')+'</div>':'';
    const failed=last_attempt?.model===model&&last_attempt.plan===plan;
    patch(pane,'<div class="row sc-heading">'+heading+'<div class="inline">'+off+toggle+'</div></div>'+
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
  return {editor,select,choice,disable,attach,progress,failure,report,csv};
})();
