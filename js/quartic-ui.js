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
    if (!model.sites.length) return '';
    if (p.linear) {
      const linear=Examples.linear_suggestion(model);
      if (!linear||conflict(model)) return '';
      const restore=p.pinning!==linear.pinning?linear_button(linear):'<span>Example</span>';
      return '<div class="field">'+restore+quartic_button(Examples.quartic_suggestion(model))+'</div>';
    }
    const bond=conflict(model);
    if (bond) return '<details class="cell-info cubic-info"><summary>Self-consistency'+
      '<span>'+tex('H_3\\ne 0')+'</span>'+icon('down')+'</summary><p>'+explain(bond)+'</p></details>';
    return '<div class="field"><span>Self-consistency</span>'+
      switches('sc',[['off','Off'],['quartic','Quartic']],p.self_consistent?'quartic':'off')+'</div>';
  }
  function linear_button(linear) {
    return btn('sc:linear','Use linear settings','small','title="Linear, pinning '+linear.pinning+' meV"');
  }
  function quartic_button(hint) {
    const title='Nonlinear, initial shift '+hint.mu+' meV, mixing '+hint.mixing+
      (hint.pinning===undefined?'':', pinning '+(hint.pinning?hint.pinning+' meV':'off'));
    const label=hint.pinning===undefined?'Use '+tex('\\mu='+quantity(hint.mu))+' meV, mixing '+hint.mixing:'Use quartic settings';
    return btn('sc:suggestion',label,'small','title="'+title+'"');
  }
  function disable(linear=false,settings={}) {
    for (const k of [...Object.keys(quartic_defaults),...Object.keys(settings)]) pending.delete(k);
    const next={...plan,linear,...settings};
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
    const linear=Examples.linear_suggestion(model);
    if (value==='linear'&&linear) return disable(true,linear);
    if ((plan.linear&&!(linear&&value==='suggestion'))||conflict(model)) return;
    const suggestion=Examples.quartic_suggestion(model);
    if (value==='suggestion'&&!suggestion) return;
    const settings=value==='reset'?quartic_defaults:value==='suggestion'?
      {...quartic_options(plan),...suggestion,linear:false}:quartic_options(plan);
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
    const linear=Examples.linear_suggestion(model);
    const suggest=linear&&Object.entries(hint).every(([k,v])=>plan[k]===v)?
      linear_button(linear):
      hint?quartic_button(hint):tex('\\mu')+' seeds the first solve only.';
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
