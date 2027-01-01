"use strict";
// Quartic iterations belong to a calculation. They leave the order and
// fields in the model alone, including when the iteration fails.
const QuarticUI=(()=>{
  let expanded=false,last_attempt;
  const energy=x=>with_unit(quantity(Number(energy_value(x).toPrecision(3))),Units.energy);
  const methods={dyson:'Standard (Mourigal et al.)',vertex_product:'Vertex product (Ohyama & Shiba)',mori:'Mori (standard)',mori_angular:'Mori (angular)'};
  function label(p) {
    const name=p.linear?'LSWT':p.self_consistent||p.iterations?
      (!p.corrections?'Quartic (Gaussian)':p.tadpole==='iterate'?'Quartic + tadpole':'Quartic'):'NLSWT';
    const method=p.vertex_product?'vertex_product':p.resummation;
    return method&&method!=='dyson'?name+' · '+methods[method]:name;
  }
  function resummation(p) {
    if (p.linear) return '';
    const gaussian=(p.self_consistent||p.resume_quartic)&&!p.corrections;
    if (is_static(p)) {
      // The static observable uses its own strict response. Never silently
      // downgrade a suspended Mori calculation after a change of settings.
      return p.resume_resummation&&gaussian?
        '<p class="hint">To resume '+methods[p.resume_resummation]+', use one loop or turn self-consistency off.</p>'+
        btn('sc:forget','Use Standard for inelastic','small'):'';
    }
    const key=p.vertex_product?'vertex_product':p.resummation??'dyson';
    const title='Resummation';
    const selector=choose('resummation',Object.entries(methods),key,title,
      v=>gaussian&&(v==='mori'||v==='mori_angular'));
    return '<label class="field response-method"><span>'+title+'</span>'+selector+'</label>'+(gaussian?
      '<p class="hint">To enable Mori, use one loop or turn self-consistency off.</p>':'');
  }
  function choice(p) {
    if (!model.sites.length) return '';
    const active=!!p.self_consistent,linear=p.linear&&Examples.linear_suggestion(model);
    const accepted=minima.get(model)?.gaussian;
    const shortcut=accepted&&(Backends.active(p)||!p.corrections||p.tadpole==='iterate')?
      '<div class="corrected-shortcut">'+btn('sc:corrected','Use Swim · Nonlinear · Quartic','small')+
      '<p class="hint">Expand about the corrected order.'+
      (p.tadpole==='iterate'?' Iterating the tadpole requires a separate solve.':'')+'</p></div>':'';
    if (p.linear&&!linear) return shortcut;
    const legacy=active&&!p.corrections;
    const current=active?(p.tadpole==='iterate'?'iterate':'quartic'):'off';
    const option=(key,text)=>btn('sc:'+key,text,'','aria-pressed="'+(current===key)+'" aria-controls="quartic-tools"'+
      (linear&&key!=='off'?' title="'+suggestion_title(Examples.quartic_suggestion(model))+'"':''));
    const controls='<div class="switch" role="group" aria-label="Self-consistency">'+
      option('off','Off')+option('quartic','Quartic')+option('iterate','Quartic + tadpole')+'</div>';
    const restore=linear&&p.pinning!==linear.pinning?linear_button(linear):'';
    return shortcut+'<div class="sc-option"><div class="field"><span>Self-consistency</span>'+controls+'</div>'+
      '<section id="quartic-tools" aria-label="Quartic iteration"'+(active?'':' hidden')+'>'+
      (legacy?'<div class="row legacy-reference"><span>Gaussian response only</span>'+
        btn('sc:loop','Use one loop','small')+'</div>':'')+
      (active?editor(p):'')+'</section>'+restore+'</div>'+resummation(p);
  }
  function linear_button(linear) {
    return btn('sc:linear','Use linear settings','small','title="Linear, pinning '+energy_value(linear.pinning)+' '+Units.energy+'"');
  }
  function suggestion_title(hint) {
    return 'Nonlinear, initial shift '+energy_value(hint.mu)+' '+Units.energy+', mixing '+hint.mixing+
      (hint.pinning===undefined?'':', pinning '+(hint.pinning?energy_value(hint.pinning)+' '+Units.energy:'off'));
  }
  function quartic_button(hint) {
    return btn('sc:suggestion','Use quartic settings','small','title="'+suggestion_title(hint)+'"');
  }
  function disable(linear=false,settings={}) {
    for (const k of [...Object.keys(quartic_defaults),...Object.keys(settings)]) pending.delete(k);
    const next={...plan,linear,...settings};
    delete next.self_consistent;
    delete next.corrections;
    delete next.tadpole;
    delete next.resume_quartic;
    if (linear) {
      delete next.vertex_product;
      delete next.resume_vertex_product;
      delete next.resummation;
      delete next.resume_resummation;
    }
    plan=next;persist();render();
  }
  function select(value) {
    if (running) return;
    if (value==='corrected') {
      const next=corrected_plan(plan);
      Backends.reset();plan=next;persist();return render();
    }
    if (value==='forget') return calculationInput('resume_resummation',undefined);
    const current=plan.self_consistent&&(plan.tadpole==='iterate'?'iterate':'quartic');
    if (value===current&&current==='quartic'&&!plan.corrections) value='loop';
    if (value==='toggle'||value===current) {
      if (value==='toggle'&&Object.keys(quartic_defaults).some(k=>pending.get(k)?.error)) return;
      expanded=value!=='toggle'||!expanded;
      render();
      if (expanded) $('quartic-tools')?.scrollIntoView({block:'nearest'});
      return;
    }
    if (value==='off') {
      if (current||plan.resume_quartic) disable();
      return;
    }
    const linear=Examples.linear_suggestion(model);
    if (value==='linear'&&linear) return disable(true,linear);
    if (plan.linear&&!linear) return;
    const hint=Examples.quartic_suggestion(model);
    const suggest=plan.linear||value==='suggestion';
    if (suggest&&!hint) return;
    const settings=quartic_options(value==='reset'?hint??{}:plan);
    if (suggest) Object.assign(settings,hint,{linear:false});
    if (['quartic','loop','iterate'].includes(value)) {
      Backends.reset();
      settings.corrections='one_loop';
      settings.tadpole=value==='iterate'?'iterate':'perturbative';
      settings.resume_quartic=undefined;
    }
    for (const k of Object.keys(settings)) pending.delete(k);
    expanded=true;
    calculationInput('self_consistent',value,{...settings,self_consistent:'quartic'});
    $('quartic-tools')?.scrollIntoView({block:'nearest'});
  }
  function iteration_fields(p,label) {
    const cfg=quartic_options(p);
    const input=(key,label,aria)=>'<label><span>'+label+'</span>'+num(key,cfg[key],aria,false,String)+'</label>';
    return field(label,choose('quartic_solver',Object.entries(quartic_methods),cfg.quartic_solver,'Quartic solver'))+
      '<div class="iteration-grid">'+input('mf_iter','Max iterations','Maximum iterations')+
      input('mu','Initial shift '+tex('\\mu')+' ('+Units.energy+')','Initial diagonal shift in '+Units.energy)+
      input('mixing','Mixing','Mixing fraction')+input('mf_tol','Tolerance ('+Units.energy+')','Residual tolerance in '+Units.energy)+'</div>';
  }
  function editor(p) {
    const cfg=quartic_options(p),hint=Examples.quartic_suggestion(model);
    const ready=QuarticMemory.matches(model,p);
    const defaults=quartic_options(hint??{});
    const changed=Object.keys(defaults).some(k=>k!=='quartic_solver'&&cfg[k]!==defaults[k]);
    const summary=expanded?'':'<span class="muted">'+quartic_methods[cfg.quartic_solver]+(changed?' · Custom':'')+'</span>';
    const toggle=btn('sc:toggle','Iteration settings'+summary+icon('down'),'order-toggle',
      'aria-expanded="'+expanded+'"');
    const linear=Examples.linear_suggestion(model);
    const suggest=linear&&Object.entries(hint).every(([k,v])=>p[k]===v)?
      linear_button(linear):
      linear?quartic_button(hint):'';
    const reset=expanded?btn('sc:reset',icon('undo')+' Reset','small','title="Restore iteration defaults"'):'';
    const settings=expanded?
      iteration_fields(p,'Solver')+suggest:'';
    const failed=last_attempt?.model===model&&last_attempt.plan===p;
    return '<div class="row">'+toggle+reset+'</div>'+settings+
      (ready?'<p class="hint">Run will verify and reuse the converged fields.</p>':
        !minima.get(model)?.gaussian&&p.tadpole==='iterate'&&QuarticMemory.matches(model,{...p,tadpole:'perturbative'})?
          '<p class="hint">Iterating the tadpole changes the fields. Choose Quartic to reuse the corrected minimum.</p>':'')+
      (failed?'<p class="error" role="alert">'+esc(last_attempt.error)+'</p>':'');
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
    $('progress-label').textContent=job.reusing?'Checking quartic solution…':converged?'Converged · preparing spectrum':
      history.length?'Iteration '+history.length+' / '+job.plan.mf_iter:'Preparing quartic iteration…';
    $('percent').innerHTML=history.length?'Residual '+energy(r):'';
    $('progress').removeAttribute('value');
    return true;
  }
  function failure(job,e) {
    if (!job.plan.self_consistent||job.cancelled||!(/quartic iteration|quartic self-energy/i.test(e.message))) return false;
    const r=job.residuals?.at(-1);
    const error=r!==undefined&&/did not converge/i.test(e.message)?
      'No convergence after '+plural(job.residuals.length,'iteration')+'. Residual '+scientific(energy_value(r).toExponential(3))+' '+Units.energy+'.':
      e.message.replace('initial mu','initial shift');
    expanded=true;
    last_attempt={model:job.source_model,plan:job.source_plan,error};
    return model===job.source_model&&plan===job.source_plan&&workspace==='calculation';
  }
  function report(data) {
    const r=data.residuals;
    if (!r?.length) return '';
    const {mu,mixing,mf_iter,mf_tol,quartic_solver}=quartic_options(data.plan);
    const ref=data.reference;
    const diagnostics=ref?'<div>Source norms · Classical '+energy(ref.classical)+
      ' · Fluctuation '+energy(ref.fluctuation)+' · Remaining '+energy(ref.remaining)+
      ' · Displacement norm '+scientific(ref.displacement.toExponential(3))+'</div>':'';
    const heading=label(data.plan)+' · '+quartic_methods[quartic_solver]+' · '+(data.quartic_reused?'Reused solution':plural(r.length,'iteration'))+' · Residual '+energy(r.at(-1));
    return '<details class="sc-report" '+($('sc-detail')?.open?'open':'')+' id="sc-detail">'+
      '<summary>'+heading+'</summary><div>'+(data.quartic_reused?'Original solve · '+plural(r.length,'iteration')+' · ':'')+'Initial '+with_unit('\\mu = '+quantity(energy_value(mu)),Units.energy)+' · Mixing '+mixing+
      ' · Limit '+mf_iter+' · Tolerance '+energy(mf_tol)+'</div>'+diagnostics+'</details>';
  }
  function csv() {
    const rows=['iteration,residual_'+Units.eCSV];
    result.residuals.forEach((r,i)=>rows.push([i+1,r*Units.e].join(',')));
    download(slug(result.model.name)+mori_suffix(result.plan)+'-convergence.csv',rows.join('\n')+'\n','text/csv');
  }
  return {choice,label,iteration_fields,select,disable,attach,progress,failure,report,csv};
})();
