"use strict";
// The inspector is view state. Only the requested pitch, signed unit normal
// and preferred coordinate display belong to the model.
const SpiralUI=(()=>{
  const planes={XY:[0,0,1],YZ:[1,0,0],ZX:[0,1,0]};
  let inspected;
  const active=()=>draft?.mode==='spiral';
  const plane=n=>Object.keys(planes).find(key=>planes[key].every((x,i)=>x===n[i]))??'custom';
  const problem=e=>'<p role="alert" class="spiral-error">'+esc(e.message)+'</p>';
  const label=q=>tex(bold('q')+' = '+tuple(q));
  const direction=m=>{
    const axes=Model.periodic_axes(m.cell);
    return axes.find(i=>m.spiral?.q[i]%1)??axes[0]??0;
  };
  function inspect(m) {
    const r=Spiral.law(m);
    if (!inspected||inspected.i>=m.sites.length||!Model.periodic_axes(m.cell).includes(inspected.axis))
      inspected={i:0,t:Model.identity[direction(m)],axis:direction(m)};
    const {i,t}=inspected,s=m.sites[i];
    const spin=Spiral.apply(r.at(t),unit(s.order));
    const axes=Model.periodic_axes(m.cell);
    const directions=axes.length>1?switches('spiralAlong',axes.map(j=>[j,tex(bold('abc'[j]))]),inspected.axis):'';
    const steps=[-1,0,1,2,3].map(j=>{
      const value=mul(Model.identity[inspected.axis],j);
      return btn('spiralCell:'+j,tex(String(j)),'','aria-pressed="'+value.every((x,k)=>t[k]===x)+'"');
    });
    return '<div class="spiral-inspector"><div class="row"><b>Translated cells</b>'+directions+'</div>'+
      '<div class="switch spiral-steps">'+steps.join('')+'</div>'+
      '<div class="row"><span>'+esc(s.name)+' · '+tex(bold('T')+' = '+tuple(t))+'</span>'+
      tex('\\phi = '+angle_label(360*r.phase(t)))+'</div><div class="row">'+
      tex(bold('n')+' = '+tuple(spin.map(v=>Math.abs(v)<1e-13?0:v)))+
      (active()?'':btn('spiralReference:'+i,'Edit reference','small'))+'</div></div>';
  }
  function overview() {
    if (!model.spiral) return '';
    const f=Coordinates.reciprocal(model,model.spiral.basis,true);
    let content='<div class="row">'+label(f.show(model.spiral.q).map(x=>f.basis==='cartesian'?x*Units.q:x))+
      '<small>'+f.label+' · '+momentum_units(f)+'</small></div>';
    try {
      const n=Spiral.normal(model.spiral.axis),key=plane(n);
      content+='<div class="row"><span>Spin plane · '+(key==='custom'?'Custom':key)+'</span>'+tex(bold('u')+' = '+tuple(n))+'</div>';
      if (model.sites.length) content+=inspect(model);
      Spiral.periodic(model);
    } catch (e) {content+=problem(e);}
    return block('Spiral',content,'<div class="inline">'+btn('spiralEdit',icon('edit')+'Edit','small')+
      tool('spiralRemove','trash','Remove spiral')+'</div>');
  }
  function panel() {
    const frame=Coordinates.reciprocal(model,draft.wave_basis,true),q=frame.show(draft.vector);
    const cols=momentum_headers(frame,'q');
    const inputs=axisLabels(cols)+'<div class="vector"><b>'+tex(bold('q'))+'</b>'+
      q.map((x,i)=>num('draft.vector.'+i,x,'Pitch · '+cols[i],!frame.axes.includes(i))).join('')+'</div>';
    const custom=draft.plane==='custom';
    const normal=custom?axisLabels()+vector('draft.axis',draft.axis,'u'):
      '<span class="muted">Normal '+tex('+'+'xyz'[draft.axis.indexOf(1)])+'</span>';
    const options=switches('spiralPlane',[['XY','XY'],['YZ','YZ'],['ZX','ZX'],['custom','Custom']],draft.plane);
    let body='';
    draft.preview=null;
    draft.invalid=true;
    try {
      const next=clone(model);
      next.spiral={q:draft.vector.slice(),axis:Spiral.normal(draft.axis),basis:frame.basis};
      body=inspect(next);
      draft.preview=next;
      Spiral.periodic(next);
      draft.invalid=false;
    } catch (e) {body+=problem(e);}
    return block(model.spiral?'Edit spiral':'Add spiral',
      momentum_switch('wave_basis',model,frame)+inputs+
      '<div class="row spiral-heading"><b>Spin plane</b>'+(custom?'Signed normal':normal)+'</div>'+
      '<div class="spiral-planes">'+options+'</div>'+(custom?normal:'')+
      '<p class="hint">Right-hand rotation about the normal. The spin component along it stays fixed.</p>'+
      body+'<p class="hint">'+plural(model.sites.length,'reference site')+' · Select a copy to inspect its spin.</p>');
  }
  function action(act,k) {
    switch (act) {
      case 'spiralEdit': {
        const s=model.spiral,axis=Spiral.normal(s?.axis??planes.XY);
        draft={mode:'spiral',wave_basis:Coordinates.reciprocal(model,s?.basis,true).basis,
          vector:s?.q.slice()??mul(Model.identity[direction(model)],.25),plane:plane(axis),axis};
        if (!s) inspected=null;
        $('panel').scrollTop=0;render();
        if (!s&&model.cell.dimension===1) view.orient([0,0,1]);
        else view.fit();
        return;
      }
      case 'spiralCancel':
        pending.clear();draft=null;render();view.fit();return;
      case 'spiralApply': {
        if (pending.size||!draft.preview||draft.invalid) return guard_inputs();
        const next=draft.preview;
        draft=null;replace(next);view.fit();return;
      }
      case 'spiralRemove': {
        const next=clone(model),nextPlan=clone(plan);
        delete next.spiral;delete nextPlan.spiral_q;
        inspected=null;replace(next,false,nextPlan);view.fit();return;
      }
      case 'spiralPlane':
        if (draft.plane==='custom') draft.custom=draft.axis;
        draft.plane=k;draft.axis=(planes[k]??draft.custom??draft.axis).slice();
        pending.delete('draft.axis');render();return;
      case 'spiralReference':return selectSite(Number(k),true);
      case 'spiralAlong':
        inspected.axis=Number(k);inspected.t=Model.identity[inspected.axis];render();view.fit();return;
      case 'spiralCell':
        inspected.t=mul(Model.identity[inspected.axis],Number(k));render();return;
    }
  }
  function pick(n) {
    inspected={i:n.i,t:n.t,axis:inspected?.axis??direction(model)};
    render();
    $('panel').querySelector('.spiral-inspector')?.scrollIntoView({block:'nearest'});
  }
  function selection(m) {
    const r=Spiral.law(m);
    const inspectable=tab==='lattice'&&(!draft||active());
    return {axis:inspectable?inspected?.axis??direction(m):direction(m),
      id:inspectable&&inspected?[inspected.i,...inspected.t].join('/'):null,
      order:(i,t)=>Spiral.apply(m.spin_axes??Model.identity,Spiral.apply(r.at(t),m.sites[i].order))};
  }
  function details(info) {
    const diff=info.requested_q.some((v,i)=>v!==info.effective_q[i]);
    return '<span class="spiral-values">'+(diff?'Requested ':'')+label(info.requested_q)+
      (diff?' · Effective '+label(info.effective_q):'')+' · primitive r.l.u.</span>';
  }
  function grid(p) {
    if (!model.spiral) return '';
    const r=Spiral.law(model,p);
    let content=details(r.info);
    try {
      Spiral.prepare(model,p);
      content+='<p class="hint">'+(r.info.policy==='nearest'?'Nearest adjusts the whole calculation. Scattering '+tex(bold('Q'))+' stays fixed. ':'')+(r.steps.every(Number.isInteger)?'Periodic':'Twisted')+' boundary · Single domain · Symmetry reuse off</p>';
    } catch(e) {
      content+=problem(e);
      const L=!p.domains&&p.kind!=='path'&&suggested_grid(p);
      if (L) content+=btn('fit_grid','Use compatible grid '+grid_label(model,L),'small');
    }
    return '<div class="spiral-grid"><div class="row"><b>Spiral pitch</b>'+
      switches('spiralPolicy',[['exact','Exact'],['nearest','Nearest']],r.info.policy)+'</div>'+content+'</div>';
  }
  return {panel,overview,selection,action,active,pick,grid,details};
})();
