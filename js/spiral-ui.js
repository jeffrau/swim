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
  function displayed(q,frame) {
    const v=frame.show(q);
    return frame.axes.map(i=>frame.basis==='cartesian'?v[i]*Units.q:v[i]);
  }
  function details(info,m) {
    const f=Coordinates.reciprocal(m,m.spiral?.basis,true);
    const diff=info.requested_q.some((v,i)=>Math.abs(v-info.effective_q[i])>1e-14);
    return '<span class="spiral-values">'+(diff?'Requested ':'')+label(displayed(info.requested_q,f))+
      (diff?' → Effective '+label(displayed(info.effective_q,f)):'')+' · '+f.label+' '+momentum_units(f)+'</span>'+
      (info.follow_basis?'<p class="hint">Reference spins follow the effective pitch.</p>':'');
  }
  function adjustments(m,p,result) {
    if (p.kind!=='path'||p.waypoint_q!=='nearest') return '';
    let route;
    try {route=waypoint_grid(m,p);} catch {return '';} // Editor reports invalid rows separately.
    if (!route.adjusted.length) return '';
    const frame=result?result_frame(result):Coordinates.reciprocal(m,p.path_basis,true);
    const headers=momentum_headers(frame,'Q');
    const count=route.adjusted.length,id=result?'run-waypoint-changes':'waypoint-changes';
    return '<details class="waypoint-changes" id="'+id+'"'+($(id)?.open?' open':'')+'><summary>'+
      count+(count===1?' waypoint':' waypoints')+' adjusted</summary><p>Requested → Used · '+
      frame.label+' '+momentum_units(frame)+'</p>'+route.adjusted.map(i=>{
        const row=p.path[i];
        const from=displayed(row.slice(1),frame),to=displayed(route.effective[i].slice(1),frame);
        const changes=frame.axes.flatMap((axis,k)=>{
          if (Math.abs(from[k]-to[k])<1e-13) return [];
          const same=fmt(from[k])===fmt(to[k]),show=same?String:fmt;
          return ['<span>'+headers[axis]+' '+show(from[k])+' → '+show(to[k])+'</span>'];
        });
        return '<p><b>'+(i+1)+' '+esc(row[0])+'</b> '+changes.join(' · ')+'</p>';
      }).join('')+'</details>';
  }
  function grid(p) {
    const path=p.kind==='path'&&Model.periodic_axes(model.cell).length;
    if (!model.spiral&&!path) return '';
    const row=(title,key,choice)=>'<div class="row"><b>'+title+'</b>'+
      switches(key,[['exact','Exact'],['nearest','Nearest']],choice??'exact')+'</div>';
    let controls='',content='';
    if (model.spiral) {
      controls+=row('Spiral pitch '+tex(bold('q')),'spiralPolicy',p.spiral_q);
      try {
        const {info}=Spiral.prepare(model,p);
        if (info.requested_q.some((v,i)=>Math.abs(v-info.effective_q[i])>1e-14))
          content+=details(info,model);
        const periodic=Spiral.law(model,p).steps.every(Number.isInteger);
        content+='<p class="hint">'+(periodic?'Periodic':'Twisted')+' boundary · Single domain · Symmetry reuse off</p>';
      } catch(e) {
        content+=problem(e);
        const L=!p.domains&&!path&&suggested_grid(p);
        if (L) content+=btn('fit_grid','Use compatible grid '+grid_label(model,L),'small');
      }
    }
    if (path) {
      controls+=row('Path waypoints '+tex(bold('Q')),'waypointPolicy',p.waypoint_q);
      content+=adjustments(model,p);
    }
    return '<div class="spiral-grid">'+controls+content+'</div>';
  }
  return {panel,overview,selection,action,active,pick,grid,details,adjustments};
})();
