"use strict";
// Only the right-hand snapshot is additional. History continues to point at A
// until the user explicitly opens B, and neither selection touches the draft.
const Comparison=(()=>{
  const stage=$('stage'),main=stage.parentElement;
  const pair=document.createElement('section');
  pair.id='pair';pair.hidden=true;
  pair.setAttribute('aria-label','Compared calculations');
  stage.insertBefore(pair,$('visibility'));
  function copy(id) {
    const root=$(id).cloneNode(true);
    for (const el of [root,...root.querySelectorAll('[id]')]) el.id+='-b';
    for (const el of root.querySelectorAll('[data-act]')) el.dataset.act+=':b';
    pair.append(root);
  }
  copy('plot');copy('cut-panel');
  const other=Cut.create('-b');
  let record=null,linked=false,prior=null;
  function same_route(a,b) {
    if (a.plan.kind==='plane') return false;
    if (a.ticks&&(a.plan.path_breaks||[]).join()!==(b.plan.path_breaks||[]).join()) return false;
    const close=(x,y)=>Math.abs(x-y)<1e-9*Math.max(1,Math.abs(x),Math.abs(y));
    if (!a.ticks) return close(a.x[0],b.x[0])&&close(a.x.at(-1),b.x.at(-1));
    // Match actual lifted momenta, not waypoint names or sample indices.
    const route=({model:m,plan:p})=>{
      const dual={vectors:Model.reciprocal(Model.momentum_cell(m.cell))};
      return waypoint_grid(m,p).effective.flatMap(row=>Model.mul(Model.cartesian(dual,row.slice(1)),2*Math.PI/m.units));
    };
    const x=route(a),y=route(b);
    return x.length===y.length&&x.every((v,i)=>close(v,y[i]));
  }
  function sync(suffix,i) {
    if (!record||!linked) return;
    const b=record.data;
    const [from,to,cut]=suffix?[b,result,Cut]:[result,b,other];
    const value=from.x[i];
    let j=nearest(to.x,value);
    // The two endpoints of a break have the same cumulative distance.
    if (i&&from.x[i-1]===value&&to.x[j+1]===to.x[j]) j++;
    else if (from.x[i+1]===value&&j&&to.x[j-1]===to.x[j]) j--;
    cut.select(j,false);
  }
  function start(next) {
    ensure(next.data.plan.kind===result.plan.kind&&is_static(next.data.plan)===is_static(result.plan)&&line_result(next.data.plan)===line_result(result.plan),'Choose the same measurement type.');
    linked=!line_result(result.plan)&&same_route(result,next.data);
    if (!record) prior={limits,energy_limits,contribution};
    record=next;
    pending.clear();
    limits={};energy_limits=full_window();
    if (next.data.plan.linear||contribution>=next.data.channels.length) contribution=0;
    other.reset(next.data);
    if (linked) sync('',Cut.index);
  }
  function end() {
    if (!record) return;
    record=null;other.reset(null);
    ({limits,energy_limits,contribution}=prior);prior=null;
    for (const k of ['y_range','c_range','b_c_range','b_y_range','b_cut_range']) pending.delete(k);
    if (!pair.hidden) {
      stage.insertBefore($('plot'),pair);
      main.insertBefore($('cut-panel'),$('panel').parentElement);
      for (const el of pair.querySelectorAll('.pair-heading')) el.remove();
      pair.hidden=true;
      main.classList.remove('comparing');
    }
    $('chart-b').probe=null;
    $('cut-window-b').replaceChildren();delete $('cut-window-b').dataset.range;
    $('chart-b').width=$('cut-b').width=0;
    for (const id of ['axis-window-b','colour-window-b']) $(id).replaceChildren();
    $('readout-b').replaceChildren();
    $('waypoints-b').replaceChildren();
    $('waypoint-info-b').hidden=true;
  }
  function open_b() {
    const b=record;
    end();RunHistory.activate(b);render();
  }
  function heading(data,label) {
    const {model:m,plan:p}=data;
    const field=Model.local_fields(m)?'Local fields':m.sites[0].field.some(Boolean)?field_label(m.sites[0].field):'';
    const method=data.backend?Backends.label(data.backend)+' LSWT':p.self_consistent?'Quartic':p.linear?'LSWT':'NLSWT';
    const meta=[method,measurement_label(p,m),tex('S = '+quantity(fmt(m.spin))),grid_label(m,p.L),
      thermal_label(p.temperature),field,
      ...(is_static(p)?[]:[with_unit('\\delta = '+quantity(energy_value(p.delta)),Units.energy),energy_window(p)]),
      p.domains?plural(p.domains.weights.filter(Boolean).length,'domain')+
        (p.domains.weights.every(v=>v===p.domains.weights[0])?'':' · '+p.domains.weights.map(decimal).join(' ∶ ')):'',
      p.pinning?'Pinning '+with_unit('\\eta = '+quantity(energy_value(p.pinning)),Units.energy):''];
    const basis=p.kind==='path'?path_coordinates(data,label):'';
    if (data.negative&&!contribution) meta.push('Negative intensity '+decimal(data.negative));
    return '<div class="row"><h2><b>'+label+'</b>'+math_title(m.name,m)+'</h2>'+
      btn(label==='A'?'end_compare':'open_b','Open '+label,'small','aria-label="Open calculation '+label+' alone"')+
      '</div><div class="run-meta">'+meta.filter(Boolean).map(s=>'<span>'+s+'</span>').join('')+basis+'</div>';
  }
  function layout() {
    const b=record.data,plane=b.plan.kind==='plane'||line_result(b.plan);
    const uneven=linked&&(b.x.length!==result.x.length||b.x.some((v,i)=>Math.abs(v-result.x[i])>1e-9));
    if (pair.hidden) {
      main.classList.add('comparing');
      pair.hidden=false;
      for (const suffix of ['','-b']) {
        const title=document.createElement('div');
        title.className='pair-heading';title.id='pair-title'+suffix;
        pair.append(title,$('plot'+suffix),$('cut-panel'+suffix));
      }
    }
    pair.classList.toggle('maps-only',plane);
    $('plot-b').hidden=false;
    $('chart-b').setAttribute('aria-label',contribution_names[contribution]+' · '+geometries[b.plan.kind]);
    $('cut-panel-b').hidden=plane;
    $('waypoints').hidden=!result.ticks;
    $('waypoints-b').hidden=!b.ticks;
    $('readout-b').className='floating';
    $('cut-title').hidden=$('cut-title-b').hidden=!b.ticks;
    patch($('pair-title'),heading(result,'A'));
    patch($('pair-title-b'),heading(b,'B'));
    patch($('run-info'),'<h2>Compare calculations</h2>'+(plane?'':'<span class="muted">'+
      (uneven?'Linked to nearest sample':linked?'Linked momentum':'Independent momenta')+'</span>'));
    patch($('foot'),btn('compare','Change B','','aria-haspopup="dialog"')+btn('end_compare','Done','primary'));
    $('run-alerts').hidden=true;
    patch($('panel'),'');
    other.setup();
  }
  return {get active(){return !!record;},get data(){return record?.data;},get linked(){return linked;},
    start,end,open_b,layout,sync,other};
})();
