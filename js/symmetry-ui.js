"use strict";
// Only the orbit representatives and independent coefficients are user inputs.
// The canvas, planning tab and solver consume the expanded primitive model.
const SymmetryUI=(()=>{
const S=Symmetry;
const seeds={square:[61,'a'],triangular:[80,'a'],honeycomb:[80,'b'],kagome:[80,'d'],
  cubic:[221,'a'],bcc:[229,'a'],fcc:[225,'a'],hexagonal:[191,'a'],diamond:[227,'a'],pyrochlore:[227,'c']};
const label=info=>info.hm.replaceAll(' ','').replace(/_(\d)/g,(_,i)=>'₀₁₂₃₄₅₆₇₈₉'[i]);
const wyLabel=w=>w[0]+w[1];
const free=w=>[0,1,2].filter(i=>w[2].includes('xyz'[i]));
const info=()=>S.byModel(model);
const newOrbit=letter=>({letter,xyz:[.173,.276,.372]});
let inspected=0,symbolic=false;
const resetSelection=()=>{inspected=0;};
function inspect(i) {
  inspected=Math.max(0,i);
  render();
}
function start(d,n,seed) {
  const next=S.create(d,n,model.spin),data=S.byModel(next);
  next.name=label(data)+' model';
  if (seed) {
    next.symmetry.orbits.push(newOrbit(seeds[seed][1]));
    if (seed==='honeycomb') next.symmetry.params.a=Math.sqrt(3);
    S.rebuild(next);
    if (seed==='honeycomb'||seed==='diamond') next.sites[1].order[2]=-1;
  }
  const path={F:'fcc',I:'bcc'}[data.centering]||(['Hexagonal','Trigonal'].includes(data.system)&&data.centering==='P'?'hexagonal':'square');
  resetSelection();
  replace(next,true,defaultPlan(path));
  $('panel').scrollTop=0;
}
function cell(reset) {
  const d=model.cell.dimension,g=info(),s=model.symmetry;
  const title=d===3?'Space group':'Layer group';
  const groups=S.tables[d].slice(1).map(x=>[x.number,x.number+'   ·   '+label(x)]);
  const {slots,extra}=S.parameter_slots(d,g),keys=S.fields(d,g);
  const parameter=k=>num('symmetry.params.'+k,s.params[k],'Conventional '+k);
  const rows=model.cell.vectors.slice(0,d).map((v,i)=>
    '<div class="vector"><b>'+tex(bold('abc'[i]))+'</b>'+
    v.map((x,j)=>{
      const index=i*3+j,key=slots[index];
      if (key) return parameter(key);
      return '<input class="num" disabled data-primitive="'+index+'" aria-label="Primitive '+'abc'[i]+
        ' '+'xyz'[j]+', determined by symmetry" value="'+fmt(x)+'">';
    }).join('')+'</div>').join('');
  const more=extra.map(k=>field(tex(scalar(k))+('abc'.includes(k)?'':' (°)'),parameter(k))).join('');
  const constraints=[g.system];
  if (g.centering!=='P') {
    const name={A:'A-centred',C:'C-centred',I:'Body-centred',F:'Face-centred',R:'Rhombohedral'};
    constraints.push(name[g.centering],'primitive vectors');
  } else {
    if (!keys.includes('b')) constraints.push(tex(d===3&&!keys.includes('c')?'a=b=c':'b=a'));
    const right=[...(d===3?'αβγ':'γ')].filter(k=>!keys.includes(k)&&(k!=='γ'||S.fixed_gamma(g)===90));
    if (right.length) constraints.push(tex(right.map(scalar).join('=')+'=90^\\circ'));
    if (S.fixed_gamma(g)!==90) constraints.push(tex('\\gamma='+S.fixed_gamma(g)+'^\\circ'));
  }
  return '<div class="row cell-choice"><span>'+title+'</span>'+choose('groupNumber',groups,g.number,title)+reset+'</div>'+
    '<div class="sym-cell" role="group" aria-label="Primitive cell vectors">'+axisLabels()+rows+'</div>'+
    (more?'<div class="conventional"><span>Conventional</span>'+more+'</div>':'')+
    '<details class="cell-info" '+($('panel').querySelector('.cell-info[open]')?'open':'')+'>'+
    '<summary><span>'+constraints.join(' · ')+'</span>'+icon('down')+'</summary>'+
    '<p>Hall '+g.hall+(g.setting?' · Setting '+esc(g.setting):'')+'</p></details>';
}
// Preview only derived slots. The user can still edit several parameters
// (including temporarily degenerate angles) before committing one undo step.
function preview_cell(values) {
  const params={...model.symmetry.params};
  for (const [key,x] of Object.entries(values)) params[key.split('.').at(-1)]=x;
  const vectors=S.geometry(model.cell.dimension,info(),params).vectors.flat();
  for (const el of $('panel').querySelectorAll('[data-primitive]'))
    el.value=fmt(vectors[el.dataset.primitive]);
}
function orbitIndices(i) {
  return model.sites.flatMap((site,j)=>site.orbit===i?[j]:[]);
}
function orbits() {
  const s=model.symmetry;
  const list=s.orbits.map((o,i)=>{
    const ids=orbitIndices(i),w=S.entry(info(),o.letter);
    return btn('site:'+ids[0],'<b>'+wyLabel(w)+'</b>'+
      '<span class="info">'+tex('('+w[2]+')')+'</span>'+plural(ids.length,'site')+arrow,
      'line-item','aria-pressed="'+(tab==='sites'&&ids.includes(site))+'"');
  }).join('');
  return block('Wyckoff positions',list||'<p class="hint">Add a position to generate its equivalent sites in the primitive cell.</p>',plus('addSite','Add site'));
}
function sites() {
  const g=info(),adding=!!draft;
  const i=model.sites[site]?.orbit;
  if (!adding && i==null) return orbits();
  const orbit=adding?draft:model.symmetry.orbits[i];
  const w=S.entry(g,orbit.letter);
  const prefix=adding?'draft':'symmetry.orbits.'+i;
  const fields=free(w).map(k=>field(tex('xyz'[k]),num(prefix+'.xyz.'+k,orbit.xyz[k],'Wyckoff '+'xyz'[k]))).join('');
  const selector=adding?field('Position',choose('draft.letter',g.sites.map(v=>[v[1],wyLabel(v)+'   ('+v[2]+')']),orbit.letter,'Wyckoff position')):'';
  let points,warning='';
  if (adding) {
    draft.preview=null;
    try {
      const trial=clone(model);
      trial.symmetry.orbits.push({letter:orbit.letter,xyz:orbit.xyz});
      S.rebuild(trial);
      points=trial.sites.slice(model.sites.length);
      draft.preview=trial;
    } catch (e) {warning=e.message;}
  } else points=orbitIndices(i).map(k=>model.sites[k]);
  const detail=block(adding?'New Wyckoff position':wyLabel(w)+' '+tex('('+w[2]+')'),
    selector+'<p class="hint">'+label(g)+' · Site symmetry '+w[3]+' · '+w[0]+' per conventional cell</p>'+
    (fields?'<div class="parameters">'+fields+'</div>':'')+
    (warning?'<p class="error">'+esc(warning)+'</p>':''),
    adding?'':tool('deleteOrbit','trash','Remove Wyckoff position and its exchanges'));
  const list=points?block('Primitive cell','<div class="column-head"><span>Site</span>'+[...'abc'].map(x=>'<span>'+tex(x)+'</span>').join('')+'</div>'+
    points.map((s,j)=>{
      const row=labelOf(s)+s.position.map(x=>'<span>'+tex(quantity(fmt(x)))+'</span>').join('');
      return adding?'<div class="list">'+row+'</div>':btn('site:'+model.sites.indexOf(s),row,'list','aria-pressed="'+(model.sites[site]===s)+'"');
    }).join(''),'<span class="muted">'+plural(points.length,'site')+'</span>'):'';
  return (adding?'':orbits())+detail+list+(adding?'':orderSection()+site_response(i));
}

const parameter=name=>tex(component(name));
function site_response(i) {
  const selected=model.sites[site],orbit=model.symmetry.orbits[i];
  const ref=model.sites[orbitIndices(i)[0]],basis=S.moment_basis(model,i);
  const controls=basis.map(({label,initial},j)=>field(parameter(label),
    num('moment.'+j,orbit.g?.[j]??initial,label+' at '+ref.name))).join('');
  const entries=selected.frame.flat().map(x=>'<span title="'+x+'">'+tex(quantity(fmt(x)))+'</span>').join('');
  const uniform=model.sites.every(s=>norm(sub(s.field,selected.field))<1e-12);
  return block('Local field <small>(meV)</small>',axisLabels()+vector('sites.'+site+'.field',selected.field,'B'),
    '<div class="inline">'+(norm(selected.field)?btn('resetField','Zero','small'):'')+
    (uniform?'':btn('uniform_field','Apply to all sites','small'))+'</div>')+
    block('Site frame · '+tex('g')+' tensor',
      '<p class="hint">Independent components at '+esc(ref.name)+' in Cartesian axes</p>'+
      '<div class="parameters">'+controls+'</div><p class="hint">'+(model.spin_axes?'Spin to laboratory frame':'Tensor')+' at '+esc(selected.name)+'</p>'+
      '<div class="tensor-view" aria-label="Site g tensor">'+entries+'</div>',
      orbit.g?btn('identity_moment','Identity','small'):'');
}
const bond=l=>model.sites[l.a].name+' → '+model.sites[l.b].name+'  '+coord(l.shift);
function formulaEntry(basis,index) {
  let html='';
  for (const [name,value] of basis) {
    const x=value[index];
    if (Math.abs(x)<1e-10) continue;
    const sign=x<0?'-':html?'+':'';
    const abs=Math.abs(x);
    const factor=Math.abs(abs-1)<1e-10?'':Math.abs(abs-.5)<1e-10?'\\tfrac{1}{2}\\,':quantity(fmt(abs))+'\\,';
    html+=sign+factor+component(name);
  }
  return tex(html||'0');
}
function matrixPanel(analysis,values) {
  const links=S.evaluate(analysis,values).links;
  if (inspected>=links.length) inspected=0;
  const basis=symbolic?S.imageBasis(analysis,inspected):null;
  const entries=links[inspected].J.flat().map((x,i)=>
    '<span title="'+x+'">'+(basis?formulaEntry(basis,i):tex(quantity(fmt(x))))+'</span>').join('');
  const items=links.map((l,i)=>[i,(i+1)+' · '+bond(l)]);
  return block('Bond tensor',field('Inspect bond',choose('inspected',items,inspected,'Inspect bond'))+
    '<div class="tensor-view" aria-label="Exchange tensor">'+entries+'</div>'+
    '<p class="hint">'+(model.spin_axes?'Spin axes':'Cartesian')+' '+tex('x,y,z')+' in meV. Reversing the bond transposes the tensor.</p>',
    switches('tensorDisplay',[['numeric','Values'],['formula','Formula']],symbolic?'formula':'numeric'));
}
function exchanges() {
  const adding=!!draft;
  const term=adding?draft:model.symmetry.terms[group];
  let header;
  if (adding) {
    const opts=draft.options.map(({ref,shell,members},i)=>[i,'Shell '+shell+'  ·  '+bond(ref)+'  ·  '+plural(members.length,'bond')]);
    const option=draft.options[draft.index];
    header=block('New exchange','<div class="orbit-select">'+choose('draft.index',opts,draft.index,'Bond orbit')+'</div>'+
      '<div class="row"><span class="hint">Distance '+fmt(option.distance)+' · '+plural(option.members.length,'equivalent bond')+'</span>'+
        btn('more_shells','More shells','small')+'</div>');
  } else {
    if (!model.sites.length) return orbits();
    header=block('Exchange orbits',groupList(),plus('addGroup','Add exchange'));
    if (!term) return header;
  }
  const analysis=adding?draft.options[draft.index]:S.analyse(model.groups[group].links[0],S.context(model));
  const prefix=adding?'draft':'symmetry.terms.'+group;
  const fields=analysis.basis.map(({label},i)=>field(parameter(label),num(prefix+'.values.'+i,term.values[i],label+' (meV)'))).join('');
  const coefficients=block('Independent coefficients',
    field('Name',textBox(prefix+'.name',term.name,'Exchange name'))+
    '<p class="hint">Reference bond &nbsp; '+linkTitle(analysis.ref)+' &nbsp;·&nbsp; meV</p>'+
    '<div class="parameters">'+fields+'</div>',
    adding?'':tool('deleteGroup','trash','Remove exchange orbit'));
  return header+coefficients+matrixPanel(analysis,term.values);
}
function selection(select) {
  if (tab==='sites'&&!draft) select.orbit=model.sites[site]?.orbit;
  if (draft?.preview) select.orbit=model.symmetry.orbits.length;
  if (tab==='exchanges') {
    const link=draft?select.preview[inspected]:model.groups[group]?.links[inspected];
    if (link) select.inspected=Model.key(link);
  }
}
function chooseOrbit(i) {
  draft.index=i;
  draft.values=draft.options[i].basis.map((_,j)=>j===0?1:0);
  resetSelection();render();
}
function change(path,value) {
  if (path.startsWith('moment.')) {
    edit(m=>{
      const i=m.sites[site].orbit,orbit=m.symmetry.orbits[i];
      orbit.g??=S.moment_basis(m,i).map(b=>b.initial);
      orbit.g[+path.split('.')[1]]=value;
    });
  } else if (path==='groupNumber') {
    start(model.cell.dimension,+value);
  } else if (path.startsWith('draft.values.')) {
    const values=[...draft.values];
    values[+path.split('.').pop()]=value;
    S.evaluate(draft.options[draft.index],values);
    draft.values=values;render();
  } else if (path==='draft.letter') {
    draft.letter=value;render();view.fit();
  } else if (path==='draft.index') chooseOrbit(+value);
  else if (path==='inspected') inspect(+value);
  else return false;
  return true;
}
const actions=['dim','resetCell','addSite','commitOrbit','cancelOrbit','deleteOrbit','addGroup','commitGroup','deleteGroup','tensorDisplay','identity_moment','uniform_field'];
function action(act,k) {
  const d=model.cell.dimension;
  switch (act) {
    case 'identity_moment':return edit(m=>{delete m.symmetry.orbits[m.sites[site].orbit].g;});
    case 'uniform_field':return edit(m=>{for(const s of m.sites) s.field=[...m.sites[site].field];});
    case 'constraint': {
      if (k==='free') {
        if (model.symmetry) replace(S.detach(model));
        return;
      }
      if (model.symmetry) return;
      const id=starterId(),seed=seeds[id]?id:null;
      start(d,seeds[seed]?.[0] || (d===2?61:221),seed);
      return;
    }
    case 'dim': {
      if (+k===d) return;
      if (+k===1) return startModel('chain',model.spin);
      return start(+k,+k===2?61:221);
    }
    case 'resetCell':return edit(m=>{m.symmetry.params=S.defaults(d,info());m.units=1;},true);
    case 'addSite': {
      const w=info().sites.find(w=>free(w).length || !model.symmetry.orbits.some(o=>o.letter===w[1]));
      tab='sites';draft={mode:'wyckoff',...newOrbit(w[1])};
      if (info().number===1 && !model.sites.length) draft.xyz=[0,0,0];
      $('panel').scrollTop=0;render();view.fit();return;
    }
    case 'commitOrbit': {
      const next=clone(model);
      next.symmetry.orbits.push({letter:draft.letter,xyz:draft.xyz});
      S.rebuild(next);
      site=model.sites.length;draft=null;
      replace(next);view.fit();return;
    }
    case 'cancelOrbit':return goTab('sites');
    case 'deleteOrbit': {
      const i=model.sites[site].orbit;
      site=group=0;return edit(m=>S.removeOrbit(m,i),true);
    }
    case 'addGroup': {
      ensure(model.sites.length,'Add a Wyckoff position first.');
      const options=S.available(model,shells);
      ensure(options.length,shellError||'No unassigned bond orbit found.');
      draft={mode:'orbit',name:nextName(),options};
      tab='exchanges';$('panel').scrollTop=0;return chooseOrbit(0);
    }
    case 'commitGroup': {
      const next=clone(model);
      S.addExchange(next,draft.options[draft.index],draft.name,draft.values);
      S.rebuild(next);
      group=next.groups.length-1;draft=null;return replace(next);
    }
    case 'deleteGroup': {
      const prev=group;
      group=Math.max(0,group-1);resetSelection();return edit(m=>m.symmetry.terms.splice(prev,1));
    }
    case 'tensorDisplay':symbolic=k==='formula';return render();
  }
}
return {cell,preview_cell,orbits,sites,exchanges,selection,resetSelection,inspect,change,actions,action};
})();
