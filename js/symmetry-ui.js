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
let inspected=0,symbolic=false,paper_view=null;
function reset_parameters() {paper_view=null;}
function spin_field(i) {
  if (!Pyrochlore.eligible(model,i)) return '';
  const mode=Pyrochlore.spin_basis(model,i);
  const options=[['global','Global'],['dual','Dual'],['yb','Dual + Yb³⁺ g tensor']];
  const note=mode==='global'?'For dual couplings, select Dual to see global spins.':
    'Site frames rotate spins by π about local ⟨111⟩ for fields and scattering.'+
    (mode==='yb'?' g⊥ = 4.17, g∥ = 2.14.':'');
  return field('Spin basis',choose('spin_basis.'+i,options,mode,'Spin basis'))+'<p class="hint">'+note+'</p>';
}
const resetSelection=()=>{inspected=0;};
function inspect(i) {
  inspected=Math.max(0,i);
  render();
}
function start(d,n,seed) {
  const next=S.create(d,n),data=S.byModel(next);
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
  const fields=S.fields(d,g).map(k=>field('<i>'+k+'</i>'+('abc'.includes(k)?'':' (°)'),num('symmetry.params.'+k,s.params[k],'Cell '+k))).join('');
  return field(title,choose('groupNumber',groups,g.number,title))+
    '<div class="row"><span class="muted">'+g.system+' · Hall '+g.hall+(g.setting?' · Setting '+esc(g.setting):'')+'</span>'+reset+'</div>'+
    '<div class="parameters">'+fields+'</div>'+
    '<div class="primitive">'+model.cell.vectors.slice(0,d).map((v,i)=>'<span><b><i>'+'abc'[i]+'</i></b> = '+coord(v)+'</span>').join('')+'</div>';
}
function orbitIndices(i) {
  return model.sites.flatMap((site,j)=>site.orbit===i?[j]:[]);
}
function orbits() {
  const s=model.symmetry;
  const list=s.orbits.map((o,i)=>{
    const ids=orbitIndices(i),w=S.entry(info(),o.letter);
    return btn('site:'+ids[0],'<b>'+wyLabel(w)+'</b>'+
      '<span class="info">('+w[2]+')</span>'+plural(ids.length,'site')+arrow,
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
  const fields=free(w).map(k=>field('<i>'+'xyz'[k]+'</i>',num(prefix+'.xyz.'+k,orbit.xyz[k],'Wyckoff '+'xyz'[k]))).join('');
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
  const detail=block(adding?'New Wyckoff position':wyLabel(w)+'   ('+w[2]+')',
    selector+'<p class="hint">'+label(g)+' · Site symmetry '+w[3]+' · '+w[0]+' per conventional cell</p>'+
    (fields?'<div class="parameters">'+fields+'</div>':'')+
    (adding?'':spin_field(i))+
    (warning?'<p class="error">'+esc(warning)+'</p>':'')+
    (adding?'<div class="row">'+btn('commitOrbit','Add position','primary',warning?'disabled':'')+'</div>':''),
    adding?btn('cancelOrbit','Cancel','small'):tool('deleteOrbit','trash','Remove Wyckoff position and its exchanges'));
  const list=points?block('Primitive cell','<div class="column-head"><span>Site</span><i>a</i><i>b</i><i>c</i></div>'+
    points.map((s,j)=>{
      const row=labelOf(s)+s.position.map(x=>'<span>'+fmt(x)+'</span>').join('');
      return adding?'<div class="list">'+row+'</div>':btn('site:'+model.sites.indexOf(s),row,'list','aria-pressed="'+(model.sites[site]===s)+'"');
    }).join(''),'<span class="muted">'+plural(points.length,'site')+'</span>'):'';
  return (adding?'':orbits())+detail+list+(adding?'':orderSection());
}

const parameter=name=>'<i>'+name[0]+(name.length>1?'<sub>'+name.slice(1)+'</sub>':'')+'</i>';
const bond=l=>model.sites[l.a].name+' → '+model.sites[l.b].name+'  '+coord(l.shift);
function formulaEntry(basis,index) {
  let html='';
  for (const [name,value] of basis) {
    const x=value[index];
    if (Math.abs(x)<1e-10) continue;
    const sign=x<0?'−':html?'+':'';
    const abs=Math.abs(x);
    const factor=Math.abs(abs-1)<1e-10?'':Math.abs(abs-.5)<1e-10?'½':fmt(abs)+' ';
    html+=sign+(Math.abs(abs-Math.SQRT1_2)<1e-10?parameter(name)+'/√2':factor+parameter(name));
  }
  return html||'0';
}
function matrixPanel(analysis,values) {
  const links=S.evaluate(analysis,values).links;
  if (inspected>=links.length) inspected=0;
  const basis=symbolic?S.imageBasis(analysis,inspected):null;
  const entries=links[inspected].J.flat().map((x,i)=>
    '<span title="'+x+'">'+(basis?formulaEntry(basis,i):fmt(x))+'</span>').join('');
  const items=links.map((l,i)=>[i,(i+1)+' · '+bond(l)]);
  return block('Bond tensor',field('Inspect bond',choose('inspected',items,inspected,'Inspect bond'))+
    '<div class="tensor-view" aria-label="Exchange tensor">'+entries+'</div>'+
    '<p class="hint">Cartesian <i>x</i>, <i>y</i>, <i>z</i> in meV. Reversing the bond transposes the tensor.</p>',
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
      '<p class="hint">Distance '+fmt(option.distance)+' · '+plural(option.members.length,'equivalent bond')+' per primitive cell</p>',
      btn('cancelGroup','Cancel','small'));
  } else {
    if (!model.sites.length) return orbits();
    header=block('Exchange orbits',groupList(),plus('addGroup','Add exchange'));
    if (!term) return header;
  }
  const original=adding?draft.options[draft.index]:S.analyse_model(model,model.groups[group].links[0]);
  const prefix=adding?'draft':'symmetry.terms.'+group;
  let analysis=original,values=term.values,input=prefix+'.values.',controls='',note='',spin='';
  const pyro=original.pyrochlore;
  if (pyro) {
    const paper=paper_view??pyro.paper;
    controls='<div class="exchange-kind">'+switches('coefficients',[['cartesian','Cartesian'],['paper','J, K, Γ, D']],paper?'paper':'cartesian')+'</div>';
    if (paper!==pyro.paper) {
      values=(paper?Pyrochlore.to_paper:Pyrochlore.to_cartesian)(term.values);
      analysis={...original,basis:paper?Pyrochlore.basis():pyro.cartesian};
      input='converted.';
    }
    const dy=paper?-values[3]/Math.SQRT2:values[1];
    const d=paper?values[3]:-Math.SQRT2*dy;
    note='<p class="hint">'+(paper?'Dᵧ = −D/√2 = '+decimal(dy):'D = −√2 Dᵧ = '+decimal(d))+' meV on this bond.</p>';
    if (!adding) spin=spin_field(pyro.index);
  }
  const fields=analysis.basis.map(({label},i)=>field(parameter(label),num(input+i,values[i],label+' (meV)'))).join('');
  const coefficients=block('Independent coefficients',
    field('Name',textBox(prefix+'.name',term.name,'Exchange name',20))+
    '<p class="hint">Reference bond &nbsp; '+esc(bond(analysis.ref))+' &nbsp;·&nbsp; meV</p>'+
    controls+'<div class="parameters'+(pyro?' pyro-parameters':'')+'">'+fields+'</div>'+note+spin+
    (adding?'<div class="row">'+btn('commitGroup','Add exchange','primary')+'</div>':''),
    adding?'':tool('deleteGroup','trash','Remove exchange orbit'));
  return header+coefficients+matrixPanel(analysis,values);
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
  if (path==='groupNumber') {
    start(model.cell.dimension,+value);
  } else if (path.startsWith('spin_basis.')) {
    const i=Number(path.split('.')[1]);
    $('spin-view').value='global';
    edit(m=>m.symmetry.orbits[i].spin_basis=value);
  } else if (path.startsWith('converted.')) {
    const analysis=draft?draft.options[draft.index]:S.analyse_model(model,model.groups[group].links[0]);
    const term=draft||model.symmetry.terms[group];
    const {to_cartesian,to_paper}=Pyrochlore;
    const shown=(analysis.pyrochlore.paper?to_cartesian:to_paper)(term.values);
    shown[Number(path.split('.')[1])]=value;
    const values=(analysis.pyrochlore.paper?to_paper:to_cartesian)(shown);
    S.evaluate(analysis,values);
    if (draft) {draft.values=values;render();}
    else edit(m=>m.symmetry.terms[group].values=values);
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
const actions=['coefficients','dim','resetCell','addSite','commitOrbit','cancelOrbit','deleteOrbit','addGroup','commitGroup','deleteGroup','tensorDisplay'];
function action(act,k) {
  const d=model.cell.dimension;
  switch (act) {
    case 'coefficients':paper_view=k==='paper';return render();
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
      if (+k===1) return startModel('chain');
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
      ensure(options.length,shellError||'Every bond orbit in the first five shells is assigned.');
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
return {reset_parameters,cell,orbits,sites,exchanges,selection,resetSelection,inspect,change,actions,action};
})();
