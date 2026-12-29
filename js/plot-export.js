"use strict";
const PlotExport=(()=>{
  const dialog=$('plot-export'),field=name=>$('figure-'+name);
  const paper=field('paper'),plot=field('plot'),size=field('size');
  const width=field('width'),height=field('height'),dpi=field('dpi');
  const key=storage+'.figure',widths={one:3.375,two:7};
  const overlays=['overlay','linear','continuum','onsets'];
  let views,settings,frame,job,saving=false;
  const selected=()=>views.length===1||settings.run==='both'?views:views.filter(v=>v.letter===settings.run);
  const height_key=()=>[views[0].kind,selected().length,plot.value,size.value].join('-');

  function remember() {
    try {localStorage.setItem(key,JSON.stringify(settings));} catch {}
  }
  function init(reset=false) {
    let saved;
    if (!reset) try {saved=JSON.parse(localStorage.getItem(key));} catch {}
    settings={
      format:saved?.format==='png'?'png':'pdf',dpi:saved?.dpi===300?300:600,
      run:['A','B'].includes(saved?.run)?saved.run:'both',
      part:['cut','both'].includes(saved?.part)?saved.part:'plot',
      size:['custom','two'].includes(saved?.size)?saved.size:'one',
      width:saved?.width>0?saved.width:3.375,heights:{...saved?.heights},
      bar:saved?.bar!==false,smooth:saved?.smooth!==false,layers:{...saved?.layers}
    };
    size.value=settings.size;width.value=widths[size.value]??settings.width;
    dpi.value=settings.dpi;field('bar').checked=settings.bar;field('smooth').checked=settings.smooth;
    for (const name of overlays) field(name).checked=settings.layers[name]??Cut[name];
    field('runs').hidden=views.length===1;
    plot.parentElement.hidden=!views[0].cut;
    plot.value=views[0].cut?settings.part:'plot';
    if (reset) remember();
    update();
  }
  function warning(text='') {
    field('warning').textContent=text;
    field('warning').hidden=!text;
  }
  function update() {
    const sel=selected(),png=settings.format==='png';
    for (const b of dialog.querySelectorAll('[data-format]'))
      b.setAttribute('aria-pressed',b.dataset.format===settings.format);
    for (const b of dialog.querySelectorAll('[data-run]'))
      b.setAttribute('aria-pressed',b.dataset.run===settings.run);
    field('action').textContent=png?'Save PNG':'Save PDF';
    dpi.parentElement.hidden=!png;
    if (sel[0].cut) {
      const radial=sel.every(v=>v.cut.radial),mixed=!radial&&sel.some(v=>v.cut.radial);
      plot.options[1].textContent=mixed?'Current cuts':radial?'Window integral':'Energy cut';
      plot.options[2].textContent=mixed?'Spectrum + current cut':radial?'Spectrum + integral':'Spectrum + energy cut';
    }
    field('bar').parentElement.hidden=plot.value==='cut'||sel[0].kind==='curve';
    field('smooth').parentElement.hidden=plot.value==='cut'||!sel[0].cut;
    field('bands').textContent=sel.every(v=>v.data.plan.self_consistent)?'Dressed bands':
      sel.some(v=>v.data.plan.linear||v.data.plan.self_consistent)?'Bands':'LSWT';
    const names={overlay:'modes',linear:'linear_modes',continuum:'edges',onsets:'onsets'};
    for (const name of overlays) field(name).parentElement.hidden=
      !sel.some(v=>v.kind==='path'&&v.data[names[name]]?.length)||
      (name==='onsets'&&!field('continuum').checked);
    job=null;field('save').disabled=true;warning();
    cancelAnimationFrame(frame);frame=requestAnimationFrame(preview);
  }
  function preview() {
    if (!dialog.open||!views) return;
    try {
      const sel=selected();
      const opts={part:plot.value,width:+width.value,size:size.value,bar:field('bar').checked,smooth:field('smooth').checked};
      for (const name of overlays) opts[name]=field(name).checked;
      if (!(opts.width>0)) throw Error('Enter a positive width in inches.');
      if (document.activeElement!==height)
        height.value=settings.heights[height_key()]??PlotFigure.layout(sel,opts).height;
      opts.height=+height.value;
      if (!(opts.height>0)) throw Error('Enter a positive height in inches.');
      const {side,w,h}=PlotFigure.layout(sel,opts);
      const png=settings.format==='png',density=png?+dpi.value:600;
      const nx=Math.round(w*density/72),ny=Math.round(h*density/72);
      // Allow for both the canvas and the encoder or map buffer during save.
      const memory=(navigator.deviceMemory||2)*1024**3;
      if (nx*ny*8>memory/2) throw Error('This figure needs too much memory. Reduce the size or resolution.');
      const page=PlotFigure.build(sel,opts);
      const {clientWidth,clientHeight}=field('view');
      const s=Math.min(clientWidth/w,clientHeight/h);
      const px=Math.max(1,Math.floor(s*w)),py=Math.max(1,Math.floor(s*h));
      paper.style.width=px+'px';paper.style.height=py+'px';
      FigureFile.paint(page,paper,2*px,2*py);
      paper.hidden=false;
      field('caption').textContent=sel.length===2?(side?'A beside B':'A above B'):
        (views.length===2?sel[0].letter+' · ':'')+sel[0].data.model.name+
        (sel[0].cut?' · '+plot.selectedOptions[0].textContent:'');
      field('info').textContent=png?nx+' × '+ny+' px':opts.width+' × '+opts.height+' in';
      warning(page.crowded?'Some waypoint labels overlap and were omitted. Try a wider figure.':'');
      const {model,plan}=sel[0].data;
      const suffix=sel.length===2?'comparison':(plan.linear?'lswt-':'')+
        (is_static(plan)?plan.observable+'-':'')+(opts.part==='cut'?'cut':plan.kind);
      job={page,density,format:settings.format,name:slug(model.name)+'-'+suffix+'.'+settings.format};
      field('save').disabled=saving;
    } catch(e) {
      warning(e.message);paper.hidden=true;
      field('info').textContent='';field('caption').textContent='';
      job=null;field('save').disabled=true;
    }
  }
  function open() {
    views=[PlotFigure.snapshot(result,Cut,'A')];
    if (Comparison.active) views.push(PlotFigure.snapshot(Comparison.data,Comparison.other,'B'));
    dialog.showModal();dialog.scrollTop=0;init();
    document.fonts.ready.then(()=>{if (dialog.open) preview();});
  }
  dialog.onclose=()=>{views=job=null;paper.width=0;};
  dialog.onclick=e=>{
    const button=e.target.closest('button');
    if (!button) return;
    if (button.dataset.format) settings.format=button.dataset.format;
    else if (button.dataset.run) settings.run=button.dataset.run;
    else if (button===field('reset')) return init(true);
    else return;
    update();
  };
  dialog.oninput=({target:el})=>{
    if (el===size) {
      settings.size=size.value;
      width.value=widths[size.value]??settings.width;
    } else if (el===width) {
      settings.size=size.value='custom';settings.width=+width.value;
    } else if (el===height) {
      settings.heights[height_key()]=+height.value;
    } else if (el===dpi) settings.dpi=+dpi.value;
    else if (el===plot) settings.part=plot.value;
    else if (el===field('bar')) settings.bar=el.checked;
    else if (el===field('smooth')) settings.smooth=el.checked;
    else for(const name of overlays) if (el===field(name)) settings.layers[name]=el.checked;
    update();
  };
  new ResizeObserver(()=>{if(dialog.open) preview();}).observe(field('view'));
  field('save').onclick=async()=>{
    if (!job||saving) return;
    const {page,density,name,format}=job;
    saving=true;field('save').disabled=true;
    const original=views;
    try {
      const blob=await FigureFile[format](page,density);
      if (views!==original||!dialog.open) return;
      download(name,blob);remember();dialog.close();
    } catch(e) {warning(e.message);}
    finally {saving=false;field('save').disabled=!job;}
  };
  return {open};
})();
