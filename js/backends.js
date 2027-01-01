"use strict";
// Both discoveries and the active backend are local to the current page.
const Backends=(()=>{
  const available=new Set(['swim']),count={sunny:0,pyspinw:0};
  const brand=document.querySelector('.brand'),letter=brand.querySelector('.spin-w');
  let selected='swim';
  function unlock(key) {
    if (available.has(key)) return;
    available.add(key);
    if (key==='sunny') brand.querySelector('img').src='sunrise.svg';
    if (key==='pyspinw') letter.classList.add('red');
  }
  brand.addEventListener('click',e=>{
    if (e.defaultPrevented||e.metaKey||e.ctrlKey||e.shiftKey||e.altKey||workspace!=='model') return;
    // A click on the w bubbles into the same link. Count it exactly once.
    const key=e.target.closest('.spin-w')?'pyspinw':'sunny';
    if (!available.has(key)&&++count[key]===5) unlock(key);
  });
  const flags=new URLSearchParams(location.search);
  for (const key of Object.keys(count)) if (flags.has(key)) unlock(key);
  const active=p=>selected==='sunny'||p.linear&&selected==='pyspinw';
  const label=k=>k==='pyspinw'?'pySpinW':k==='sunny'?'Sunny':'Swim';
  const method=(k,p)=>label(k)+(p.linear?' LSWT':' one-loop');
  const version=(k,p)=>k==='sunny'&&!p.linear?'corrections d3a779f':k==='pyspinw'?'1.1.0-beta.2 · adapted Rust core':'0.9.2';
  const pendingFiles=new Map();
  function load(file) {
    if (!pendingFiles.has(file)) pendingFiles.set(file,new Promise((done,fail)=>{
      const script=document.createElement('script');
      script.src=file+'?v='+(globalThis.swim_build?.optional?.[file]||'local').slice(0,16);
      script.onload=()=>done();
      script.onerror=()=>{
        pendingFiles.delete(file);script.remove();
        fail(Error('Could not load '+file+'. Check the Studio files and retry.'));
      };
      document.head.append(script);
    }));
    return pendingFiles.get(file);
  }
  function adapter(k) {
    if (k==='pyspinw') return typeof PySpinWModel!=='undefined'?PySpinWModel:null;
    if (k==='sunny') return typeof SunnyModel!=='undefined'?SunnyModel:null;
    return null;
  }
  // Swim's response choices stay in the draft for switching back. The
  // effective Sunny job, its history entry and Julia export use :one_loop.
  function effective_plan(p,key=selected) {
    if (key!=='sunny'||!p||p.linear) return p;
    const next={...p};
    for (const k of ['self_consistent','corrections','tadpole','vertex_product','resummation',
      'resume_quartic','resume_vertex_product','resume_resummation']) delete next[k];
    return next;
  }
  function issue(m,p,key=selected) {
    if (key==='swim') return '';
    if (!p.linear&&key!=='sunny') return 'Choose Linear for pySpinW.';
    const name=label(key);
    if (p.kind!=='path'||is_static(p)||p.mode!=='inelastic') return name+' supports inelastic momentum paths only.';
    if (m.spiral) return name+' cannot use rotating frames. Choose Swim or remove the spiral.';
    if (m.dipolar?.enabled) return name+' does not support long-range dipoles. Turn them off in Exchanges.';
    if (p.domains) return 'Choose Single domain for '+name+'.';
    if (p.temperature) return name+' requires zero temperature.';
    if (p.pinning&&key!=='sunny') return name+' requires zero order pinning and positive modes along the path.';
    p=effective_plan(p,key);
    if (!p.linear&&p.refine_green) return 'Sunny one-loop does not support Green function refinement.';
    if (p.self_consistent) return name+' requires linear spin waves without self-consistency.';
    if (!m.sites.length||m.sites.length>32) return name+' supports 1–32 sites per magnetic cell.';
    if (!Number.isSafeInteger(2*m.spin)||m.spin>10000) return name+' requires integer or half-integer spin up to 10,000.';
    const api=adapter(key);
    if (api) {
      try {api.pack(m);(api.checkOrder||api.checkSunnyOrder)(m);if(!p.linear)api.loopSettings(m,p);}
      catch(e) {return e.message;}
    }
    return '';
  }
  function control(m,p) {
    if (available.size===1||!p.linear&&!available.has('sunny')) return '';
    const reason=issue(m,p), options=[['swim','Swim']];
    if (available.has('sunny')) options.push(['sunny','<span aria-hidden="true" class="sun-glyph">☀︎</span> Sunny']);
    if (p.linear&&available.has('pyspinw')) options.push(['pyspinw','pySpinW']);
    return '<div class="field engines"><span>Backend</span>'+switches('backend',options,selected)+'</div>'+
      (selected==='sunny'&&!p.linear?'<div class="field"><span>Response</span><span>Sunny one-loop</span></div>':'')+
      (reason?'<p class="error" id="backend-error">'+esc(reason)+'</p>':'');
  }
  async function save(m,p) {
    if (!available.has('sunny')) return;
    try {
      const snapshot=Model.clone(m),settings=p&&Model.clone(effective_plan(p,'sunny'));
      await load('js/sunny-model.js');
      download(slug(snapshot.name)+'-sunny.jl',SunnyModel.source(snapshot,settings),'text/plain');
    } catch(e) {message(e);}
  }
  async function run(m,p,job,progress) {
    const key=job.backend||selected;
    if(!available.has(key)||key==='swim') throw Error("Choose an available backend.");
    job.worker_count=1;
    await load('js/'+key+'-model.js');
    p=effective_plan(p,key);
    const reason=issue(m,p,key);
    if (reason) throw Error(reason);
    if (!job.cancelled) await load(key+(p.linear?'':'-loop')+'-runtime.js');
    if (job.cancelled) throw Error('Calculation stopped.');
    return adapter(key).spectrum(m,p,job,progress);
  }
  function select(key) {
    if (!available.has(key)||running||!plan.linear&&key==='pyspinw') return;
    selected=key;
    render();
    if (key!=='swim') load('js/'+key+'-model.js').then(()=>{
      if (selected===key&&active(plan)&&workspace==='calculation'&&!running&&!pending.size) render();
    }).catch(message);
  }
  return {get unlocked(){return available.has('sunny');},get selected(){return selected;},
    active,control,run,save,issue,select,label,version,method,effective_plan,
    route(){if (workspace!=='model') count.sunny=count.pyspinw=0;},
    reset(){selected='swim';}};
})();
