"use strict";
// The compact catalogue and the full binary snapshots commit together.
// IndexedDB's structured clone preserves typed arrays, including non-finite
// samples. Keep sizes in the catalogue so listing runs stays inexpensive.
const RunHistory=(()=>{
  const last_key=storage+'.last_run',modal=$('runs'),list=$('runs-list'),filter=$('runs-filter');
  const status=$('runs-status'),undo=$('undo-remove');
  const clear=$('clear-runs');
  let current=null,started=false,loading=false,issue='',writing=null,removed=null,entries=[];
  let generation=0;

  function transaction(mode,action) {
    return new Promise((resolve,reject)=>{
      // Keep the original database name so existing runs stay available.
      const request=indexedDB.open('vertex.studio.results',1);
      request.onupgradeneeded=()=>{
        request.result.createObjectStore('catalogue',{keyPath:'id',autoIncrement:true});
        request.result.createObjectStore('spectra');
      };
      request.onerror=()=>reject(request.error);
      request.onsuccess=()=>{
        const db=request.result;
        try {
          const tx=db.transaction(['catalogue','spectra'],mode);
          let value;
          tx.oncomplete=()=>resolve(value);
          tx.onabort=()=>reject(tx.error||Error('Storage transaction failed.'));
          try {
            action(tx.objectStore('catalogue'),tx.objectStore('spectra'),v=>{value=v;});
          } catch (error) {tx.abort();reject(error);}
        } finally {db.close();}
      };
    });
  }
  // Estimate saved payload, excluding browser-specific indexing, compression
  // and object headers. Structured clone keeps a shared buffer only once.
  function saved_bytes(data) {
    const seen=new Set();
    function size(value) {
      if (value==null) return 0;
      if (typeof value==='string') return value.length*2;
      if (typeof value==='number') return 8;
      if (typeof value==='boolean') return 1;
      if (ArrayBuffer.isView(value)) return size(value.buffer);
      if (seen.has(value)) return 0;
      seen.add(value);
      if (value instanceof ArrayBuffer) return value.byteLength;
      if (Array.isArray(value)) return value.reduce((total,v)=>total+size(v),0);
      let bytes=0;
      for (const key of Object.keys(value)) bytes+=size(key)+size(value[key]);
      return bytes;
    }
    return size(data);
  }
  function size_label(bytes) {
    if (bytes==null) return '…';
    const units=['B','KiB','MiB','GiB'];
    let i=0;
    while (bytes>=1024&&i<units.length-1) {bytes/=1024;i++;}
    return '≈ '+Number(bytes.toPrecision(3))+' '+units[i];
  }
  function summary({model:m,plan:p,x,y,residuals,build,quartic_reused,backend}) {
    const field=Model.local_fields(m)?null:m.sites[0].field;
    return {when:Date.now(),build,backend,name:m.name,kind:p.kind,channel:p.channel,linear:p.linear,field,
      observable:p.observable,ion:ion_key(m,p),form_factor:p.form_factor,powder_integrated:p.powder_integrated,component:p.component,moments:p.moments,include_bragg:p.include_bragg,
      symmetrized:p.symmetrized,
      corrections:p.corrections,tadpole:p.tadpole,vertex_product:p.vertex_product,resummation:p.resummation,
      domains:p.domains?.weights.filter(w=>w>0).length,iterations:residuals?.length,quartic_reused,quartic_solver:p.quartic_solver,mu:p.mu,mixing:p.mixing,
      grid:Model.grid_lengths(m,p).filter((_,i)=>!m.cell.open?.[i]),temperature:p.temperature,
      lo:p.lo,hi:p.hi,delta:p.delta,nw:p.nw,width:x.length,height:y?.length??1,
      route:p.kind==='path'?p.path.map((t,i)=>(!i?'':p.path_breaks?.includes(i)?' | ':' → ')+t[0]).join(''):''};
  }
  function store_run(data,record=summary(data)) {
    // Earlier tabs share this database. Keep them from exporting a spiral
    // as its parent or an interpolated run with the old basis phases.
    // The catalogue and Clear / Undo work with either snapshot shape.
    // Version 6 also prevents replay of corrected spectra as Gaussian-only.
    // Version 7 prevents older Studio tabs from replaying Mori as Standard.
    // Version 9 protects masked maps from older colour scales that expect finite data.
    // Version 8 stops older readers from presenting a Sunny loop as LSWT.
    const project=Model.project_version(data.model,data.plan);
    const version=data.breakdown?.length?9:data.backend==='sunny'&&!data.plan.linear?8:project===6?7:project===5?6:
      data.interpolation_phase==='node'?5:data.model.spiral?4:0;
    const snapshot=version?{version,plan:data.plan,run:data}:data;
    record.bytes??=saved_bytes(snapshot);
    return transaction('readwrite',(catalogue,spectra,done)=>{
      // A failed structured clone must also roll back the catalogue entry.
      const add=catalogue.add(record);
      add.onsuccess=()=>{
        try {spectra.add(snapshot,add.result);done(add.result);}
        catch {catalogue.transaction.abort();}
      };
    });
  }
  function read_run(id,latest=false) {
    return transaction('readonly',(catalogue,spectra,done)=>{
      function fetch(key) {
        const get=spectra.get(key);
        get.onsuccess=()=>{
          if (get.result) {
            const snapshot=get.result;
            done({id:key,data:[4,5,6,7,8,9].includes(snapshot.version)?snapshot.run:snapshot});
          }
          else if (latest&&key===id) newest();
        };
      }
      function newest() {
        const cursor=catalogue.openKeyCursor(null,'prev');
        cursor.onsuccess=()=>{
          if (cursor.result && cursor.result.key!==id) fetch(cursor.result.key);
        };
      }
      if (id) fetch(id);else newest();
    });
  }
  function remember(id) {
    current=id;
    try {
      if (id) localStorage.setItem(last_key,id);else localStorage.removeItem(last_key);
    } catch {} // The newest stored run still works without this preference.
  }
  function validate_record({data}) {
    const line=line_result(data?.plan);
    const count=data?.plan?.observable==='equal_time'&&data.plan.include_bragg?6:4;
    if (!data?.model||!data.plan||!data.x?.length||(!line&&!data.y?.length)||
        data.channels?.length!==count||!data.channels.every(c=>c.length===data.x.length*(line?1:data.y.length)))
      throw Error('Incomplete result.');
    // Before the selector was added, every saved quartic result used
    // linear mixing. Preserve the solver when reopening or exporting it.
    if (data.residuals&&data.plan.self_consistent==='quartic') data.plan.quartic_solver??='mixing';
  }
  function activate(record) {
    validate_record(record);
    const {data,id}=record;
    show_result(data);
    remember(id);issue='';
  }
  function refresh() {
    if (workspace==='results') render();
  }
  function clear_active() {
    // New clears the workspace only. A pending IndexedDB write still belongs
    // in History, but must not select its result over the fresh project.
    ++generation;started=true;loading=false;current=null;issue='';
    try {localStorage.setItem(last_key,'0');} catch {}
  }
  async function restore() {
    if (started) return;
    started=loading=true;
    const token=++generation;
    let id;
    try {
      const saved=localStorage.getItem(last_key);
      if (saved==='0') {loading=false;return;}
      id=Number(saved);
    } catch {}
    if (!Number.isSafeInteger(id)||id<=0) id=null;
    try {
      // A new project preview has no result yet. An unrelated saved run is
      // still available in History, but should not appear as this project's.
      if (!id && initial_project) return;
      const record=await read_run(id,!initial_project);
      if (token===generation&&record) activate(record);
    } catch {
      if (token===generation) issue='Could not open local results. Check browser storage access.';
    } finally {
      if (token===generation) {loading=false;refresh();}
    }
  }
  function save(data) {
    started=true;loading=false;issue='';remember(null);
    const token=++generation;
    writing=store_run(data).then(id=>{
      if (token===generation) remember(id);
    }).catch(error=>{
      if (token!==generation) return;
      issue=error.name==='QuotaExceededError'?
        'Browser storage is full. Remove an older run from History or export this result.':
        'This run is only in memory. Check browser storage access or export the result.';
      refresh();
    }).finally(()=>{if (token===generation) writing=null;});
    return writing;
  }
  function notice() {
    return issue?'<p class="error" role="status">'+esc(issue)+' '+
      (result?btn('save_run','Save result','small'):'')+'</p>':'';
  }
  let comparing=false;
  const button=()=>btn('run_history',icon('history')+'History','','aria-haspopup="dialog"')+
    (result?btn('compare','Compare','','aria-haspopup="dialog"'):'');
  const when=new Intl.DateTimeFormat(undefined,{dateStyle:'medium',timeStyle:'medium'});
  const short_when=new Intl.DateTimeFormat(undefined,{month:'short',day:'numeric',hour:'numeric',minute:'2-digit',second:'2-digit'});
  function draw_list() {
    const query=filter.value.trim().toLowerCase();
    let count=0;
    list.innerHTML=entries.map(row=>{
      const {id,name,kind,channel,linear,grid,width,height,nw,lo,hi,temperature,delta,route}=row;
      if (comparing&&(kind!==result.plan.kind||is_static(row)!==is_static(result.plan)||line_result(row)!==line_result(result.plan)||id===current)) return '';
      const date=when.format(row.when),method=row.backend?Backends.method(row.backend,row):QuarticUI.label(row);
      const count_label=kind==='plane'?width+' × '+height+' pixels':kind==='path'?plural(width,'point'):width.toLocaleString()+' radii';
      const temp=decimal(temperature/kb_mev_per_k);
      const field=row.field===null?'Local fields':row.field?.some(Boolean)?field_label(row.field):'';
      const mixture=row.domains?' · '+plural(row.domains,'domain'):'';
      const details=[name,row.build?.version,row.build?.revision,mixture,row.field&&Model.field_tesla(row.field).map(x=>decimal(x*Units.b)).join(' '),labels[kind],measurement_label(row,undefined,true),method,row.mu,row.mixing,route,date,grid.join('×'),Units.temp==='K'?temp+' K':energy_value(temperature)+' '+Units.energy,energy_value(delta)].join(' ');
      if (!details.toLowerCase().includes(query)) return '';
      count++;
      const uniform=grid.every(n=>n===grid[0]);
      const size=grid.length?tex('L = '+(uniform?grid[0]:grid.join('\\times '))):'Finite cluster';
      return '<div class="run-row"><button class="open-run" data-run="'+id+'" aria-current="'+(id===current)+'">'+
        '<span class="run-line"><strong>'+math_title(name)+'</strong></span>'+
        '<span class="run-when"><time>'+esc(short_when.format(row.when))+'</time>'+
          '<span class="run-size">'+size_label(row.bytes)+'</span>'+(id===current?'<b>Current</b>':'')+'</span>'+
        '<span>'+labels[kind]+' · '+method+' · '+measurement_label(row)+mixture+'</span>'+
        '<span class="run-route">'+(route?route.split(/( → | \| )/).map((v,i)=>i%2?v:math_name(v)).join('')+' · ':'')+count_label+'</span>'+
        (is_static(row)?'':'<span class="run-settings">'+energy_window(row)+' · '+nw+' energies</span>')+
        '<span class="run-settings">'+(is_static(row)?'':with_unit('\\delta = '+quantity(energy_value(delta)),Units.energy)+' · ')+
          thermal_label(temperature)+' · '+size+(field?' · '+field:'')+'</span>'+
        (row.iterations?'<span class="run-settings">'+quartic_methods[row.quartic_solver??'mixing']+' · '+(row.quartic_reused?'Reused solution':plural(row.iterations,'iteration'))+' · '+
          with_unit('\\mu = '+quantity(energy_value(row.mu)),Units.energy)+' · Mixing '+esc(row.mixing)+'</span>':'')+'</button>'+
        (comparing?'':'<button class="icon" data-remove-run="'+id+'" title="Remove from history" aria-label="Remove '+esc(name)+' from history, '+esc(date)+'">'+icon('trash')+'</button>')+
        '<details class="run-more"><summary aria-label="Run details for '+esc(name)+'">•••</summary>'+
        '<div><span>'+esc(date)+'</span>'+
        (row.build?'<span>Swim '+esc(row.build.version)+' · '+esc(row.build.revision||'')+'</span>':'')+
        '</div></details></div>';
    }).join('')||'<p class="muted">'+(entries.length?'No matching calculations.':'No saved calculations in this browser.')+'</p>';
    if (comparing&&!count&&!query) list.innerHTML='<p>Save another '+labels[result.plan.kind].toLowerCase()+
      ' calculation to compare it with this one.</p>';
    status.textContent=removed?(removed.all?'History cleared.':'Removed from history.'):plural(count,'calculation')+' in this browser';
    clear.hidden=comparing||!entries.length;
    clear.title='Remove all saved calculations, including those outside the search';
    undo.hidden=!removed;
  }
  async function perform(action) {
    list.inert=clear.disabled=undo.disabled=filter.disabled=true;
    try {await action();}
    catch {status.textContent='Could not access this calculation. Check browser storage and try again.';}
    finally {list.inert=clear.disabled=undo.disabled=filter.disabled=false;}
  }
  // Upgrade older runs one at a time, only while History is open. Recheck
  // both records in one transaction in case another tab removed the run.
  async function fill_sizes() {
    for (const row of entries) {
      if (!modal.open) return;
      if (row.bytes!=null||!entries.includes(row)) continue;
      row.bytes=await transaction('readwrite',(catalogue,spectra,done)=>{
        const get=catalogue.get(row.id);
        get.onsuccess=()=>{
          const record=get.result;
          if (!record||record.bytes!=null) return done(record?.bytes);
          const run=spectra.get(row.id);
          run.onsuccess=()=>{
            if (!run.result) return;
            record.bytes=saved_bytes(run.result);
            catalogue.put(record);done(record.bytes);
          };
        };
      });
      const label=list.querySelector('[data-run="'+row.id+'"] .run-size');
      if (label) label.textContent=size_label(row.bytes);
    }
  }
  async function show(compare=false) {
    comparing=compare;
    $('runs-title').textContent=compare?'Compare with another '+labels[result.plan.kind].toLowerCase():'Calculation history';
    removed=null;filter.value='';list.replaceChildren();clear.hidden=undo.hidden=true;
    status.textContent='Opening history…';modal.showModal();
    await perform(async()=>{
      await writing;
      entries=await transaction('readonly',(catalogue,_,done)=>{
        const rows=catalogue.getAll();
        rows.onsuccess=()=>done(rows.result.reverse());
      });
      draw_list();
      fill_sizes().catch(()=>{
        if (modal.open) status.textContent='Some saved sizes are unavailable.';
      });
    });
    list.scrollTop=0;
  }
  async function open(id) {
    const record=await read_run(id);
    if (!modal.open) return;
    if (!record) {status.textContent='This run is no longer stored.';return;}
    validate_record(record);
    if (comparing) Comparison.start(record);
    else {generation++;loading=false;activate(record);}
    modal.close();refresh();
    $('panel').scrollTop=0;window.scrollTo(0,0);
  }
  async function remove(id) {
    const row=entries.find(t=>t.id===id);
    const data=await transaction('readwrite',(catalogue,spectra,done)=>{
      const get=spectra.get(id);
      get.onsuccess=()=>done(get.result);
      catalogue.delete(id);spectra.delete(id);
    });
    entries=entries.filter(t=>t.id!==id);
    const active=current===id;
    if (active) {remember(null);issue='Removed from history. The displayed run is only in memory.';refresh();}
    removed=modal.open&&data?{runs:[{row,data}],active:active?id:null}:null;
    draw_list();
  }
  clear.onclick=()=>perform(async()=>{
    if (comparing||!entries.length) return;
    // Snapshot and clear both stores atomically. Leave a later run (including
    // one saved by a different tab) alone when undo restores these exact IDs.
    const runs=await transaction('readwrite',(catalogue,spectra,done)=>{
      const rows=catalogue.getAll();
      rows.onsuccess=()=>{
        const prior=rows.result.map(row=>{
          const record={row};
          const get=spectra.get(row.id);
          get.onsuccess=()=>{record.data=get.result;};
          return record;
        });
        catalogue.clear();spectra.clear();done(prior);
      };
    });
    const active=runs.some(r=>r.row.id===current)?current:null;
    if (active) {remember(null);issue='History cleared. The displayed run is only in memory.';refresh();}
    entries=[];filter.value='';
    removed=modal.open?{runs,active,all:true}:null;
    draw_list();
  });
  undo.onclick=()=>perform(async()=>{
    const {runs,active}=removed;
    await transaction('readwrite',(catalogue,spectra)=>{
      for (const {row,data} of runs) {
        catalogue.add(row);spectra.add(data,row.id);
      }
    });
    if (active&&!current) {remember(active);issue='';refresh();}
    for (const {row} of runs) entries.push(row);
    entries.sort((a,b)=>b.id-a.id);removed=null;draw_list();
  });
  list.onclick=e=>{
    const el=e.target.closest('button');
    if (el) perform(()=>el.dataset.run?open(+el.dataset.run):remove(+el.dataset.removeRun));
  };
  filter.oninput=draw_list;
  modal.onclose=()=>{removed=null;entries=[];list.replaceChildren();};
  return {button,notice,show,restore,save,activate,clear_active,get loading(){return loading;},
    async retry(){if (!writing) {await save(result);refresh();}}};
})();
