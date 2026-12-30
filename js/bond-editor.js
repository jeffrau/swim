"use strict";
// Keep all nine entries outside the live model until a single Apply.
const BondEditor=(()=>{
  const modal=$('bond-editor'),form=$('bond-form'),grid=$('bond-matrix'),status=$('bond-status');
  function open(analysis,index,local,initial,commit) {
    const source=model,link=analysis.members[index].link;
    const display=Coordinates.exchange(source,analysis,initial,local,'cartesian',index);
    $('bond-caption').innerHTML=linkTitle(link)+' · '+(local?'Local':'Global')+' Cartesian · '+esc(Units.energy);
    const axes=[...'xyz'];
    const label=(site,i,c)=>tex((source.symmetry.orbits[source.sites[site].orbit].doublet?'\\tau':'S')+'_'+i+'^{'+c+'}');
    grid.innerHTML='<span></span>'+axes.map(c=>label(link.b,'j',c)).join('')+axes.map(r=>
      label(link.a,'i',r)+axes.map(c=>'<input aria-label="J '+r+c+' ('+esc(Units.energy)+')" autocomplete="off" spellcheck="false">').join('')).join('');
    const inputs=[...grid.querySelectorAll('input')];
    let stored,projectedValues;
    const edited=new Set();
    function clear() {
      status.replaceChildren();
      status.className='';
      for (const input of inputs) input.removeAttribute('aria-invalid');
    }
    // Never read rounded labels back into unedited components.
    function format_entries() {
      inputs.forEach((input,i)=>{
        if (edited.has(input)) return;
        const exact=stored[i]*Units.e;
        input.title=String(exact);
        for (let digits=9;digits>0;--digits) {
          input.value=String(Number(exact.toPrecision(digits)));
          if (input.scrollWidth<=input.clientWidth) break;
        }
      });
    }
    function fill(data,values) {
      stored=data;projectedValues=values;
      edited.clear();
      format_entries();
    }
    function submit(project) {
      clear();
      try {
        ensure(model===source,'The model changed. Reopen the tensor.');
        const entries=inputs.map((el,i)=>{
          if (!edited.has(el)) return stored[i];
          const value=readNumber(el.value)/Units.e;
          if (!Number.isFinite(value)) el.setAttribute('aria-invalid','true');
          return value;
        });
        const unchanged=entries.every((v,i)=>v===stored[i]);
        if (!project&&unchanged) {
          if (projectedValues!==initial) commit(projectedValues);
          modal.close();return;
        }
        const {values,deviations,projected,tolerance}=Coordinates.fit_exchange(source,analysis,index,local,entries);
        const maximum=Math.max(...deviations);
        if (project) {
          fill(projected,values);
          status.textContent='Projected onto symmetry. Apply to update the exchange orbit.';
          return;
        }
        if (maximum>tolerance) {
          deviations.forEach((v,i)=>{if (v>tolerance) inputs[i].setAttribute('aria-invalid','true');});
          status.className='error';
          status.innerHTML='Incompatible with bond symmetry. Maximum deviation '+
            with_unit(quantity(Number(energy_value(maximum).toPrecision(5))),Units.energy)+'.';
          return;
        }
        commit(values);
        modal.close();
      } catch (error) {
        status.className='error';status.textContent=error.message;
      }
    }
    function changed(el) {
      edited.add(el);el.removeAttribute('title');
    }
    grid.oninput=e=>{changed(e.target);clear();};
    grid.onpaste=e=>{
      const rows=e.clipboardData.getData('text/plain').trim().split(/\r?\n/).map(line=>
        line.trim().split(/[,\t]/.test(line)?/[,\t]/:/\s+/));
      if (rows.length!==3||rows.some(row=>row.length!==3)) return;
      e.preventDefault();clear();
      rows.flat().forEach((text,i)=>{inputs[i].value=text.trim();changed(inputs[i]);});
    };
    form.onsubmit=e=>{e.preventDefault();submit(false);};
    $('bond-project').onclick=()=>submit(true);
    const observer=new ResizeObserver(format_entries);
    modal.onclose=()=>{
      observer.disconnect();
      grid.oninput=grid.onpaste=form.onsubmit=$('bond-project').onclick=null;
      grid.replaceChildren();
    };
    clear();modal.showModal();
    fill(display.entries.map(([v])=>v),initial);observer.observe(grid);
    inputs[0].focus();inputs[0].select();
  }
  return {open};
})();
