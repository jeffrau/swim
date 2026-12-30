"use strict";
const GroupPicker=(()=>{
  // Forget translations in the short Hermann–Mauguin symbol, then identify
  // different axis settings of the same point group. Keep the actual group
  // symbol (including the layer orientation) in the selection list.
  const classes={
    '112':'2','211':'2','11m':'m','m11':'m','112/m':'2/m','2/m11':'2/m','m2m':'mm2',
    '-4m2':'-42m','312':'32','321':'32','3m1':'3m','31m':'3m','-31m':'-3m','-3m1':'-3m','-62m':'-6m2'
  };
  function point_group(g) {
    const name=g.hm.slice(1).replace(/\s|_\d/g,'').replace(/[abcden]/g,'m');
    return classes[name]||name;
  }
  function normalize(s) {
    return s.normalize('NFKC').toLowerCase().replace(/[\s_#]/g,'').replace(/[−–]/g,'-')
      .replace(/(\d)[\u0305\u0304]/g,'-$1').replace(/\\bar\{(\d)\}/g,'-$1');
  }
  if (typeof module!=='undefined') return {point_group,normalize};
  const picker=$('group-picker'),list=$('group-list'),search=$('group-search');
  const system=$('group-system'),point=$('group-point'),reset=$('group-reset');
  let rows=[],dimension,current,choose,visible=[];
  function options(control,values,format=x=>x) {
    control.replaceChildren(new Option('All',''),...[...new Set(values)].map(v=>new Option(format(v),v)));
  }
  function point_options() {
    const old=point.value;
    options(point,rows.filter(r=>!system.value||r.g.system===system.value).map(r=>r.point),
      value=>value.replace(/-(\d)/g,'$1\u0305'));
    if ([...point.options].some(o=>o.value===old)) point.value=old;
  }
  function focus_row(el) {
    const previous=list.querySelector('[tabindex="0"]');
    if (previous) previous.tabIndex=-1;
    if (el) el.tabIndex=0;
  }
  function filter() {
    const q=normalize(search.value);
    visible=[];
    for (const {g,button,point:pg,symbol} of rows) {
      button.hidden=!!((system.value&&g.system!==system.value)||(point.value&&pg!==point.value)||
        (q&&!(/^\d+$/.test(q)?String(g.number).startsWith(q):symbol.includes(q))));
      if (!button.hidden) visible.push(button);
    }
    const selected=visible.find(b=>+b.dataset.number===current);
    focus_row((!q&&selected)||visible[0]);
    list.scrollTop=0;
    $('group-count').textContent=visible.length?plural(visible.length,'group'):'No matching groups';
    reset.disabled=!(search.value||system.value||point.value);
  }
  function clear() {
    search.value=system.value=point.value='';
    point_options();filter();
  }
  // A native popover handles light dismissal, Escape and the trigger's expanded
  // state. Keep the wider filter grid attached to the field in the scroll pane.
  function place() {
    const trigger=$('group-trigger');
    const rect=trigger?.getBoundingClientRect(),panel=$('panel').getBoundingClientRect();
    const view=window.visualViewport,top=view?.offsetTop||0,left=view?.offsetLeft||0;
    const right=left+(view?.width||innerWidth),bottom=top+(view?.height||innerHeight);
    if (!rect?.height||rect.bottom<=panel.top||rect.top>=panel.bottom) {
      if (picker.matches(':popover-open')) picker.hidePopover();
      return;
    }
    const width=Math.min(452,panel.width,right-left-16);
    // A phone's keyboard can cover the trigger while the search field has focus.
    const y1=Math.min(bottom-4,rect.top),y2=Math.max(top+4,rect.bottom);
    const below=bottom-y2-12,above=y1-top-12;
    const up=below<320&&above>below;
    Object.assign(picker.style,{
      width:width+'px',left:Math.max(left+8,Math.min(rect.left,panel.right-width,right-width-8))+'px',
      top:up?'auto':y2+4+'px',bottom:up?innerHeight-y1+4+'px':'auto',
      maxHeight:Math.max(0,up?above:below)+'px'
    });
  }
  const size=new ResizeObserver(place);
  picker.addEventListener('beforetoggle',e=>{
    const opening=e.newState==='open';
    if (opening) {
      place();
      size.observe($('panel'));
    } else size.disconnect();
    const listen=opening?'addEventListener':'removeEventListener';
    $('panel')[listen]('scroll',place);
    window[listen]('resize',place);
    window.visualViewport?.[listen]('resize',place);
    window.visualViewport?.[listen]('scroll',place);
  });
  picker.addEventListener('toggle',e=>{
    if (e.newState!=='open') return;
    // Start on a full row even when an even number of rows fits.
    const selected=visible.findIndex(b=>+b.dataset.number===current);
    if (selected<0) return;
    const before=Math.max(0,Math.floor((list.clientHeight/visible[selected].offsetHeight-1)/2));
    list.scrollTop=visible[Math.max(0,selected-before)].offsetTop-list.offsetTop-list.clientTop;
  });
  function prepare(d,number,select) {
    if (picker.matches(':popover-open')) return;
    current=number;choose=select;
    search.autofocus=!matchMedia('(pointer:coarse)').matches||$('group-trigger').matches(':focus-visible');
    $('group-system-label').textContent=d===3?'Crystal system':'Lattice system';
    if (dimension!==d) {
      dimension=d;
      rows=Symmetry.tables[d].slice(1).map(g=>{
        const pg=point_group(g),button=document.createElement('button');
        button.className='group-columns';button.dataset.number=g.number;button.tabIndex=-1;
        button.innerHTML='<span>'+g.number+'</span><span>'+crystal_label(g.hm)+'</span>'+
          '<span>'+esc(g.system)+'</span><span>'+crystal_label(pg)+'</span>';
        return {g,point:pg,button,symbol:normalize(g.hm)};
      });
      list.replaceChildren(...rows.map(r=>r.button));
      options(system,rows.map(r=>r.g.system));
    }
    for (const {g,button} of rows) button.setAttribute('aria-current',String(g.number===current));
    clear();
  }
  $('panel').addEventListener('keydown',e=>{
    if (e.key!=='ArrowDown'||e.target.id!=='group-trigger') return;
    e.preventDefault();
    if (!picker.matches(':popover-open')) e.target.click();
    search.focus();
  });
  reset.onclick=()=>{clear();search.focus();};
  system.onchange=()=>{point_options();filter();};
  point.onchange=search.oninput=filter;
  list.onclick=e=>{
    const option=e.target.closest('button');
    if (!option) return;
    const number=+option.dataset.number;
    picker.hidePopover();
    if (number!==current) choose(number);
  };
  list.onfocusin=e=>focus_row(e.target.closest('button'));
  picker.onkeydown=e=>{
    if (e.target===search&&e.key==='Enter'&&!e.isComposing) {
      e.preventDefault();list.querySelector('[tabindex="0"]')?.click();return;
    }
    if (!visible.length||e.target!==search&&!list.contains(e.target)) return;
    const i=visible.indexOf(e.target);
    if (e.key==='ArrowDown'||e.key==='ArrowUp') {
      e.preventDefault();
      if (e.key==='ArrowUp') {
        if (i===0) search.focus();
        else visible[i<0?visible.length-1:i-1].focus();
      } else visible[Math.min(visible.length-1,i+1)].focus();
    }
  };
  return {prepare};
})();
if (typeof module!=='undefined') module.exports=GroupPicker;
