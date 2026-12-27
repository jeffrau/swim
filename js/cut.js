"use strict";
// Linked cuts use the sampled columns, independent of colour clipping.
const Cut=(()=>{
  const map=$('chart'),cursor=$('map-cursor'),canvas=$('cut'),legend=$('cut-legend');
  const styles=[
    ['Total','#171717',[],2.4],['TT','#c32a2a',[6,3],1.8],
    ['LL','#4d4d4d',[],1.5],['TL','#ad3030',[2,3],1.6]
  ];
  let selected=0,visible=[],geometry=null,drag=null,read=null,overlay=false;
  const active=()=>workspace==='results' && result?.y;
  const format=v=>String(Number(v.toPrecision(4)));
  function reset(data) {
    selected=data.ticks?.length>2?data.x.indexOf(data.ticks[1][1]):Math.floor(data.x.length/2);
    visible=styles.map(()=>true);
    geometry=drag=read=null;
    $('cut-readout').hidden=true;
  }
  function setup() {
    geometry=null;cursor.hidden=true;
    map.tabIndex=active()?0:-1;
    if (!active()) return;
    const energy=!!result.channels;
    map.setAttribute('aria-label','Select a column for a '+(energy?'constant momentum':'vertical')+' cut. Use left and right arrows to step.');
    $('cut-title').textContent=energy?'Energy cut':'Vertical cut';
    canvas.setAttribute('aria-label',energy?'Intensity versus energy':'Intensity versus v');
    legend.hidden=!energy;
    if (energy) patch(legend,styles.map(([name,color,dash],i)=>
      '<button data-line="'+i+'" aria-pressed="'+visible[i]+'" title="Show or hide '+name+'">'+
      '<svg viewBox="0 0 20 6" width="20" height="6" aria-hidden="true"><path d="M0 3H20" stroke="'+color+
      '" stroke-width="2" stroke-dasharray="'+(dash.join(' ')||'none')+'"/></svg>'+name+'</button>').join(''));
    update();
  }
  function set_geometry(box) {
    geometry=box;
    cursor.style.top=box.top+'px';cursor.style.height=box.height+'px';
    cursor.hidden=false;
    position();
  }
  function position() {
    if (geometry) cursor.style.left=geometry.X(result.x[selected])+'px';
  }
  function update() {
    const {x,plan:p,channels,modes,edges,ticks}=result;
    const name=ticks?.find(t=>t[1]===x[selected])?.[0];
    const q=channels?'Q = '+coord(mul(result.points[selected],1/p.L)):'u = '+format(x[selected]);
    $('cut-position').textContent=(name?name+' · ':'')+q;
    $('cut-position').title='Column '+(selected+1)+' of '+x.length;
    $('cut-prev').disabled=selected===0;$('cut-next').disabled=selected===x.length-1;
    if ($('mode-energies')) {
      $('mode-energies').textContent=modes.map(row=>format(row[selected])).join(' · ');
      $('pair-edges').textContent=edges.map(row=>format(row[selected])).join(' – ');
    }
    position();
    draw();
  }
  function select(i) {
    if (!active()) return;
    const next=Math.max(0,Math.min(result.x.length-1,i));
    if (next===selected) return;
    selected=next;
    $('cut-readout').hidden=true;
    update();
  }
  function pick(e) {
    const {left,width}=geometry,{x}=result;
    const f=(e.clientX-map.getBoundingClientRect().left-left)/width;
    select(nearest(x,x[0]+f*(x.at(-1)-x[0])));
  }
  map.addEventListener('pointerdown',e=>{
    if (!active()||!geometry||e.button!==0) return;
    const {left,top,width,height}=geometry;
    if (e.offsetX<left||e.offsetX>left+width||e.offsetY<top||e.offsetY>top+height) return;
    drag=e.pointerId;map.setPointerCapture(drag);pick(e);
  });
  map.addEventListener('pointermove',e=>{
    if(active()&&geometry&&drag===e.pointerId) pick(e);
  });
  map.addEventListener('lostpointercapture',()=>{drag=null;});
  map.addEventListener('keydown',e=>{
    if (!active() || !['ArrowLeft','ArrowRight'].includes(e.key)) return;
    e.preventDefault();select(selected+(e.key==='ArrowLeft'?-1:1));
  });
  $('cut-prev').onclick=()=>select(selected-1);
  $('cut-next').onclick=()=>select(selected+1);
  legend.onclick=e=>{
    const b=e.target.closest('[data-line]');
    if (!b) return;
    const i=+b.dataset.line;
    if (visible[i]&&visible.filter(Boolean).length===1) return;
    visible[i]=!visible[i];b.setAttribute('aria-pressed',String(visible[i]));draw();
  };
  // Dashed curves with a halo remain visible on both bright and dark maps.
  function draw_modes(ctx,X,Y,left,top,width,height) {
    if (!overlay) return;
    ctx.save();
    ctx.beginPath();ctx.rect(left,top,width,height);ctx.clip();
    ctx.lineJoin='round';ctx.setLineDash([5,4]);
    ctx.beginPath();
    for (const mode of result.modes) {
      ctx.moveTo(X(result.x[0]),Y(mode[0]));
      for(let i=1;i<mode.length;i++) ctx.lineTo(X(result.x[i]),Y(mode[i]));
    }
    ctx.lineWidth=3;ctx.strokeStyle='#ffffffcb';ctx.stroke();
    ctx.lineWidth=1.4;ctx.strokeStyle='#131313';ctx.stroke();
    ctx.restore();
  }
  function draw() {
    if (!active() || $('cut-panel').hidden) return;
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if (!w||!h) return;
    const ratio=window.devicePixelRatio||1;
    canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
    const ctx=canvas.getContext('2d');
    ctx.scale(ratio,ratio);ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h);
    const {x,y,channels,plan:p}=result;
    const [lo,hi]=channels?energy_limits:[y[0],y.at(-1)];
    const values=channels||[result.data];
    const first=channels?Math.max(0,Math.floor((lo-p.lo)*y.length/(p.hi-p.lo))):0;
    const end=channels?Math.min(y.length,1+Math.ceil((hi-p.lo)*y.length/(p.hi-p.lo))):y.length;
    const curves=values.map((a,i)=>({a,i})).filter(({i})=>!channels||visible[i]);
    const value=(a,k)=>a[k*x.length+selected];
    let min=0,max=0;
    for (const {a} of curves) for (let k=first;k<end;k++) {
      const v=value(a,k);min=Math.min(min,v);max=Math.max(max,v);
    }
    const range=max-min||1;
    if (min<0) min-=range*.06;
    max+=range*.06;
    const left=w<480?54:78,right=w-22,top=8,bottom=h-43;
    if (right<=left||bottom<=top) return;
    const X=v=>left+(v-lo)*(right-left)/(hi-lo);
    const Y=v=>bottom-(v-min)*(bottom-top)/(max-min);
    ctx.textBaseline='middle';ctx.font='13px STIX, serif';
    function grid(x0,y0,x1,y1,stroke) {
      ctx.beginPath();ctx.moveTo(x0,y0);ctx.lineTo(x1,y1);ctx.strokeStyle=stroke;ctx.stroke();
    }
    ctx.fillStyle='#383838';ctx.textAlign='right';
    for (const v of axis_ticks(min,max,Math.max(2,Math.floor((bottom-top)/24)))) {
      grid(left,Y(v),right,Y(v),v===0?'#aaa':'#e6e6e6');
      ctx.fillText(format(v),left-7,Y(v),left-22);
    }
    ctx.textAlign='center';
    for (const v of axis_ticks(lo,hi,Math.min(12,Math.max(3,Math.floor((right-left)/64))))) {
      grid(X(v),top,X(v),bottom,'#ebebeb');ctx.fillText(format(v),X(v),bottom+13,42);
    }
    ctx.font='15px STIX, serif';
    ctx.fillText(channels?'Energy (meV)':'v (r.l.u.)',(left+right)/2,h-10);
    ctx.save();ctx.translate(11,(top+bottom)/2);ctx.rotate(-Math.PI/2);
    ctx.fillText('Intensity',0,0);ctx.restore();
    ctx.save();ctx.beginPath();ctx.rect(left,top,right-left,bottom-top);ctx.clip();
    if (channels&&overlay) {
      ctx.setLineDash([3,4]);
      for(const mode of result.modes) grid(X(mode[selected]),top,X(mode[selected]),bottom,'#2229');
    }
    ctx.lineJoin='round';
    for (const {i,a} of curves) {
      const [,color,dash,width]=styles[i];
      ctx.beginPath();
      for (let k=first;k<end;k++) ctx.lineTo(X(y[k]),Y(value(a,k)));
      ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.stroke();
      if (i===0) {
        ctx.lineTo(X(y[end-1]),Y(0));ctx.lineTo(X(y[first]),Y(0));ctx.closePath();
        ctx.fillStyle='#1919190f';ctx.fill();
      }
    }
    ctx.restore();
    ctx.lineWidth=1;ctx.strokeStyle='#888';ctx.strokeRect(left,top,right-left,bottom-top);
    read=(px,py)=>{
      if(px<left||px>right||py<top||py>bottom) return '';
      const k=nearest(y,lo+(px-left)*(hi-lo)/(right-left));
      return format(y[k])+(channels?' meV':'')+' · '+curves.map(({a,i})=>
        (channels?styles[i][0]:'I')+' '+format(value(a,k))).join(' · ');
    };
  }
  canvas.onpointermove=e=>{
    const el=$('cut-readout'),text=read?.(e.offsetX,e.offsetY);
    el.hidden=!text;el.textContent=text||'';
    el.style.left=e.offsetX>canvas.clientWidth/2?'15%':'auto';
    el.style.right=e.offsetX>canvas.clientWidth/2?'auto':'5%';
  };
  canvas.onpointerleave=()=>{$('cut-readout').hidden=true;};
  new ResizeObserver(draw).observe(canvas);
  return {setup,reset,set_geometry,draw,draw_modes,get overlay(){return overlay;},
    set overlay(show){overlay=show;drawPlot();},get index(){return selected;}};
})();
