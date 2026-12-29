"use strict";
// Linked cuts use the sampled columns, independent of colour clipping.
// Each plot owns its cursor and manual cut scale. The overlays follow
// the shared toolbar, including when two results have different grids.
function energy_cut(suffix,options) {
  const $=id=>document.getElementById(id+suffix);
  let result;
  const map=$('chart'),cursor=$('map-cursor'),canvas=$('cut');
  let selected=0,geometry=null,drag=null,read=null;
  let manual=[],shared=null,integral=null;
  const radial=()=>result.plan.kind==='powder' && $('powder-cut').value==='integral';
  $('powder-cut').onchange=()=>{manual=[];shared=null;setup();drawPlot();};
  const active=()=>!!result&&!$('cut-panel').hidden;
  const format=v=>String(Number(v.toPrecision(4)));
  function reset(data) {
    result=data;
    if (!data) {shared=integral=geometry=read=drag=null;return;}
    selected=data.ticks?.length>2?data.x.indexOf(data.ticks[1][1]):Math.floor(data.x.length/2);
    manual=[];shared=integral=null;
    $('powder-cut').value='energy';
    geometry=drag=read=null;
    $('cut-readout').hidden=true;
  }
  function setup() {
    geometry=null;cursor.hidden=true;
    map.tabIndex=active()?0:-1;
    if (!active()) return;
    $('cut-readout').hidden=true;
    $('powder-cut').hidden=result.plan.kind!=='powder';
    const name=contribution_names[contribution];
    map.setAttribute('aria-label',name+' spectrum. Select a column or use left and right arrows to step.');
    canvas.setAttribute('aria-label',name+' · '+(radial()?'Window integral versus momentum magnitude':'Intensity versus energy'));
    update();
  }
  function set_geometry(box) {
    geometry=box;
    cursor.style.top=box.top+'px';cursor.style.height=box.height+'px';
    cursor.hidden=false;
    position();
  }
  function position() {
    if (!geometry) return;
    const {x}=result;
    const side=x[selected]===x[selected+1]?-1:x[selected]===x[selected-1]?1:0;
    cursor.style.left=geometry.X(x[selected])+side*2+'px';
  }
  function update() {
    const {x,plan:p,ticks}=result;
    const tick=ticks?.findIndex(t=>t[1]===x[selected]);
    const name=ticks?.[tick+(x[selected]===x[selected-1]?1:0)]?.[0];
    const frame=ticks&&result_frame(result);
    const point=frame&&frame.show(Model.grid_rlu(result.points[selected],p.L));
    const q=point?math_coord(frame.axes.map(i=>point[i]),'Q')+
      (frame.basis==='cartesian'?' '+momentum_units(frame):''):
      tex(magnitude+' = '+quantity(format(x[selected]))+'\\,'+inverse_angstrom);
    const edges=options.continuum&&result.edges?' · '+result.edges.map(edge=>format(edge[selected])).join(' – ')+' meV':'';
    $('cut-position').innerHTML=(name?math_name(name)+' · ':'')+q+edges;
    $('cut-position').title='Column '+(selected+1)+' of '+x.length;
    $('cut-prev').disabled=selected===0;$('cut-next').disabled=selected===x.length-1;
    position();
    draw();
  }
  function select(i,link=true) {
    if (!result) return;
    const next=Math.max(0,Math.min(result.x.length-1,i));
    if (next===selected) return;
    selected=next;
    if (!active()) return;
    $('cut-readout').hidden=true;
    update();
    if (link) Comparison.sync(suffix,selected);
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
  // Trace only the physical edges. The shaded spectrum can have gaps
  // between different band pairs, so leave the intensities untouched.
  function draw_modes(ctx,X,Y,left,top,width,height) {
    const {overlay,linear,continuum,onsets}=options;
    if (!overlay&&!continuum&&!(linear&&result.linear_modes)) return;
    ctx.save();
    ctx.beginPath();ctx.rect(left,top,width,height);ctx.clip();
    ctx.lineJoin='round';
    function curves(rows,dash,thickness,ink,halo) {
      ctx.setLineDash(dash);ctx.beginPath();
      for (const row of rows) {
        let start=true;
        for (let i=0;i<row.length;i++) {
          if (!Number.isFinite(row[i])) {start=true;continue;}
          if (start||result.x[i]===result.x[i-1]) ctx.moveTo(X(result.x[i]),Y(row[i]));
          else ctx.lineTo(X(result.x[i]),Y(row[i]));
          start=false;
        }
      }
      ctx.lineWidth=thickness+1.6;ctx.strokeStyle=halo;ctx.stroke();
      ctx.lineWidth=thickness;ctx.strokeStyle=ink;ctx.stroke();
    }
    if (continuum&&onsets&&result.onsets) curves(result.onsets,[2,4],1.1,'#222222aa','#ffffff80');
    if (linear&&result.linear_modes) curves(result.linear_modes,[],1.4,'#1958ad','#ffffffe0');
    if (overlay) curves(result.modes,[5,4],1.4,'#131313','#ffffffcb');
    if (continuum) curves(result.edges,[],1.65,'#212121','#ffffffdd');
    ctx.restore();
  }
  function sampling() {
    const {channels,y,x,plan:p}=result;
    const [lo,hi]=energy_limits;
    if (radial()) {
      if (!integral || integral.lo!==lo || integral.hi!==hi)
        integral={lo,hi,values:integrate_window(result,lo,hi)};
      return {lo:x[0],hi:x.at(-1),first:0,end:x.length,data:integral.values[contribution],axis:x,columns:1};
    }
    const first=Math.max(0,Math.floor((lo-p.lo)*y.length/(p.hi-p.lo)));
    const end=Math.min(y.length,1+Math.ceil((hi-p.lo)*y.length/(p.hi-p.lo)));
    return {lo,hi,first,end,data:channels[contribution],axis:y,columns:x.length};
  }
  function bounds({data,first,end,columns},column=null) {
    if (first>=end) return [0,1];
    return cut_limits([data],columns,first,end,columns===1?0:column);
  }
  function range(sample) {
    if (manual[contribution]) return manual[contribution];
    const a=auto_range(sample);
    if (!Comparison.active) return a;
    const other=suffix?Cut:Comparison.other;
    if (radial()!==other.radial()) return a;
    const b=other.auto_range();
    return [Math.min(a[0],b[0]),Math.max(a[1],b[1])];
  }
  function auto_range(sample=sampling()) {
    if (!shared || shared.data!==sample.data || shared.first!==sample.first || shared.end!==sample.end)
      shared={data:sample.data,first:sample.first,end:sample.end,limits:bounds(sample)};
    return shared.limits;
  }
  function set_limit(values) {
    const [lo,hi]=range(sampling());
    const a=values.cut_min??lo,b=values.cut_max??hi;
    ensure(b>a && Number.isFinite(b-a),'Choose increasing cut intensity limits.');
    manual[contribution]=[a,b];
  }
  function fit() {manual[contribution]=bounds(sampling(),selected);draw();}
  function auto() {manual[contribution]=null;draw();}
  function draw() {
    if (!active() || $('cut-panel').hidden) return;
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if (!w||!h) return;
    const ratio=window.devicePixelRatio||1;
    canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
    const ctx=canvas.getContext('2d');
    ctx.scale(ratio,ratio);ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h);
    const sample=sampling();
    const {lo,hi,first,end,data,axis:y,columns}=sample;
    const value=k=>data[k*columns+(columns===1?0:selected)];
    const [min,max]=range(sample);
    const left=w<460?57:78,right=w-22,top=15,bottom=h-43;
    const axis=$('cut-window');
    axis.style.setProperty('--left',left+'px');
    axis.style.setProperty('--top',top+'px');
    axis.style.setProperty('--bottom',bottom+'px');
    // Moving the cursor should leave both the limits and any pending edit intact.
    const range_key=[contribution,min,max,!!manual[contribution]].join();
    if (axis.dataset.range!==range_key) {
      axis.dataset.range=range_key;
      const prefix=suffix?'b_':'';
      patch(axis,num(prefix+'cut_max',max,'Cut maximum',false,axis_text)+num(prefix+'cut_min',min,'Cut minimum',false,axis_text));
      $('reset-cut').hidden=!manual[contribution];
    }
    if (right<=left||bottom<=top) return;
    const X=v=>left+(v-lo)*(right-left)/(hi-lo);
    const Y=v=>bottom-(v-min)*(bottom-top)/(max-min);
    if (!radial()) {
      const {lo:a,hi:b}=result.plan;
      if (lo<a) uncomputed(ctx,left,top,X(a)-left,bottom-top);
      if (hi>b) uncomputed(ctx,X(b),top,right-X(b),bottom-top);
    }
    ctx.textBaseline='middle';ctx.font=canvas_font(13);
    function grid(x0,y0,x1,y1,stroke) {
      ctx.beginPath();ctx.moveTo(x0,y0);ctx.lineTo(x1,y1);ctx.strokeStyle=stroke;ctx.stroke();
    }
    ctx.fillStyle='#383838';ctx.textAlign='right';
    for (const v of axis_ticks(min,max,Math.max(2,Math.floor((bottom-top)/24)))) {
      grid(left,Y(v),right,Y(v),v===0?'#aaa':'#e6e6e6');
      if (Y(v)>top+20&&Y(v)<bottom-20) ctx.fillText(format(v),left-7,Y(v),left-22);
    }
    ctx.textAlign='center';
    for (const v of axis_ticks(lo,hi,Math.min(12,Math.max(3,Math.floor((right-left)/64))))) {
      grid(X(v),top,X(v),bottom,'#ebebeb');ctx.fillText(format(v),X(v),bottom+13,42);
    }
    ctx.font=canvas_font(15);
    if (radial()) draw_tex(ctx,'powder',(left+right)/2,h-11,16);
    else ctx.fillText('Energy (meV)',(left+right)/2,h-10);
    ctx.save();ctx.translate(11,(top+bottom)/2);ctx.rotate(-Math.PI/2);
    // Leave room for both editable axis limits and a gap beside the label.
    const label_width=Math.max(10,bottom-top-36);
    if (radial() && label_width<120) ctx.font=canvas_font(13);
    ctx.fillText(radial()?'Integrated intensity':'Intensity',0,0,label_width);ctx.restore();
    ctx.save();ctx.beginPath();ctx.rect(left,top,right-left,bottom-top);ctx.clip();
    if (radial()) {
      const at=X(y[selected]);
      grid(at,top,at,bottom,'#c72828');
    }
    const {overlay,linear,continuum,onsets}=options;
    if (result.edges&&continuum) {
      if (onsets&&result.onsets) {
        ctx.setLineDash([2,4]);
        for (const row of result.onsets) grid(X(row[selected]),top,X(row[selected]),bottom,'#5558');
      }
      ctx.setLineDash([]);
      for (const edge of result.edges) grid(X(edge[selected]),top,X(edge[selected]),bottom,'#333');
    }
    if (linear&&result.linear_modes) {
      ctx.setLineDash([]);
      for (const row of result.linear_modes) if (Number.isFinite(row[selected]))
        grid(X(row[selected]),top,X(row[selected]),bottom,'#1958adbb');
    }
    if (result.modes&&overlay) {
      ctx.setLineDash([3,4]);
      for(const mode of result.modes) grid(X(mode[selected]),top,X(mode[selected]),bottom,'#2229');
    }
    ctx.lineJoin='round';
    const tolerance=1e-10*(max-min);
    let highest=max+tolerance,lowest=min-tolerance,over,under;
    ctx.beginPath();
    for (let k=first;k<end;k++) {
      const v=value(k);
      ctx.lineTo(X(y[k]),Y(v));
      if (y[k]>=lo && y[k]<=hi) {
        if (v>highest) {highest=v;over=k;}
        if (v<lowest) {lowest=v;under=k;}
      }
    }
    ctx.strokeStyle='#171717';ctx.lineWidth=2;ctx.setLineDash([]);ctx.stroke();
    if (first<end) {
      ctx.lineTo(X(y[end-1]),Y(0));ctx.lineTo(X(y[first]),Y(0));ctx.closePath();
    }
    ctx.fillStyle='#1919190f';ctx.fill();
    ctx.restore();
    ctx.lineWidth=1;ctx.strokeStyle='#888';ctx.strokeRect(left,top,right-left,bottom-top);
    for (const [index,edge,sign] of [[over,top,1],[under,bottom,-1]]) {
      if (index==null) continue;
      const x=X(y[index]);
      ctx.fillStyle='#b21e20';ctx.beginPath();ctx.moveTo(x,edge-5*sign);
      ctx.lineTo(x-5,edge+3*sign);ctx.lineTo(x+5,edge+3*sign);ctx.fill();
    }
    canvas.dataset.clipped=String(over!=null||under!=null);
    read=(px,py)=>{
      if(px<left||px>right||py<top||py>bottom) return '';
      if (!radial()&&(px<X(result.plan.lo)||px>X(result.plan.hi))) return '';
      const k=nearest(y,lo+(px-left)*(hi-lo)/(right-left));
      return format(y[k])+(radial()?' '+tex(inverse_angstrom):' meV')+' · '+contribution_names[contribution]+' '+format(value(k));
    };
  }
  canvas.onpointermove=e=>{
    const el=$('cut-readout'),text=read?.(e.offsetX,e.offsetY);
    el.hidden=!text;el.innerHTML=text||'';
    el.style.left=e.offsetX>canvas.clientWidth/2?'15%':'auto';
    el.style.right=e.offsetX>canvas.clientWidth/2?'auto':'5%';
  };
  canvas.onpointerleave=()=>{$('cut-readout').hidden=true;};
  new ResizeObserver(draw).observe(canvas);
  return {setup,reset,select,radial,auto_range,set_geometry,draw,draw_modes,fit,auto,set_limit,
    snapshot() {
      const sample=sampling();
      return {...sample,limits:range(sample),index:selected,radial:radial()};
    },
    create:id=>energy_cut(id,options),get index(){return selected;},
    get overlay(){return options.overlay;},set overlay(show){options.overlay=show;drawPlot();},
    get linear(){return options.linear;},set linear(show){options.linear=show;drawPlot();},
    get continuum(){return options.continuum;},set continuum(show){options.continuum=show;},
    get onsets(){return options.onsets;},set onsets(show){options.onsets=show;drawPlot();}};
}
const Cut=energy_cut('',{overlay:false,linear:false,continuum:false,onsets:false});
