"use strict";
// Linked cuts use the sampled columns, independent of colour clipping.
// Each plot owns its cursor and manual cut scale. The overlays follow
// the shared toolbar, including when two results have different grids.
function energy_cut(suffix,options) {
  const $=id=>document.getElementById(id+suffix);
  let result;
  const map=$('chart'),cursor=$('map-cursor'),canvas=$('cut');
  let selected=0,geometry=null,drag=null,read=null;
  let manual={},shared=null,integral=null;
  const radial=()=>result.plan.kind==='powder' && $('powder-cut').value==='integral';
  $('powder-cut').onchange=()=>{manual={};shared=null;setup();drawPlot();};
  const active=()=>!!result&&!$('cut-panel').hidden;
  const format=v=>String(Number(v.toPrecision(4)));
  function reset(data) {
    result=data;
    if (!data) {shared=integral=geometry=read=drag=null;return;}
    selected=data.ticks?.length>2?data.x.indexOf(data.ticks[1][1]):Math.floor(data.x.length/2);
    manual={};shared=integral=null;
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
    const side=PlotStyle.cut_side(x,selected);
    cursor.style.left=geometry.X(x[selected])+side*2+'px';
  }
  function update() {
    const {x,plan:p,ticks}=result;
    const tick=ticks?.findIndex(t=>t[1]===x[selected]);
    const name=ticks?.[tick+(x[selected]===x[selected-1]?1:0)]?.[0];
    const frame=ticks&&result_frame(result);
    const point=frame&&frame.show(Model.grid_rlu(result.points[selected],p.L));
    const q=point?math_coord(frame.axes.map(i=>frame.basis==='cartesian'?q_value(point[i]):point[i]),'Q')+
      (frame.basis==='cartesian'?' '+momentum_units(frame):''):
      tex(magnitude+' = '+quantity(format(q_value(x[selected])))+'\\,'+inverse_unit());
    const edges=options.continuum&&result.edges?' · '+with_unit(result.edges.map(edge=>quantity(format(energy_value(edge[selected])))).join('\\,\\text{–}\\,'),Units.energy):'';
    $('cut-position').innerHTML=(name?math_name(name)+' · ':'')+q+edges;
    if (!suffix && result.modes && $('pole-weights'))
      $('pole-weights').innerHTML=pole_table(result,selected);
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
  function draw_modes(ctx,X,Y,left,top,width,height,scale,signed) {
    if (!(options.overlay||options.linear||options.continuum)) return;
    const colour=PlotStyle.ink(result,result.channels[contribution],scale,energy_limits,active_stops(signed));
    ctx.save();
    ctx.beginPath();ctx.rect(left,top-.5,width,height+1);ctx.clip();
    PlotStyle.canvas(ctx,result,options,selected,X,Y,colour);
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
  function intensity(sample) {
    const automatic=range(sample);
    // Keep real negative corrections visible, including in a nominally
    // positive channel. cut_limits already suppresses numerical noise.
    const signed=logarithmic&&(signed_scale()||automatic[0]<0);
    const key=scale_key(result)+(signed?'_signed':'');
    return {key,...cut_axis(manual[key]||automatic,logarithmic,signed)};
  }
  function set_limit(values) {
    const {key,positive,limits:[lo,hi]}=intensity(sampling());
    const a=values.cut_min??lo,b=values.cut_max??hi;
    ensure(b>a && Number.isFinite(b-a),'Choose increasing cut intensity limits.');
    ensure(!positive||a>0,'The logarithmic cut needs a positive minimum.');
    manual[key]=[a,b];
  }
  function redraw() {
    draw();
    if (!suffix&&Comparison.active) Comparison.other.draw();
  }
  function fit() {
    const sample=sampling(),{key}=intensity(sample);
    manual[key]=bounds(sample,selected);redraw();
  }
  function auto() {delete manual[intensity(sampling()).key];redraw();}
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
    const scale=intensity(sample),{key,limits:[min,max]}=scale;
    const shared=suffix&&Comparison.active&&getComputedStyle(document.getElementById('pair')).display==='grid'&&
      Cut.radial()===radial()&&Cut.snapshot().limits.every((v,i)=>v===[min,max][i]);
    const left=w<460?57:78,right=w-22,top=15,bottom=h-43;
    const axis=$('cut-window');
    axis.style.setProperty('--left',left+'px');
    axis.style.setProperty('--top',top+'px');
    axis.style.setProperty('--bottom',bottom+'px');
    // Moving the cursor should leave both the limits and any pending edit intact.
    const factor=radial()?1:Units.response(result.plan);
    const axis_factor=radial()?Units.q:Units.e;
    const range_key=[factor,key,radial(),min,max,!!manual[key]].join();
    if (axis.dataset.range!==range_key) {
      axis.dataset.range=range_key;
      const prefix=suffix?'b_':'';
      const label=v=>{
        const x=manual[key]?v:Number(v.toPrecision(3));
        const plain=axis_text(x),exp=x.toExponential().replace('e+','e');
        return exp.length<plain.length?exp:plain;
      };
      patch(axis,num(prefix+'cut_max',max,'Cut maximum',false,label)+num(prefix+'cut_min',min,'Cut minimum',false,label));
      $('reset-cut').hidden=!manual[key];
      canvas.setAttribute('aria-label',contribution_names[contribution]+' · '+(radial()?'Window integral versus momentum magnitude':'Intensity versus energy')+
        (scale.log?(scale.signed?', symmetric logarithmic intensity':', logarithmic intensity'):''));
    }
    if (right<=left||bottom<=top) return;
    const X=v=>left+(v-lo)*(right-left)/(hi-lo);
    const Y=v=>bottom-scale.position(v)*(bottom-top);
    if (!radial()) {
      const {lo:a,hi:b}=result.plan;
      if (lo<a) uncomputed(ctx,left,top,X(a)-left,bottom-top);
      if (hi>b) uncomputed(ctx,X(b),top,right-X(b),bottom-top);
    }
    ctx.textBaseline='middle';ctx.font=plot_font(13);
    function grid(x0,y0,x1,y1,stroke) {
      ctx.beginPath();ctx.moveTo(x0,y0);ctx.lineTo(x1,y1);ctx.strokeStyle=stroke;ctx.stroke();
    }
    ctx.fillStyle='#383838';ctx.textAlign='right';
    const count=Math.max(2,Math.floor((bottom-top)/24));
    const marks=scale.log?scale.log_ticks(factor,count).map(v=>v/factor):display_ticks(factor,min,max,count);
    for (const v of marks) {
      grid(left,Y(v),right,Y(v),v===0?'#aaa':'#e6e6e6');
      if (!shared&&Y(v)>top+20&&Y(v)<bottom-20) ctx.fillText(scientific(format(v*factor)),left-7,Y(v),left-22);
    }
    ctx.textAlign='center';
    for (const v of display_ticks(axis_factor,lo,hi,Math.min(12,Math.max(3,Math.floor((right-left)/64))))) {
      grid(X(v),top,X(v),bottom,'#ebebeb');ctx.fillText(scientific(format(v*axis_factor)),X(v),bottom+13,42);
    }
    ctx.font=plot_font(15);
    if (radial()) draw_tex(ctx,'powder',(left+right)/2,h-11,16);
    else ctx.fillText('Energy ('+Units.energy+')',(left+right)/2,h-10);
    ctx.save();ctx.translate(11,(top+bottom)/2);ctx.rotate(-Math.PI/2);
    // Leave room for both editable axis limits and a gap beside the label.
    const label_width=Math.max(10,bottom-top-36);
    if (radial() && label_width<120) ctx.font=plot_font(13);
    if (!shared) ctx.fillText(radial()?'Integrated intensity':'Intensity',0,0,label_width);
    ctx.restore();
    ctx.save();ctx.beginPath();ctx.rect(left,top,right-left,bottom-top);ctx.clip();
    if (radial()) {
      const at=X(y[selected]);
      grid(at,top,at,bottom,'#c72828');
    }
    PlotStyle.canvas(ctx,result,options,selected,X,null,'#222222',[top,bottom]);
    ctx.lineJoin='round';
    const tolerance=1e-10*(max-min);
    let highest=max+tolerance,lowest=min-tolerance,over,under;
    // Leave gaps in both the line and its fill at masked energies.
    let start;
    const finish=last=>{
      if (start===undefined) return;
      ctx.strokeStyle='#171717';ctx.lineWidth=2;ctx.setLineDash([]);ctx.stroke();
      ctx.lineTo(X(y[last]),Y(0));ctx.lineTo(X(y[start]),Y(0));ctx.closePath();
      ctx.fillStyle='#1919190f';ctx.fill();
      start=undefined;
    };
    for (let k=first;k<end;k++) {
      const v=value(k);
      if (!Number.isFinite(v)) {finish(k-1);continue;}
      if (start===undefined) {start=k;ctx.beginPath();}
      ctx.lineTo(X(y[k]),Y(v));
      if (y[k]>=lo && y[k]<=hi) {
        if (v>highest) {highest=v;over=k;}
        if (!scale.positive&&v<lowest) {lowest=v;under=k;}
      }
    }
    finish(end-1);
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
      return tex(quantity(format(y[k]*axis_factor))+'\\,'+(radial()?inverse_unit():unit_tex(Units.energy)))+
        ' · '+contribution_names[contribution]+' '+(Number.isFinite(value(k))?tex(quantity(format(value(k)*factor))):'masked by Sunny');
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
      const {limits,log,signed}=intensity(sample);
      return {...sample,limits,log,signed,index:selected,radial:radial()};
    },
    create:id=>energy_cut(id,options),get index(){return selected;},
    get overlay(){return options.overlay;},set overlay(show){options.overlay=show;drawPlot();},
    get linear(){return options.linear;},set linear(show){options.linear=show;drawPlot();},
    get continuum(){return options.continuum;},set continuum(show){options.continuum=show;},
    get onsets(){return options.onsets;},set onsets(show){options.onsets=show;drawPlot();}};
}
const Cut=energy_cut('',{overlay:false,linear:false,continuum:false,onsets:false});
