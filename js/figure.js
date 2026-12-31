"use strict";
// Print geometry is independent of CSS, screen resolution and the Results
// cursor. Take the viewed component and scales from the existing plot.
const PlotFigure=(()=>{
  const width=FigureFile.text_width;
  const fmt=v=>scientific(Number(v.toPrecision(4)));
  const span=(a,b,x,y)=>v=>x+(y-x)*(v-a)/(b-a);
  const max_text=(list,size)=>Math.max(0,...list.map(v=>width(fmt(v),size)));
  function snapshot(data,cut,letter) {
    const {model:m,plan:p,x}=data;
    const view={data,letter,values:data.channels[contribution],kind:p.kind};
    if (line_result(p)) {
      view.kind='curve';view.limits=line_limits(p);
      return view;
    }
    const signed=signed_scale();
    view.scale=intensity_scale(...current_limits(data),logarithmic,signed);
    view.palette=active_stops(signed);
    if (p.kind==='plane') {
      const {corners,labels,aspect}=Plane.axes(m,p.plane,plane_view);
      const [x0,y0]=[0,1].map(i=>Math.min(...corners.map(q=>q[i])));
      const [x1,y1]=[0,1].map(i=>Math.max(...corners.map(q=>q[i])));
      view.map={corners,labels,aspect,x0,y0,x1,y1,lookup:Plane.pixel_lookup(m,p.plane)};
    } else {
      view.limits=energy_limits.slice();
      view.cut=cut.snapshot();
      if (p.kind==='path') {
        view.ink=PlotStyle.ink(data,view.values,view.scale,view.limits,view.palette);
        const frame=result_frame(data);
        const q=frame.show(Model.grid_rlu(data.points[cut.index],p.L));
        view.cut.symbol='Q';
        view.cut.label='= ('+frame.axes.map(i=>fmt(frame.basis==='cartesian'?q_value(q[i]):q[i])).join(', ')+')';
        view.cut.inverse=frame.basis==='cartesian';
        if (!view.cut.inverse) view.cut.label+=' r.l.u.';
      } else if (view.cut.radial) {
        view.cut.label=view.limits.map(v=>fmt(energy_value(v))).join(' – ')+' '+Units.energy;
      } else {
        view.cut.symbol='radial';view.cut.inverse=true;
        view.cut.label='= '+fmt(q_value(x[cut.index]));
      }
    }
    return view;
  }
  // Keep the physical width per panel consistent across APS presets.
  // The 0.25 inch space between columns is the only horizontal gutter.
  function layout(views,options) {
    const {size,part}=options,pair=views.length===2,w=72*options.width;
    const side=pair&&(size==='two'||size==='custom'&&w>=2*3.375*72);
    const pw=side?(w-18)/2:w;
    const wide=pw>5*72;
    let ph=part==='both'?(wide?360:270):(wide?252:162);
    const share=side?PlotStyle.comparison(views[0].data,views[1].data):null;
    if (views[0].map) {
      const margin=share?.axis?(options.bar?44:32):(options.bar?74:46);
      ph=Math.max(...views.map(({map:m})=>Math.max(136,44+(pw-margin)*m.aspect*(m.y1-m.y0)/(m.x1-m.x0))));
    }
    if (pair) ph+=18;
    const rows=pair&&!side?2:1,gap=rows===2?9:0;
    const height=options.height??Math.ceil((rows*ph+gap)*1000/72)/1000;
    const h=height*72;
    return {side,share,pw,w,h,ph:(h-gap)/rows,gap,height};
  }
  function ticks(a,b,count,ends=false) {
    let marks=axis_ticks(a,b,count);
    if (ends) {
      const margin=.52*(b-a)/count;
      marks=[a,...marks.filter(t=>t>a+margin&&t<b-margin),b];
    }
    return marks;
  }
  const along=(length,step)=>Math.max(2,Math.min(10,Math.floor(length/step)));
  function horizontal(g,X,y,marks) {
    let last=-Infinity;
    for (const v of marks) {
      const x=X(v),label=fmt(v),half=width(label,8)/2;
      if (x-half<last+3) continue;
      g.line(x,y,x,y+2.5);g.text(label,x,y+8);last=x+half;
    }
  }
  function vertical(g,Y,x,marks,hideLabels=false) {
    for (const v of marks) {
      const y=Y(v);
      g.line(x-2.5,y,x,y);
      if (!hideLabels) g.text(fmt(v),x-4.5,y,8,1);
    }
  }
  function bar_marks(view,h) {
    const n=h<85?2:4;
    return Array.from({length:n+1},(_,i)=>view.scale.tick(i/n)*Units.response(view.data.plan));
  }
  function bar(g,view,x,t,b,marks,share) {
    const w=5.5;
    g.image([x,t],[w,0],[0,b-t],(_,h)=>{
      const rgb=new Uint8Array(3*h);
      for (let i=0;i<h;i++) PlotStyle.colour(rgb,i,view.palette,1-(i+.5)/h);
      return {w:1,h,rgb};
    });
    g.box(x,t,x+w,b);
    g.math(map_symbol(view.data.plan,share),x+w/2,t-7,share?.both_forms?7:8);
    marks.forEach((v,i)=>{
      const y=b-i*(b-t)/(marks.length-1);
      g.line(x+w,y,x+w+2.5,y);g.text(fmt(v),x+w+4,y,7.5,0);
    });
  }
  function plane_axis(g,label,x,y,space,rotate=false) {
    if (label.startsWith('[')) return g.math(label,x,y,Math.min(9,space*1000/plot_symbol(label).bounds[2]),rotate);
    const key=label.split(' ')[0];
    if (key!=='Q') return g.math(key,x,y,9,rotate);
    const text=label.slice('Q · '.length,-' (Å⁻¹)'.length);
    const half=width(text,8)/2,scale=Math.min(1,space/(2*half+42));
    const shift=v=>rotate?[x,y-scale*v]:[x+scale*v,y];
    g.math('dot',...shift(-half-11),9*scale,rotate);
    g.text(text,...shift(-4),8*scale,.5,rotate);
    g.math('inverse',...shift(half+8),9*scale,rotate);
  }
  // Split the extra space from omitted axes evenly between the two maps.
  function extent({x,w,share,second},left,right) {
    if (!share?.axis) return [x+left,x+w-right];
    const width=w-(left+right)/2-6;
    return second?[x+w-right-width,x+w-right]:[x+left,x+left+width];
  }
  function plane(g,view,opts,box) {
    const {x,y,w,h,skipBar,skipY}=box;
    const {x0,x1,y0,y1,corners,labels,lookup,aspect}=view.map;
    const n=view.data.plan.plane.n;
    const marks=bar_marks(view,h-44);
    const q=plane_view==='cartesian'?Units.q:1;
    const xt=ticks(x0*q,x1*q,along(w-68,38)),yt=ticks(y0*q,y1*q,along(h-44,22));
    const pad=Math.max(32,max_text(yt,8)+21);
    const [l,r]=extent(box,pad,Math.max(max_text(xt,8)/2+4,opts.bar?23+max_text(marks,7.5):10));
    const room=r-l;
    const factor=Math.min(room/(x1-x0),(h-44)/(aspect*(y1-y0)));
    if (!(factor>0)) throw Error('Increase the figure size to fit the plane axes.');
    const W=factor*(x1-x0),H=factor*aspect*(y1-y0);
    const left=l+(room-W)/2,top=y+14+(h-44-H)/2,right=left+W,bottom=top+H;
    const X=span(x0,x1,left,right),Y=span(y0,y1,bottom,top);
    const points=corners.map(([a,b])=>[X(a),Y(b)]),[o,u,,v]=points;
    // Use the same nearest-cell metric as the live affine plane. Preserve
    // half-width cells at both boundaries, including on very small grids.
    g.image(o,[u[0]-o[0],u[1]-o[1]],[v[0]-o[0],v[1]-o[1]],(w,h)=>{
      if (!lookup) {w=Math.min(w,2*(n-1));h=Math.min(h,2*(n-1));}
      const rgb=new Uint8Array(3*w*h),dx=(n-1)/w,dy=(n-1)/h;
      for (let j=0,k=0;j<h;j++) {
        const b=(j+.5)*dy;
        for(let i=0;i<w;i++) {
          const a=(i+.5)*dx;
          const value=view.values[lookup?lookup(a,b):Math.round(b)*n+Math.round(a)];
          PlotStyle.colour(rgb,k++,view.palette,view.scale.position(value));
        }
      }
      return {w,h,rgb};
    });
    g.path([...points,o]);
    g.line(left,top,left,bottom);g.line(left,bottom,right,bottom);
    horizontal(g,v=>X(v/q),bottom,xt);vertical(g,v=>Y(v/q),left,yt,skipY);
    plane_axis(g,labels[0],(left+right)/2,bottom+21,2*Math.min((left+right)/2-x,x+w-(left+right)/2)-5);
    if (!skipY) plane_axis(g,labels[1],left-pad+8,(top+bottom)/2,h-22,true);
    if (opts.bar&&!skipBar) bar(g,view,right+8,top,bottom,marks,box.share);
    return top;
  }
  function hatch(g,x,y,w,h) {
    if (w<=0||h<=0) return;
    g.clip(x,y,w,h);
    for(let i=-h;i<w;i+=5) g.line(x+i,y+h,x+i+h,y,'#d3d3d3',.5);
    g.end();
  }
  function spectrum(g,view,Y,l,t,r,b) {
    const {data,values,limits:[lo,hi],palette,scale}=view,p=data.plan;
    const top=Math.max(t,Math.min(b,Y(p.hi))),bottom=Math.min(b,Math.max(t,Y(p.lo)));
    hatch(g,l,t,r-l,top-t);hatch(g,l,bottom,r-l,b-bottom);
    if (top>=bottom) return;
    const e0=Math.max(lo,p.lo),e1=Math.min(hi,p.hi);
    g.image([l,top],[r-l,0],[0,bottom-top],(w,h)=>{
      const rgb=new Uint8Array(w*h*3);
      PlotStyle.spectrum(data,values,scale,palette,e0,e1,w,h,rgb);
      return {w,h,rgb};
    });
  }
  // Split at discontinuities and non-finite branches. Clamp only with a
  // drawing clip, retaining the true intersection of a line with each edge.
  function curve(g,x,Y,X,at,style,first=0,end=x.length) {
    let points=[];
    function flush() {
      if (points.length>1) {
        g.path(points,style.ink,style.weight);
      }
      points=[];
    }
    for(let i=first;i<end;i++) {
      const v=at(i);
      if (x[i]===x[i-1]||!Number.isFinite(v)) flush();
      if (Number.isFinite(v)) points.push([X(x[i]),Y(v)]);
    }
    flush();
  }
  function overlays(g,view,opts,X,Y,t,b,cut=false) {
    const ink=cut?'#171717':view.ink;
    const halo=ink==='#ffffff'?'#111111':'#ffffff';
    if (opts.continuum) PlotStyle.continuum(view.data,view.cut.index,X,Y,ink,cut?[t,b]:null,
      (points,colour,alpha,clip,outline)=>{
        if (clip) g.clip(...clip);
        g.shade(points,colour,alpha,outline);
        if (clip) g.end();
      });
    PlotStyle.bands(view.data,opts,view.cut.index,X,Y,1,(pts,dash,phase,weight)=>{
      if (!cut) g.path(pts,halo,weight+.25,dash,false,phase,true);
      g.path(pts,ink,weight,dash,false,phase,true);
    },cut?[t,b]:null);
  }
  function waypoints(g,marks,X,t,b,box) {
    const ends=[],size=8;
    let hidden=0;
    marks.forEach(([name,v],i)=>{
      const prev=marks[i-1]?.[1]===v,next=marks[i+1]?.[1]===v;
      const x=X(v),key='point:'+name,symbol=plot_tex.symbols[key];
      const half=(symbol?symbol.bounds[2]*9/1000:width(name,size))/2;
      const cx=Math.min(box.x+box.w-half-2,Math.max(box.x+half+2,x+(next?-1:prev?1:0)*(half+3)));
      if (next) {
        g.line(x,t,x,b,'#ffffff',1.6);g.line(x,t,x,b+13,'#333333',.65);
      } else if (!prev&&i&&i+1<marks.length) g.line(x,t,x,b,'#b5b5b5',.5);
      g.line(x,b,x,b+2.5);
      const row=[0,1].find(j=>cx-half>=(ends[j]??-Infinity)+2);
      if (row===undefined||half*2>box.w-4) {hidden++;return;}
      const y=b+8.5+row*10;
      if (symbol) g.math(key,cx,y,9);else g.text(name,cx,y,size);
      ends[row]=cx+half;
    });
    if (hidden) g.crowded=true;
  }
  function main_plot(g,view,opts,box) {
    if (view.map) return plane(g,view,opts,box);
    const {x,y,w,h}=box,{data,limits:[lo,hi]}=view;
    const line=view.kind==='curve',showBar=opts.bar&&!line;
    const factor=line?Units.response(data.plan):Units.e;
    const count=along(h-40,20),marks=ticks(lo*factor,hi*factor,count,!line);
    const colour=showBar?bar_marks(view,h-40):[];
    const pad=Math.max(32,22+max_text(marks,8));
    const [l,r]=extent(box,pad,showBar?22+max_text(colour,7.5):17);
    const t=y+(showBar?14:9),b=y+h-(data.ticks?25:29);
    const X=span(data.x[0],data.x.at(-1),l,r),Y=span(lo,hi,b,t);
    if (r-l<30||b-t<20) throw Error('Increase the dimensions to fit the axis labels.');
    if (line) {
      for(const v of marks) g.line(l,Y(v/factor),r,Y(v/factor),v===0?'#999999':'#e3e3e3');
    } else {
      spectrum(g,view,Y,l,t,r,b);
      if (showBar&&!box.skipBar) bar(g,view,r+8,t,b,colour);
    }
    if (data.ticks) waypoints(g,data.ticks,X,t,b,box);
    else {
      horizontal(g,v=>X(v/Units.q),b,ticks(data.x[0]*Units.q,data.x.at(-1)*Units.q,along(r-l,32)));
      g.math('powder',(l+r)/2,b+21,9);
    }
    vertical(g,v=>Y(v/factor),l,marks,box.skipY);
    if (!box.skipY) {
      if (is_static(data.plan)) {
        const key=moment_axis(data.plan,box.share);
        g.math(key,x+8,(t+b)/2,Math.min(9,1000*(h-5)/plot_tex.symbols[plot_key(key)].bounds[2]),true);
      } else {
        const title=line?'Integrated intensity':'Energy ('+Units.energy+')';
        g.text(title,x+8,(t+b)/2,Math.min(8.5,(h-5)/width(title,1)),.5,true);
      }
    }
    // Keep actual zero modes visible on the frame, up to its outer edge.
    g.box(l,t,r,b);
    g.clip(l,t-.275,r-l,b-t+.55);
    if (line) curve(g,data.x,Y,X,i=>view.values[i],{ink:'#b62321',weight:.85});
    else if (view.kind==='path') overlays(g,view,opts,X,Y,t,b);
    g.end();
    // Point to this panel's sampled Q without obscuring the spectrum.
    // At a break keep the whole marker on the selected side of the join.
    if (opts.part==='both'&&view.cut&&!view.cut.radial) {
      const i=view.cut.index,at=X(data.x[i]),centre=at+3*PlotStyle.cut_side(data.x,i);
      g.path([[at,t-.6],[centre-3,t-5.1],[centre+3,t-5.1]],'#b62321',0,[],true);
    }
    return t;
  }
  function cut_caption(g,s,left,right,y) {
    if (!s.symbol) {
      g.text(s.label,right,y,Math.min(8,(right-left)/(width(s.label,1)+2)),1);
      return;
    }
    // The STIX outline bounds are relative to the math baseline in 1000ths
    // of an em. Page.math centres them, while Page.text returns its baseline.
    function metrics(key) {
      const [,top,w,h]=plot_symbol(plot_key(key)).bounds;
      return {key,w:w/1000,centre:(top+h/2)/1000};
    }
    const symbol=metrics(s.symbol),unit=s.inverse?metrics('inverse'):null;
    // The selectable text starts with "= ". Use the same space before "=".
    const space=width(' ',1),suffix=unit?width('\u2006',1)+unit.w:0;
    const size=Math.min(8,(right-left)/(symbol.w+space+width(s.label,1)+suffix));
    const text=g.text(s.label,right-suffix*size,y,size,1);
    function draw(part,end) {
      g.math(part.key,end-part.w*size/2,text.y+part.centre*size,size);
    }
    draw(symbol,text.x-space*size);
    if (unit) draw(unit,right);
  }
  function cut_plot(g,view,opts,box) {
    const {x,y,h}=box;
    const s=view.cut,{first,end,data,columns,axis,lo,hi,index,limits:[min,max]}=s;
    const xf=s.radial?Units.q:Units.e,yf=s.radial?1:Units.response(view.data.plan);
    const scale=cut_axis(s.limits,s.log,s.signed),count=along(h-45,19);
    const yt=s.log?scale.log_ticks(yf,count):ticks(min*yf,max*yf,count,true);
    const [l,r]=extent(box,Math.max(32,22+max_text(yt,8)),17),t=y+15,b=y+h-28;
    if(r-l<30||b-t<20) throw Error('Increase the size for the cut.');
    const X=span(lo,hi,l,r),Y=v=>b-(b-t)*scale.position(v);
    const value=k=>data[k*columns+(columns===1?0:index)];
    if (!s.radial) {
      hatch(g,l,t,Math.min(r,X(view.data.plan.lo))-l,b-t);
      const start=Math.max(l,X(view.data.plan.hi));
      hatch(g,start,t,r-start,b-t);
    }
    for(const v of yt) g.line(l,Y(v/yf),r,Y(v/yf),'#e1e1e1');
    g.clip(l,t,r-l,b-t);
    if (view.kind==='path') overlays(g,view,opts,X,Y,t,b,true);
    curve(g,axis,Y,X,value,{ink:'#b62321',weight:.85},first,end);
    g.end();g.box(l,t,r,b);
    horizontal(g,v=>X(v/xf),b,ticks(lo*xf,hi*xf,along(r-l,30)));
    vertical(g,v=>Y(v/yf),l,yt,box.skipY);
    const label=s.radial?'Integrated intensity':'Intensity';
    if (!box.skipY) g.text(label,x+8,(t+b)/2,Math.min(8.5,(h-5)/width(label,1)),.5,true);
    cut_caption(g,s,l,r,t-7);
    if (s.radial) g.math('powder',(l+r)/2,b+20,9);
    else g.text('Energy ('+Units.energy+')',(l+r)/2,b+19,8.5);
    // As in the viewer, indicate where a cut exceeds the current limits.
    for(const sign of [1,-1]) {
      if (sign<0&&scale.positive) continue;
      let best=sign>0?max:-min,at;
      for(let k=first;k<end;k++) {
        if(axis[k]>=lo&&axis[k]<=hi&&sign*value(k)>best) {at=X(axis[k]);best=sign*value(k);}
      }
      if(at!=null) {
        const Y=sign>0?t:b;
        g.path([[at,Y-3*sign],[at-2.7,Y+1.5*sign],[at+2.7,Y+1.5*sign]],'#ac2221',0,[],true);
      }
    }
    return t;
  }
  function build(views,opts) {
    const {w,h,pw,ph,gap,side,share}=layout(views,opts);
    const page=new FigureFile.Page(w,h),pair=views.length===2;
    const height=ph-(pair?12:0);
    if(pw<120||height<(opts.part==='both'?160:80))
      throw Error('Increase the dimensions to fit the labels in each plot.');
    const [a,b]=views.map(v=>v.cut);
    const sameCut=side&&a&&b&&a.radial===b.radial&&a.log===b.log&&a.signed===b.signed&&
      a.limits.every((v,i)=>v===b.limits[i]);
    views.forEach((view,i)=>{
      const x=i&&side?pw+18:0,y=i&&!side?ph+gap:0;
      const box={x,y:y+(pair?12:0),w:pw,h:height,second:i===1};
      const split=opts.part==='both'?height*.59:0;
      let top;
      if(opts.part!=='cut') top=main_plot(page,view,opts,{...box,h:split||height,share,
        skipBar:share?.bar&&!i,skipY:share?.axis&&i===1});
      if(opts.part!=='plot') {
        const cutTop=cut_plot(page,view,opts,{...box,y:box.y+split,h:height-split,
          share:{axis:sameCut},skipY:sameCut&&i===1});
        top??=cutTop;
      }
      if(pair) page.text('('+view.letter.toLowerCase()+')',x+5,top-12,9,0);
    });
    return page;
  }
  return {snapshot,layout,build};
})();
