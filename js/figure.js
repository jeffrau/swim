"use strict";
// Print geometry is independent of CSS, screen resolution and the Results
// cursor. Take the viewed component and scales from the existing plot.
const PlotFigure=(()=>{
  const width=FigureFile.text_width;
  const fmt=v=>String(Number(v.toPrecision(4))).replace('e+','e');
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
    view.palette=Array.from({length:256},(_,i)=>colorAt(i/255,signed));
    if (p.kind==='plane') {
      const {corners,labels}=Plane.axes(m,p.plane,plane_view);
      const [x0,y0]=[0,1].map(i=>Math.min(...corners.map(q=>q[i])));
      const [x1,y1]=[0,1].map(i=>Math.max(...corners.map(q=>q[i])));
      view.map={corners,labels,x0,y0,x1,y1,lookup:Plane.pixel_lookup(m,p.plane)};
    } else {
      view.limits=energy_limits.slice();
      view.edges=distance_edges(x);
      view.cut=cut.snapshot();
      if (p.kind==='path') {
        const frame=result_frame(data);
        const q=frame.show(Model.grid_rlu(data.points[cut.index],p.L));
        view.cut.symbol='Q';
        view.cut.label='= ('+frame.axes.map(i=>fmt(q[i])).join(', ')+')';
        view.cut.inverse=frame.basis==='cartesian';
        if (!view.cut.inverse) view.cut.label+=' '+frame.label.toLowerCase()+' r.l.u.';
      } else if (view.cut.radial) {
        view.cut.label=view.limits.map(fmt).join(' – ')+' meV';
      } else {
        view.cut.symbol='radial';view.cut.inverse=true;
        view.cut.label='= '+fmt(x[cut.index]);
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
    if (views[0].map) {
      ph=Math.max(...views.map(({map:m})=>Math.max(136,44+(pw-36-(options.bar?38:10))*(m.y1-m.y0)/(m.x1-m.x0))));
    }
    if (pair) ph+=18;
    const rows=pair&&!side?2:1,gap=rows===2?9:0;
    const height=options.height??Math.ceil((rows*ph+gap)*1000/72)/1000;
    const h=height*72;
    return {side,pw,w,h,ph:(h-gap)/rows,gap,height};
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
  function vertical(g,Y,x,marks) {
    for (const v of marks) {
      const y=Y(v);
      g.line(x-2.5,y,x,y);g.text(fmt(v),x-4.5,y,8,1);
    }
  }
  function bar_marks(view,h) {
    const n=h<85?2:4;
    return Array.from({length:n+1},(_,i)=>view.scale.tick(i/n));
  }
  function bar(g,view,x,t,b,marks) {
    const w=5.5;
    g.image([x,t],[w,0],[0,b-t],view.palette,()=>({
      w:1,h:256,indices:Uint8Array.from({length:256},(_,i)=>255-i)
    }));
    g.box(x,t,x+w,b);
    g.math(is_static(view.data.plan)?view.data.plan.observable:'I',x+w/2,t-7,8);
    marks.forEach((v,i)=>{
      const y=b-i*(b-t)/(marks.length-1);
      g.line(x+w,y,x+w+2.5,y);g.text(fmt(v),x+w+4,y,7.5,0);
    });
  }
  function plane_axis(g,label,x,y,space,rotate=false) {
    const key=label.split(' ')[0];
    if (key!=='Q') return g.math(key,x,y,9,rotate);
    const text=label.slice('Q · '.length,-' (Å⁻¹)'.length);
    const half=width(text,8)/2,scale=Math.min(1,space/(2*half+42));
    const shift=v=>rotate?[x,y-scale*v]:[x+scale*v,y];
    g.math('dot',...shift(-half-11),9*scale,rotate);
    g.text(text,...shift(-4),8*scale,.5,rotate);
    g.math('inverse',...shift(half+8),9*scale,rotate);
  }
  function plane(g,view,opts,{x,y,w,h}) {
    const {x0,x1,y0,y1,corners,labels,lookup}=view.map;
    const n=view.data.plan.plane.n;
    const marks=bar_marks(view,h-44);
    const xt=ticks(x0,x1,along(w-68,38)),yt=ticks(y0,y1,along(h-44,22));
    const pad=Math.max(32,max_text(yt,8)+21);
    const room=w-pad-Math.max(max_text(xt,8)/2+4,opts.bar?23+max_text(marks,7.5):10);
    const factor=Math.min(room/(x1-x0),(h-44)/(y1-y0));
    if (!(factor>0)) throw Error('Increase the figure size to fit the plane axes.');
    const W=factor*(x1-x0),H=factor*(y1-y0);
    const left=x+pad+(room-W)/2,top=y+14+(h-44-H)/2,right=left+W,bottom=top+H;
    const X=span(x0,x1,left,right),Y=span(y0,y1,bottom,top);
    const points=corners.map(([a,b])=>[X(a),Y(b)]),[o,u,,v]=points;
    // Use the same nearest-cell metric as the live affine plane. Preserve
    // half-width cells at both boundaries, including on very small grids.
    g.image(o,[u[0]-o[0],u[1]-o[1]],[v[0]-o[0],v[1]-o[1]],view.palette,(w,h)=>{
      if (!lookup) {w=Math.min(w,2*(n-1));h=Math.min(h,2*(n-1));}
      const indices=new Uint8Array(w*h),dx=(n-1)/w,dy=(n-1)/h;
      const colours=Uint8Array.from(view.values,z=>255*view.scale.position(z)+.5);
      for (let j=0,k=0;j<h;j++) {
        const b=(j+.5)*dy;
        for(let i=0;i<w;i++) {
          const a=(i+.5)*dx;
          indices[k++]=colours[lookup?lookup(a,b):Math.round(b)*n+Math.round(a)];
        }
      }
      return {w,h,indices};
    });
    g.path([...points,o]);
    g.line(left,top,left,bottom);g.line(left,bottom,right,bottom);
    horizontal(g,X,bottom,xt);vertical(g,Y,left,yt);
    plane_axis(g,labels[0],(left+right)/2,bottom+21,w-Math.abs(pad-(w-room-pad))-5);
    plane_axis(g,labels[1],left-pad+8,(top+bottom)/2,h-22,true);
    if (opts.bar) bar(g,view,right+8,top,bottom,marks);
  }
  function hatch(g,x,y,w,h) {
    if (w<=0||h<=0) return;
    g.clip(x,y,w,h);
    for(let i=-h;i<w;i+=5) g.line(x+i,y+h,x+i+h,y,'#d3d3d3',.5);
    g.end();
  }
  // Sample the stored columns at their true distance midpoints. The two
  // columns at a path break meet at the break, with no interpolated leg.
  function spectrum(g,view,X,Y,l,t,r,b) {
    const {data:{x,plan:p},edges,values,limits:[lo,hi],palette,scale}=view;
    const top=Math.max(t,Math.min(b,Y(p.hi))),bottom=Math.min(b,Math.max(t,Y(p.lo)));
    hatch(g,l,t,r-l,top-t);hatch(g,l,bottom,r-l,b-bottom);
    if (top>=bottom) return;
    const e0=Math.max(lo,p.lo),e1=Math.min(hi,p.hi);
    g.image([l,top],[r-l,0],[0,bottom-top],palette,(w,h)=>{
      const indices=new Uint8Array(w*h),columns=new Uint32Array(w);
      for (let k=0,i=0;i<w;i++) {
        const pos=l+(i+.5)*(r-l)/w;
        while(k+1<x.length&&pos>=X(edges[k+1])) k++;
        columns[i]=k;
      }
      const bin=p.nw/(p.hi-p.lo);
      let last=-1;
      for(let j=0;j<h;j++) {
        const e=e1-(j+.5)*(e1-e0)/h;
        const row=Math.max(0,Math.min(p.nw-1,Math.floor((e-p.lo)*bin)))*x.length;
        if (last===row) indices.copyWithin(j*w,(j-1)*w,j*w);
        else {
          for(let i=0;i<w;i++) indices[j*w+i]=Math.round(255*scale.position(values[row+columns[i]]));
          last=row;
        }
      }
      return {w,h,indices};
    });
  }
  // Split at discontinuities and non-finite branches. Clamp only with a
  // drawing clip, retaining the true intersection of a line with each edge.
  function curve(g,x,Y,X,at,style,first=0,end=x.length) {
    let points=[];
    function flush() {
      if (points.length>1) {
        const {dash,ink,weight,halo}=style;
        if (halo) g.path(points,'#ffffff',weight+.8,dash);
        g.path(points,ink,weight,dash);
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
    const {data,cut:{index}}=view;
    function bands(rows,ink,dash=[],weight=.6) {
      for(const row of rows||[]) {
        if (!cut) curve(g,data.x,Y,X,i=>row[i],{ink,dash,weight,halo:true});
        else if (Number.isFinite(row[index])) {
          const x=X(row[index]);g.line(x,t,x,b,ink,weight,dash);
        }
      }
    }
    if (opts.onsets&&opts.continuum) bands(data.onsets,'#666666',[1,2],.5);
    if (opts.linear) bands(data.linear_modes,'#1958ad');
    if (opts.overlay) bands(data.modes,'#191919',[2.8,2]);
    if (opts.continuum) bands(data.edges,'#202020',[],.75);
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
    const count=along(h-40,20),marks=ticks(lo,hi,count,!line);
    const colour=showBar?bar_marks(view,h-40):[];
    const pad=Math.max(32,22+max_text(marks,8));
    const l=x+pad,r=x+w-(showBar?22+max_text(colour,7.5):17);
    const t=y+(showBar?14:9),b=y+h-(data.ticks?25:29);
    const X=span(data.x[0],data.x.at(-1),l,r),Y=span(lo,hi,b,t);
    if (r-l<30||b-t<20) throw Error('Increase the dimensions to fit the axis labels.');
    if (line) {
      for(const v of marks) g.line(l,Y(v),r,Y(v),v===0?'#999999':'#e3e3e3');
    } else {
      spectrum(g,view,X,Y,l,t,r,b);
      if (showBar) bar(g,view,r+8,t,b,colour);
    }
    if (data.ticks) waypoints(g,data.ticks,X,t,b,box);
    else {
      horizontal(g,X,b,ticks(data.x[0],data.x.at(-1),along(r-l,32)));
      g.math('powder',(l+r)/2,b+21,9);
    }
    vertical(g,Y,l,marks);
    const title=line?line_label(data.plan):'Energy (meV)';
    g.text(title,x+8,(t+b)/2,Math.min(8.5,(h-5)/width(title,1)),.5,true);
    g.clip(l,t,r-l,b-t);
    if (line) curve(g,data.x,Y,X,i=>view.values[i],{ink:'#b62321',weight:.85});
    else if (view.kind==='path') overlays(g,view,opts,X,Y,t,b);
    g.end();g.box(l,t,r,b);
  }
  function cut_plot(g,view,opts,{x,y,w,h}) {
    const s=view.cut,{first,end,data,columns,axis,lo,hi,index,limits:[min,max]}=s;
    const yt=ticks(min,max,along(h-45,19),true);
    const l=x+Math.max(32,22+max_text(yt,8)),r=x+w-17,t=y+15,b=y+h-28;
    if(r-l<30||b-t<20) throw Error('Increase the size for the cut.');
    const X=span(lo,hi,l,r),Y=span(min,max,b,t);
    const value=k=>data[k*columns+(columns===1?0:index)];
    if (!s.radial) {
      hatch(g,l,t,Math.min(r,X(view.data.plan.lo))-l,b-t);
      const start=Math.max(l,X(view.data.plan.hi));
      hatch(g,start,t,r-start,b-t);
    }
    for(const v of yt) g.line(l,Y(v),r,Y(v),'#e1e1e1');
    g.clip(l,t,r-l,b-t);
    if (view.kind==='path') overlays(g,view,opts,X,Y,t,b,true);
    curve(g,axis,Y,X,value,{ink:'#b62321',weight:.85},first,end);
    g.end();g.box(l,t,r,b);
    horizontal(g,X,b,ticks(lo,hi,along(r-l,30)));
    vertical(g,Y,l,yt);
    const label=s.radial?'Integrated intensity':'Intensity';
    g.text(label,x+8,(t+b)/2,Math.min(8.5,(h-5)/width(label,1)),.5,true);
    const labelWidth=width(s.label,1),unit=s.inverse?2.3:0;
    const size=Math.min(8,(r-l)/(labelWidth+unit+2));
    if (s.symbol) g.math(s.symbol,r-(labelWidth+unit+.9)*size,t-7,size);
    g.text(s.label,r-unit*size,t-7,size,1);
    if (s.inverse) g.math('inverse',r-size,t-7,size);
    if (s.radial) g.math('powder',(l+r)/2,b+20,9);
    else g.text('Energy (meV)',(l+r)/2,b+19,8.5);
    // As in the viewer, indicate where a cut exceeds the current limits.
    for(const sign of [1,-1]) {
      let best=sign>0?max:-min,at;
      for(let k=first;k<end;k++) {
        if(axis[k]>=lo&&axis[k]<=hi&&sign*value(k)>best) {at=X(axis[k]);best=sign*value(k);}
      }
      if(at!=null) {
        const Y=sign>0?t:b;
        g.path([[at,Y-3*sign],[at-2.7,Y+1.5*sign],[at+2.7,Y+1.5*sign]],'#ac2221',0,[],true);
      }
    }
  }
  function build(views,opts) {
    const {w,h,pw,ph,gap,side}=layout(views,opts);
    const page=new FigureFile.Page(w,h),pair=views.length===2;
    const height=ph-(pair?12:0);
    if(pw<120||height<(opts.part==='both'?160:80))
      throw Error('Increase the dimensions to fit the labels in each plot.');
    views.forEach((view,i)=>{
      const x=i&&side?pw+18:0,y=i&&!side?ph+gap:0;
      if(pair) page.text('('+view.letter.toLowerCase()+')',x+5,y+7,9,0);
      const box={x,y:y+(pair?12:0),w:pw,h:height};
      if(opts.part!=='cut') main_plot(page,view,opts,opts.part==='both'?{...box,h:box.h*.59}:box);
      if(opts.part!=='plot') cut_plot(page,view,opts,opts.part==='both'?{...box,y:box.y+box.h*.59,h:box.h*.41}:box);
    });
    return page;
  }
  return {snapshot,layout,build};
})();
