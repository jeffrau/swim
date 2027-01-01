"use strict";
// Shared geometry and stroke conventions for the Results canvases and print.
const PlotStyle=(()=>{
  const close=(a,b)=>Math.abs(a-b)<=1e-11*Math.max(1,Math.abs(a),Math.abs(b));
  function comparison(a,b) {
    const same_units=scale_units(a.plan)===scale_units(b.plan);
    const both_forms=same_units&&a.plan.observable==='first_moment'&&!!a.plan.symmetrized!==!!b.plan.symmetrized;
    if (line_result(a.plan)) return {axis:same_units,bar:false,both_forms};
    // Matching keys use one set of limits, palette and scale in Results.
    const bar=same_units&&scale_key(a)===scale_key(b);
    if (a.plan.kind!=='plane') return {axis:true,bar};
    const axes=d=>Plane.axes(d.model,d.plan.plane,plane_view);
    const u=axes(a),v=axes(b);
    // A different plane aspect changes the on-page height, even if the
    // displayed vertical coordinate has the same name and endpoints.
    const bounds=p=>[0,1].map(i=>p.corners.map(q=>q[i])).map(x=>[Math.min(...x),Math.max(...x)]);
    const [[x0,x1],[y0,y1]]=bounds(u),[[s0,s1],[t0,t1]]=bounds(v);
    return {bar,both_forms:bar&&both_forms,axis:bar&&u.labels[1]===v.labels[1]&&close(u.aspect,v.aspect)&&close(y0,t0)&&close(y1,t1)&&close(x1-x0,s1-s0)};
  }
  // Map one sample to RGB. Interpolation here is only within the palette.
  function colour(rgb,i,stops,value,stride=3) {
    // A masked Sunny pixel must be distinguishable from zero intensity.
    if (Number.isNaN(value)) {
      rgb.fill(185,stride*i,stride*i+3);
      if (stride===4) rgb[stride*i+3]=255;
      return;
    }
    const s=(value||0)*(stops.length-1),k=Math.min(stops.length-2,Math.floor(s)),f=s-k;
    const a=stops[k],b=stops[k+1],offset=stride*i;
    for (let c=0;c<3;c++) rgb[offset+c]=Math.round(a[c]+(b[c]-a[c])*f);
    if (stride===4) rgb[offset+3]=255;
  }
  // Screen, preview, PDF and PNG use the same constant-intensity cells.
  // At a path break the adjacent endpoints have equal distances. Each
  // owns the half-cell on its own side of the break.
  function spectrum({x,plan:p},values,scale,palette,lo,hi,w,h,rgb,stride=3) {
    const edges=distance_edges(x),columns=new Uint32Array(w);
    for (let i=0,k=0;i<w;i++) {
      const distance=x[0]+(i+.5)*(x.at(-1)-x[0])/w;
      while (k+1<x.length&&distance>=edges[k+1]) k++;
      columns[i]=k;
    }
    const bin=p.nw/(p.hi-p.lo);
    let previous=-1;
    for (let j=0;j<h;j++) {
      const e=hi-(j+.5)*(hi-lo)/h;
      const row=Math.min(p.nw-1,Math.max(0,Math.floor((e-p.lo)*bin)));
      if (row===previous) {
        rgb.copyWithin(stride*j*w,stride*(j-1)*w,stride*j*w);
        continue;
      }
      previous=row;
      for (let i=0;i<w;i++)
        colour(rgb,j*w+i,palette,scale.position(values[row*x.length+columns[i]]),stride);
    }
  }
  // Estimate which background occupies most of the visible map. Sample
  // uniformly in plotted distance and height, including signed/log scales.
  function ink(data,values,scale,limits,stops) {
    const {x,plan:p}=data,edges=distance_edges(x);
    // Ignore the uncalculated hatched area when the continuum extends
    // beyond the sampled energy window.
    const lo=Math.max(limits[0],p.lo),hi=Math.min(limits[1],p.hi);
    if (hi<=lo) return '#111111';
    const nx=Math.min(x.length,128),ny=Math.min(p.nw,128);
    const lum=c=>.2126*c[0]+.7152*c[1]+.0722*c[2];
    let light=0;
    for (let i=0,k=0;i<nx;i++) {
      const q=x[0]+(x.at(-1)-x[0])*(i+.5)/nx;
      while(k+1<x.length&&q>=edges[k+1]) k++;
      for(let j=0;j<ny;j++) {
        const e=lo+(hi-lo)*(j+.5)/ny;
        const r=Math.floor(p.nw*(e-p.lo)/(p.hi-p.lo));
        if (r<0||r>=p.nw) {light++;continue;}
        const s=scale.position(values[r*x.length+k])*(stops.length-1);
        if (Number.isNaN(s)) {light++;continue;}
        const m=Math.min(stops.length-2,Math.floor(s)),f=s-m;
        if ((1-f)*lum(stops[m])+f*lum(stops[m+1])>=120) light++;
      }
    }
    return light*2>=nx*ny?'#111111':'#ffffff';
  }
  // Centre an ink mark on every extremum and each end of a continuous
  // segment. Fit a whole number of periods using arc length in output units.
  function trace(points,pattern,stroke) {
    if (points.length<2) return;
    if (!pattern.length) return stroke(points,[],0);
    const period=pattern.reduce((s,v)=>s+v,0);
    let start=0,length=0;
    for (let i=1;i<points.length;i++) {
      const [x,y]=points[i],prev=points[i-1];
      length+=Math.hypot(x-prev[0],y-prev[1]);
      const dy=y-prev[1],next=points[i+1];
      if (next&&Math.sign(dy)===Math.sign(next[1]-y)) continue;
      const n=Math.round(length/period),adjust=n?length/(n*period):0;
      const dash=n?pattern.map(v=>v*adjust):[];
      stroke(points.slice(start,i+1),dash,(dash[0]||0)/2);
      start=i;length=0;
    }
  }
  function bands(data,options,index,X,Y,unit,stroke,cut) {
    const dashed=[3.1,2.3];
    function rows(bands,pattern,thickness) {
      if (!bands) return;
      const dash=pattern.map(v=>unit*v);
      for (const row of bands) {
        const emit=(pts,d,phase)=>stroke(pts,d,phase,unit*thickness);
        if (cut) {
          if (Number.isFinite(row[index])) trace([[X(row[index]),cut[0]],[X(row[index]),cut[1]]],dash,emit);
          continue;
        }
        let points=[];
        for (let i=0;i<row.length;i++) {
          if (!Number.isFinite(row[i])||data.x[i]===data.x[i-1]) {
            trace(points,dash,emit);points=[];
          }
          if (Number.isFinite(row[i])) points.push([X(data.x[i]),Y(row[i])]);
        }
        trace(points,dash,emit);
      }
    }
    if (options.continuum&&options.onsets) rows(data.onsets,[1.5,2],.4);
    // Reduce the weight only when both sets are present in this panel.
    const both=options.linear&&options.overlay&&data.linear_modes?.length&&data.modes?.length;
    if (options.linear) rows(data.linear_modes,[],both ? .44 : .56);
    if (options.overlay) rows(data.modes,data.plan.self_consistent?dashed:[],both ? .48 : .56);
  }
  // A path break has two different samples at the same distance.
  function cut_side(x,i) {
    return x[i]===x[i+1]?-1:x[i]===x[i-1]?1:0;
  }
  // The continuum is the envelope of the two-particle energies, including
  // any inner gaps. Close each segment separately, even for adjacent Qs
  // at exactly the same plotted distance on either side of a break.
  function continuum(data,index,X,Y,ink,cut,paint) {
    if (!data.edges) return;
    const [lower,upper]=data.edges,light=ink==='#ffffff'&&!cut;
    function shade(pts,edges) {
      // Stroke only the physical upper and lower thresholds. The ends of
      // each polygon, the hatch boundary and the frame are not thresholds.
      const outline={edges,weight:.38,alpha:.62};
      function layer(pale,clip) {
        paint(pts,pale?'#ffffff':'#222222',pale ? .11 : .09,clip,outline);
      }
      if (!light) return layer(false);
      // The hatched area outside the sampled energy range is always light.
      const first=Y(data.plan.hi),last=Y(data.plan.lo);
      let top=Infinity,bottom=-Infinity;
      for (const [,y] of pts) {top=Math.min(top,y);bottom=Math.max(bottom,y);}
      if (top>=first&&bottom<=last) return layer(true);
      const left=pts[0][0],width=pts[pts.length/2-1][0]-left;
      function strip(a,b,pale) {
        if (b>a) layer(pale,[left,a,width,b-a]);
      }
      // Leave room for the stroke where it turns at an extremum.
      top-=1;bottom+=1;
      strip(top,Math.min(first,bottom),false);
      strip(Math.max(first,top),Math.min(last,bottom),true);
      strip(Math.max(last,top),bottom,false);
    }
    const valid=i=>Number.isFinite(lower[i])&&Number.isFinite(upper[i]);
    if (cut) {
      if (!valid(index)) return;
      const a=X(lower[index]),b=X(upper[index]),[t,h]=cut;
      const left=[[a,t],[a,h]],right=[[b,t],[b,h]];
      shade([left[0],right[0],right[1],left[1]],[left,right]);
      return;
    }
    let top=[],bottom=[];
    function close() {
      if (top.length>=2) shade(top.concat(bottom.reverse()),[top,bottom]);
      top=[];bottom=[];
    }
    for(let i=0;i<data.x.length;i++) {
      if (!valid(i)||data.x[i]===data.x[i-1]) close();
      if (valid(i)) {
        const x=X(data.x[i]);
        top.push([x,Y(upper[i])]);bottom.push([x,Y(lower[i])]);
      }
    }
    close();
  }
  function canvas(ctx,data,options,index,X,Y,colour,cut) {
    ctx.save();ctx.lineJoin=ctx.lineCap='round';
    if (options.continuum) continuum(data,index,X,Y,colour,cut,(pts,ink,alpha,clip,outline)=>{
      ctx.save();
      if (clip) {ctx.beginPath();ctx.rect(...clip);ctx.clip();}
      ctx.globalAlpha=alpha;ctx.fillStyle=ink;ctx.beginPath();
      for(const [x,y] of pts) ctx.lineTo(x,y);
      ctx.fill();
      ctx.globalAlpha=outline.alpha;ctx.strokeStyle=ink;ctx.lineWidth=2*outline.weight;
      ctx.setLineDash([]);ctx.beginPath();
      for (const edge of outline.edges) {
        ctx.moveTo(...edge[0]);
        for(let i=1;i<edge.length;i++) ctx.lineTo(...edge[i]);
      }
      ctx.stroke();ctx.restore();
    });
    bands(data,options,index,X,Y,2,(points,dash,phase,weight)=>{
      ctx.setLineDash(dash);ctx.lineDashOffset=phase;
      ctx.beginPath();
      for(const [x,y] of points) ctx.lineTo(x,y);
      if (!cut) {
        ctx.lineWidth=weight+.56;ctx.strokeStyle=colour==='#ffffff'?'#0009':'#fffc';ctx.stroke();
      }
      ctx.lineWidth=weight;ctx.strokeStyle=colour;ctx.stroke();
    },cut);
    ctx.restore();
  }
  return {comparison,colour,spectrum,ink,bands,cut_side,continuum,canvas};
})();
