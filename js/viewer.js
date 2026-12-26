"use strict";
// The stored links are directed representatives of undirected bonds. A
// boundary bond touches the home cell at each end in two different images.
function lattice_patch(model,repeat,preview,showBonds=true) {
  const {cartesian,add,mul}=typeof module!=='undefined'?require('./model.js'):Model;
  const {cell,sites,groups}=model;
  const nodes=[],rods=[],positions=new Map(),cells=[];
  const layer=t=>Math.max(...t.map(Math.abs));
  function node(i,t) {
    const id=[i,...t].join('/');
    if (positions.has(id)) return positions.get(id);
    const level=layer(t);
    const item={i,t,p:cartesian(cell,add(t,sites[i].position)),id,central:level===0,level};
    positions.set(id,item);
    nodes.push(item);
    return item;
  }
  const [u,v,w]=cell.vectors.map((_,i)=>i<cell.dimension?repeat:0);
  for (let x=-u;x<=u;x++) for (let y=-v;y<=v;y++) for (let z=-w;z<=w;z++) {
    const t=[x||0,y||0,z||0];
    cells.push(t);
    sites.forEach((_,i)=>node(i,t));
  }
  const visible=preview?[{links:preview}]:showBonds?groups:[];
  visible.forEach((g,index)=>{
    for(const link of g.links) {
      const connect=(t,end)=>rods.push({a:node(link.a,t),b:node(link.b,end),index,link});
      for(const t of cells) {
        const end=add(t,link.shift);
        if (!layer(t)||layer(end)<=repeat) connect(t,end);
      }
      // If -shift was in the box, its link to zero was already emitted.
      if (layer(link.shift)>repeat) connect(mul(link.shift,-1),[0,0,0]);
    }
  });
  return {nodes,rods};
}
const layer_fade=level=>level===0?0:1-.57*Math.pow(.64,level-1);
if(typeof module!=='undefined') module.exports={lattice_patch,layer_fade};

// Orthographic projection in model units. Keep the drawing and picking geometry together.
function latticeView(canvas, onPick, onHover) {
  const {norm,dot,unit,sub,add,mul,cartesian,distance,key}=Model;
  const solids=latticeSolids(canvas),overlay=document.getElementById('annotations'),ctx=overlay.getContext('2d');
  const origin_canvas=document.getElementById('origin'),draw_origin=Sublattices.common_origin(origin_canvas);
  const hit=solids.hit;
  const options={cell:true, spins:true, bonds:true, labels:true, sublattices:true, origin:true, repeat:0};
  let directions;
  let model, selection={}, yaw, elevation, zoom, pan, hover, queued=false;
  let fitScale, center, spacing, ratio, extentKey;
  const pointers=new Map();
  const project = v => {
    const [x,y,z]=v, a=x*Math.cos(yaw)+y*Math.sin(yaw), b=x*Math.sin(yaw)-y*Math.cos(yaw);
    return [a,b*Math.sin(elevation)-z*Math.cos(elevation),b*Math.cos(elevation)+z*Math.sin(elevation)];
  };
  function orient(axis='default') {
    if (axis==='default') {
      yaw=model.cell.dimension===3 ? 0.59 : model.cell.dimension===1 ? -0.09 : -.68;
      elevation=model.cell.dimension===3 ? 0.48 : 0.665;
    } else {
      const [x,y,z]=unit(model.cell.vectors[axis]);
      yaw=Math.hypot(x,y)<1e-8 ? 0 : Math.atan2(x,-y);
      elevation=Math.asin(z);
    }
    fit();
  }
  function fit() {
    pan=[0,0]; zoom=1; fitScale=null; request();
  }
  function request() {
    if (!queued) requestAnimationFrame(()=>{queued=false;draw();});
    queued=true;
  }
  function update(m, sel={}, reset=false) {
    if (!model || reset) {
      options.repeat=0;
      model=m;
      orient();
    }
    // Start dense cells with a manageable number of translated copies.
    if (m.sites.length!==model.sites.length || reset) {
      while (options.repeat && m.sites.length*(2*options.repeat+1)**m.cell.dimension>1200) options.repeat--;
    }
    model=m; selection=sel; hover=null;
    directions=Sublattices.classify(m.sites);
    origin_canvas.hidden=!options.spins||!options.origin||!directions.groups.length;
    Sublattices.legend(document.getElementById('directions'),directions.groups,options.spins&&options.sublattices,render);
    request();
  }

  function buildScene() {
    const {cell,sites,groups}=model;
    const corners=[],edges=[];
    for (let mask=0;mask<2**cell.dimension;mask++) {
      const t=cell.vectors.map((_,i)=>(mask>>i)&1);
      corners.push(cartesian(cell,t));
      for (let i=0;i<cell.dimension;i++) if (t[i]) edges.push([corners[mask-(1<<i)],corners[mask]]);
    }
    const {nodes,rods}=lattice_patch(model,options.repeat,selection.preview,options.bonds);
    spacing=Math.min(...cell.vectors.slice(0,cell.dimension).map(norm));
    for (const g of groups) for (const l of g.links) spacing=Math.min(spacing,distance(model,l));
    for (const s of sites) for (const r of sites) if (s!==r)
      spacing=Math.min(spacing,norm(cartesian(cell,sub(s.position,r.position))));
    // Avoid colliding heads on collinear nearest-neighbour bonds.
    const aligned=groups.some(g=>g.links.some(l=>{
      const delta=cartesian(cell,sub(add(sites[l.b].position,l.shift),sites[l.a].position));
      return norm(delta)<1.13*spacing && [l.a,l.b].some(i=>Math.abs(dot(unit(delta),unit(sites[i].order)))>.98);
    }));
    return {nodes,rods,corners,edges,halfLength:aligned ? .46 : .565};
  }
  function line(a,b,width,stroke,dash=[]) {
    ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);
    ctx.lineWidth=width;ctx.strokeStyle=stroke;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);
  }
  function circle(x,y,r,fill,stroke,width=1) {
    ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);
    if (fill) {ctx.fillStyle=fill;ctx.fill();}
    if (stroke) {ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke();}
  }
  function text(label,x,y,color,font) {
    ctx.font=font;ctx.textAlign='center';ctx.textBaseline='middle';ctx.lineJoin='round';
    ctx.lineWidth=4;ctx.strokeStyle='white';ctx.strokeText(label,x,y);ctx.fillStyle=color;ctx.fillText(label,x,y);
  }
  function draw() {
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if (!w||!h||!model) return;
    ratio=Math.max(1,window.devicePixelRatio||1);
    if (overlay.width!==Math.round(w*ratio) || overlay.height!==Math.round(h*ratio)) {
      overlay.width=Math.round(w*ratio);overlay.height=Math.round(h*ratio);fitScale=null;
    }
    ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,w,h);
    const {sites}=model;
    const {nodes,rods,corners,edges,halfLength}=buildScene();
    const extent=nodes.map(n=>n.id).join(';');
    if (extentKey!==extent) {extentKey=extent;fitScale=null;}
    if (!fitScale) {
      const bounds=nodes.map(n=>n.p);
      if (!sites.length || options.cell&&!options.repeat) bounds.push(...corners);
      if (options.spins) for (const n of nodes) {
        const half=mul(unit(sites[n.i].order),spacing*halfLength);
        bounds.push(add(n.p,half),sub(n.p,half));
      }
      const projected=bounds.map(project);
      const low=[Infinity,Infinity,Infinity],high=mul(low,-1);
      for (const p of projected) p.forEach((x,k)=>{low[k]=Math.min(x,low[k]);high[k]=Math.max(x,high[k]);});
      const mid=mul(add(low,high),.5);
      center=[[1,0,0],[0,1,0],[0,0,1]].map(v=>dot(mid,project(v)));
      fitScale=Math.min(.91*w/(high[0]-low[0]+.53*spacing),.88*h/(high[1]-low[1]+.53*spacing),Math.min(w,h)*.58/spacing);
    }
    const scale=fitScale*zoom, size=spacing*scale, r=size*.145;
    const screen=v=>add(mul(project(sub(v,center)),scale),[w/2+pan[0],h/2+pan[1],0]);
    solids.begin(w,h);
    if (options.cell || !sites.length) for (const [from,to] of edges) {
      const a=screen(from),delta=sub(screen(to),a);
      const count=Math.min(300,Math.max(1,Math.round(norm(delta)/9)));
      for (let i=0;i<count;i++)
        solids.cylinder(add(a,mul(delta,i/count)),add(a,mul(delta,(i+.57)/count)),.72,'#47596b',null);
    }
    for (const n of nodes) {
      n.at=screen(n.p);
      const s=sites[n.i];
      const chosen=selection.first?.id===n.id || n.central && (selection.site===n.i ||
        selection.orbit!=null && selection.orbit===s.orbit);
      const focus=chosen||hover?.n?.id===n.id;
      const target={n,fade:focus?0:layer_fade(n.level)};
      solids.atom(n.at,r,s.color,focus,target);
      if (options.spins) {
        const dir=project(unit(s.order));
        // The entire arrow is centred on the site. Each cap and the cone's
        // circular base participate in the same depth test as the bonds.
        const half=mul(dir,size*halfLength),join=add(n.at,mul(dir,size*halfLength*.61));
        const arrow=options.sublattices&&directions.groups.length>1?directions.by_site[n.i].color:'#395169';
        const spin={...target,spin:true};
        solids.cylinder(sub(n.at,half),join,size*.036,arrow,spin);
        solids.cylinder(join,add(n.at,half),size*.104,arrow,spin,true);
      }
    }
    if (options.bonds || selection.preview) for (const rod of rods) {
      const near=hover?.rod && hover.rod.a.id===rod.a.id && key(hover.rod.link)===key(rod.link);
      const active=selection.group===rod.index || selection.preview;
      const inspected=near || selection.inspected===key(rod.link) && (selection.origin?rod.a.id===selection.origin:rod.a.central);
      const radius=size*(inspected ? .052 : active ? .041 : .029);
      const fade=inspected?0:layer_fade(Math.min(rod.a.level,rod.b.level));
      solids.cylinder(rod.a.at,rod.b.at,radius,inspected?'#cc531d':active?'#d99b31':'#9aabbb',{rod,fade});
    }
    solids.present();
    draw_origin(directions.groups,project,options.sublattices&&directions.groups.length>1);
    if (options.labels) for (const n of nodes) if (n.central) {
      const dy=project(unit(sites[n.i].order))[1]<0 ? 1 : -1;
      text(sites[n.i].name,n.at[0]+r+9,n.at[1]+dy*r,'#16202b','bold italic '+(w<460?13:16)+'px STIX, serif');
    }
    if (!sites.length) text(model.symmetry?'Add a Wyckoff position':'Add a site to start the model',w/2,h/2,'#65676a','17px STIX, serif');
    if (w>270 && h>160) {
      const origin=[51,h-52,0];
      const axes=[[1,0,0],[0,1,0],[0,0,1]].map((v,i)=>({v:project(v),i})).sort((a,b)=>a.v[2]-b.v[2]);
      for (const {v,i} of axes) {
        const c=['#c44238','#318950','#246eb4'][i],end=add(origin,mul(v,30));
        line(origin,end,1.7,c);circle(end[0],end[1],2.5,c);
        let [x,y]=add(origin,mul(v,42));
        if (Math.abs(v[2])>.96) { x+=9; y-=9; }
        text('xyz'[i],x,y,c,'italic 15px STIX, serif');
      }
    }
  }
  function zoomAt(p,k) {
    const next=Math.max(.15,Math.min(18,k*zoom));
    pan=pan.map((v,i)=>v+(p[i]-[canvas.clientWidth,canvas.clientHeight][i]/2-v)*(1-next/zoom));
    zoom=next;request();
  }
  const pos=e=>{const rect=canvas.getBoundingClientRect();return [e.clientX-rect.left,e.clientY-rect.top,0];};
  let dragged=false,start;
  canvas.onpointerdown=e=>{
    if (e.button===2) return;
    canvas.setPointerCapture(e.pointerId);pointers.set(e.pointerId,pos(e));start=pos(e);
    dragged=pointers.size>1;hover=null;onHover();request();
  };
  canvas.onpointermove=e=>{
    const p=pos(e),prev=pointers.get(e.pointerId);
    if (!prev) {
      const next=hit(p);
      if (hover?.n?.id!==next?.n?.id || hover?.rod?.a.id!==next?.rod?.a.id ||
          hover?.rod?.link!==next?.rod?.link) request();
      hover=next;canvas.style.cursor=hover?'pointer':'grab';onHover(hover,p);return;
    }
    if (!dragged && norm(sub(start,p))<3) return;
    dragged=true;
    const delta=sub(p,prev);
    pointers.set(e.pointerId,p);
    if (pointers.size>1) {
      const other=[...pointers.values()].find(v=>v!==p);
      zoomAt(other,norm(sub(other,p))/(norm(sub(other,prev))||1));
    } else if (e.shiftKey || e.buttons!==1) pan=add(pan,delta);
    else {
      yaw+=delta[0]*.008;
      elevation=Math.max(-Math.PI/2,Math.min(Math.PI/2,elevation+delta[1]*.008));
    }
    request();
  };
  canvas.onpointerup=e=>{
    pointers.delete(e.pointerId);
    if (!dragged && e.button===0) onPick(hit(pos(e)));
  };
  canvas.onpointercancel=e=>pointers.delete(e.pointerId);
  canvas.onpointerleave=()=>{hover=null;onHover();request();};
  canvas.oncontextmenu=e=>{
    e.preventDefault();
    open_context(hit(pos(e)),e.clientX,e.clientY);
  };
  canvas.ondblclick=fit;
  canvas.addEventListener('wheel',e=>{
    e.preventDefault();zoomAt(pos(e),Math.exp(-Math.sign(e.deltaY)*Math.min(Math.abs(e.deltaY)*.002, .24)));
  },{passive:false});
  new ResizeObserver(request).observe(canvas);
  document.fonts.ready.then(request);
  function centre(p) {center=p;pan=[0,0];request();}
  return {update,fit,orient,request,options,centre};
}
