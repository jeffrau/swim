"use strict";
// Share the plot canvas with Results. Hit testing includes both dots and
// labels. The waypoint buttons in the editor provide keyboard equivalents.
const ZoneView=(()=>{
  let yaw=.51,pitch=.43,zoom=1,hits=[],drag=null,hover=null;
  function reset() {yaw=.51;pitch=.43;zoom=1;hover=null;drag=null;}
  const active=()=>workspace==='calculation' && plan.kind==='path' && !running;
  function draw({ctx,w,h,label,line,marker},zone) {
    hits=[];
    const cell=Model.reduced_cell(model.cell),dim=cell.dimension;
    const right=dim===3?[Math.sin(yaw),Math.cos(yaw),0]:model.cell.open?Model.unit(cell.vectors[0]):[1,0,0];
    const eye=dim===3?[Math.cos(yaw)*Math.cos(pitch),-Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch)]:
      dim===2?zone.faces[0].normal:Model.unit(Model.cross(right,cell.vectors[1]));
    const up=Model.cross(eye,right);
    const nodes=plan.path.map(row=>({row,q:reciprocalPoint(model,row.slice(1))}));
    const extent=nodes.reduce((r,p)=>Math.max(r,norm(p.q)),Math.max(...zone.vertices.map(norm)));
    const scale=zoom*.46*(dim===1?w:Math.min(w,h-35))/extent;
    const point=v=>[w/2+scale*dot(v,right),h/2-10-scale*dot(v,up)];
    const ink='#272727',red='#c42b2b';
    if (dim===1) {
      line(...zone.vertices.map(point),'#787878',2);
      for (const v of zone.vertices) {
        const [x,y]=point(v);line([x,y-18],[x,y+18],'#787878',2);
      }
    }
    const faces=zone.faces.map(f=>({...f,depth:dot(f.normal,eye)})).sort((a,b)=>a.depth-b.depth);
    for (const {points,depth} of faces) {
      ctx.beginPath();points.forEach(q=>ctx.lineTo(...point(q)));ctx.closePath();
      if (depth>=0) {
        ctx.fillStyle='rgba(88,88,88,'+(.046+.092*(1-depth))+')';ctx.fill();
      }
      ctx.lineWidth=depth<0?1.15:1.55;
      ctx.setLineDash(depth<0?[5,5]:[]);
      ctx.strokeStyle=depth<0?'#c2c2c2':'#787878';ctx.stroke();
    }
    ctx.setLineDash([]);
    const projected=nodes.map(p=>point(p.q));
    projected.slice(1).forEach((v,i)=>{
      const u=projected[i],d=sub(v,u),l=norm(d);
      line(u,v,ink,2.6);
      if (l>54) {
        const mid=add(u,mul(d,.5)),perp=mul([-d[1],d[0]],4/l);
        for (const sign of [-1,1]) line(add(mid,mul(d,4/l)),add(sub(mid,mul(d,4/l)),mul(perp,sign)),ink,2);
      }
    });
    try {
      const layout=path_layout(model,plan);
      if (layout.count<=600) for (const v of pathSamples(model,plan,layout).points)
        marker(point(reciprocalPoint(model,Model.grid_rlu(v,plan.L))),2.8,ink);
    } catch { /* Incomplete paths are editable. */ }
    const markers=zone.points.slice();
    for (const node of nodes) if (!markers.some(p=>norm(sub(node.q,p.q))<extent*1e-8)) markers.push(node);
    const locations=markers.map(p=>point(p.q));
    for (const [i,{row,q}] of markers.entries()) {
      const pos=locations[i],selected=nodes.some(p=>norm(sub(p.q,q))<extent*1e-8);
      const color=selected?red:ink;
      const [x,y]=pos;
      const name=row[0]||'Q';
      ctx.font='18px STIX, serif';
      const size=Math.max(10,ctx.measureText(name).width/2+3);
      const dirs=[[0,-1],[1,0],[-1,0],[0,1],[1,-1],[-1,-1],[1,1],[-1,1]];
      const candidates=dirs.map(([a,b])=>[x+a*(size+10),y+b*20]);
      const [tx,ty]=candidates.find(([a,b])=>a>=size && a<=w-size && b>=12 && b<h-30 &&
        !locations.some(([u,v])=>Math.abs(a-u)<size+8 && Math.abs(b-v)<18) &&
        !hits.some(t=>Math.abs(a-t.tx)<size+t.size && Math.abs(b-t.ty)<21))||candidates[0];
      const hot=hover===i;
      if (hot) marker(pos,12,'#b7202022');
      marker(pos,7,'white');marker(pos,hot?6:5,color);
      ctx.fillStyle='rgba(255,255,255,.9)';ctx.fillRect(tx-size,ty-10,size*2,20);
      if (!draw_tex(ctx,'point:'+name,tx,ty,18,hot?color:'#232323')) label(name,tx,ty,18,hot?color:'#232323');
      hits.push({x,y,tx,ty,size,row});
    }
    label('Click a point to append'+(dim===3?'   ·   Drag to rotate':'')+'   ·   Scroll to zoom',w/2,h-15,w<430?12:14,'#606060');
  }
  function bind(canvas,redraw,append) {
    function target(e) {
      const x=e.offsetX,y=e.offsetY;
      let nearest=null,distance=13;
      hits.forEach((p,i)=>{
        const d=Math.hypot(x-p.x,y-p.y);
        if (d<distance) {distance=d;nearest=i;}
      });
      if (nearest!=null) return nearest;
      const label=hits.findIndex(p=>Math.abs(x-p.tx)<=p.size && Math.abs(y-p.ty)<=11);
      return label<0?null:label;
    }
    function highlight(i) {
      const hit=hits[i];
      canvas.style.cursor=hit?'pointer':Model.periodic_axes(model.cell).length===3?'grab':'default';
      if (i!==hover) {hover=i;redraw();}
      if (hit) $('readout').textContent=hit.row[0]+'   '+coord(hit.row.slice(1));
    }
    canvas.addEventListener('pointerdown',e=>{
      if (!active()||e.button!==0) return;
      canvas.setPointerCapture(e.pointerId);
      drag={x:e.clientX,y:e.clientY,yaw,pitch,row:hits[target(e)]?.row};
    });
    canvas.addEventListener('pointermove',e=>{
      if (!active()) return;
      if (!drag) return highlight(target(e));
      const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
      if (Math.hypot(dx,dy)<4 && !drag.moved) return;
      drag.moved=true;
      if (Model.periodic_axes(model.cell).length!==3) return;
      canvas.style.cursor='grabbing';hover=null;
      yaw=drag.yaw+dx*.008;pitch=Math.max(-1.55,Math.min(1.55,drag.pitch+dy*.008));
      redraw();
    });
    canvas.addEventListener('pointerup',e=>{
      const state=drag;drag=null;
      if (!active() || !state) return;
      if (!state.moved && state.row) {
        try {append(state.row);} catch (error) {message(error);}
      }
      highlight(target(e));
    });
    canvas.addEventListener('pointercancel',()=>{drag=null;});
    canvas.addEventListener('pointerleave',()=>{if (active()&&!drag) highlight(null);});
    canvas.addEventListener('wheel',e=>{
      if (!active()) return;
      e.preventDefault();hover=null;
      zoom=Math.min(5,Math.max(.35,zoom*Math.exp(-e.deltaY*.001)));
      redraw();
    },{passive:false});
  }
  return {draw,bind,reset};
})();
