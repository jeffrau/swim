"use strict";
// Share the plot canvas with Results. Hit testing includes both dots and
// labels. The waypoint buttons in the editor provide keyboard equivalents.
const ZoneView=(()=>{
  const neighbours={2:true,3:false},pointers=new Map();
  const initial_yaw=.67,initial_pitch=.36;
  let yaw=initial_yaw,pitch=initial_pitch,zoom=1,pan=[0,0],hits=[],drag=null,hover=null;
  function fit() {
    zoom=1;pan=[0,0];hover=null;drag=null;pointers.clear();$('readout').textContent='';
  }
  function reset() {yaw=initial_yaw;pitch=initial_pitch;fit();}
  const active=()=>workspace==='calculation' && plan.kind==='path' && !running;
  function draw({ctx,w,h,label,line,marker},zone) {
    hits=[];
    const cell=Model.reduced_cell(model.cell),dim=cell.dimension;
    const right=dim===3?[Math.sin(yaw),Math.cos(yaw),0]:model.cell.open?Model.unit(cell.vectors[0]):[1,0,0];
    const eye=dim===3?[Math.cos(yaw)*Math.cos(pitch),-Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch)]:
      dim===2?zone.faces[0].normal:Model.unit(Model.cross(right,cell.vectors[1]));
    const up=Model.cross(eye,right);
    let shown=plan.path;
    try {shown=waypoint_grid(model,plan).effective;} catch {} // Keep incomplete paths editable.
    const nodes=shown.map((row,i)=>({row,request:plan.path[i],q:reciprocalPoint(model,row.slice(1))}));
    const {points,offsets}=Zone.picker(model,neighbours[dim]);
    // Fit the visible cells, not just the named points. The 3D radius
    // stays fixed while rotating. In 2D fit the actual projected bounds.
    let rx=0,ry=0;
    function include(v) {
      if (dim===3) rx=ry=Math.max(rx,norm(v));
      else {rx=Math.max(rx,Math.abs(dot(v,right)));ry=Math.max(ry,Math.abs(dot(v,up)));}
    }
    zone.vertices.forEach(include);
    for (const t of offsets) for (const v of zone.vertices) include(add(t,v));
    for (const p of nodes) include(p.q);
    const scale=zoom*Math.min(Math.max(1,w/2-24)/rx,dim===1?Infinity:Math.max(1,h/2-40)/ry);
    const point=v=>[w/2+pan[0]+scale*dot(v,right),h/2-10+pan[1]-scale*dot(v,up)];
    const ink='#272727',red='#c42b2b';
    ctx.beginPath();
    for (const t of offsets) for (const face of zone.faces) {
      const [a,...rest]=face.points;
      ctx.moveTo(...point(add(a,t)));
      for (const v of rest) ctx.lineTo(...point(add(v,t)));
      ctx.closePath();
    }
    ctx.lineWidth=dim===2?1.25:1;ctx.strokeStyle=dim===2?'#cbcbcb':'#e3e3e3';ctx.stroke();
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
      if (plan.path_breaks?.includes(i+1)) return;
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
    // Keep the original labels stable as the path changes. All copies
    // and custom waypoints remain selectable at their lifted coordinates.
    const markers=points.map(p=>({...p}));
    for (const node of nodes) {
      const match=markers.find(p=>norm(sub(node.row.slice(1),p.row.slice(1)))<1e-8);
      if (!match) markers.push({...node,selected:true});
      else match.selected=true;
    }
    hits=markers.map(({q,row,request,selected,primary,outer},i)=>{
      const [x,y]=point(q),hot=hover===i;
      return {x,y,row,request,outer,primary,selected,hot,priority:hot?5:selected?4:primary?3:outer?1:2};
    });
    const order=hits.slice().sort((a,b)=>b.priority-a.priority);
    for (let i=order.length-1;i>=0;i--) {
      const {x,y,outer,primary,selected,hot}=order[i],pos=[x,y];
      const r=hot?6:selected||primary?5:outer?(dim===3?2:3.5):dim===3?3.2:4.25;
      if (hot) marker(pos,12,'#b7202022');
      if (dim!==3||!outer||hot||selected) marker(pos,r+1.5,'white');
      marker(pos,r,hot||selected?red:outer?(dim===3?'#c7c7c7':'#9b9b9b'):primary||dim!==3?ink:'#626262');
    }
    const labels=[];
    for (const hit of hits) {
      const {x,y,row,primary,selected,hot}=hit;
      if (!primary||x<0||x>w||y<0||y>h) continue;
      const name=row[0]||'Q',font=18;
      ctx.font=canvas_font(font);
      const size=Math.max(9,ctx.measureText(name).width/2+3);
      const dirs=[[0,-1],[1,0],[-1,0],[0,1],[1,-1],[-1,-1],[1,1],[-1,1]];
      if (dim===2) {
        const radial=sub([x,y],point([0,0,0]));
        dirs.sort((a,b)=>dot(radial,b)/norm(b)-dot(radial,a)/norm(a));
      }
      const candidates=dirs.map(([a,b])=>[x+a*(size+10),y+b*20])
        .filter(([a,b])=>a>=size&&a<=w-size&&b>=11&&b<h-30&&
          !labels.some(t=>Math.abs(a-t.tx)<size+t.size&&Math.abs(b-t.ty)<21));
      if (!candidates.length) continue;
      // In dense 3D views favour gaps between dots. Keep the chosen
      // label position unchanged on hover so a click reaches its target.
      let best=-Infinity,placement;
      for (const candidate of candidates) {
        const [a,b]=candidate;
        let gap=Infinity;
        for (const p of hits) {
          const edge=Math.max(Math.abs(a-p.x)-size,Math.abs(b-p.y)-10);
          gap=Math.min(gap,edge+(p.outer?3:0));
        }
        if (gap>best) {placement=candidate;best=gap;}
        if (gap>=6) break;
      }
      const [tx,ty]=placement;
      const colour=hot||selected?red:ink;
      if (!draw_tex(ctx,'point:'+name,tx,ty,font,colour,true)) label(name,tx,ty,font,colour);
      Object.assign(hit,{tx,ty,size});labels.push(hit);
    }
    const touch=matchMedia('(pointer: coarse)').matches;
    const gesture=dim===3?'rotate':'pan';
    const hint=(touch?'Tap to add':'Click to add')+'   ·   Drag to '+gesture+'   ·   '+(touch?'Pinch':'Scroll')+' to zoom';
    label(hint,w/2,h-14,w<430?12:14,'#606060');
  }
  function bind(canvas,redraw,append) {
    function target(e) {
      const x=e.offsetX,y=e.offsetY;
      let nearest=null,distance=e.pointerType==='touch'?18:11;
      hits.forEach((p,i)=>{
        const d=Math.hypot(x-p.x,y-p.y);
        if (d<distance) {distance=d;nearest=i;}
      });
      if (distance<=4) return nearest;
      const label=hits.findIndex(p=>Math.abs(x-p.tx)<=p.size && Math.abs(y-p.ty)<=11);
      return label<0?nearest:label;
    }
    function highlight(i) {
      const hit=hits[i];
      canvas.style.cursor=hit?'pointer':'grab';
      if (i===hover && $('readout').childElementCount) return;
      if (i!==hover) {hover=i;redraw();}
      if (!hit) $('readout').textContent='';
      else {
        const frame=Coordinates.reciprocal(model,plan.path_basis,true),q=frame.show(hit.row.slice(1));
        $('readout').innerHTML=math_name(hit.row[0])+'  '+math_coord(frame.axes.map(j=>q[j]),'Q')+' '+momentum_units(frame);
      }
    }
    // Zoom around the pointer (or the midpoint of a pinch), so even an
    // outer vertex stays reachable when several projected dots overlap.
    function magnify(factor,from,to) {
      const next=Math.max(.35,Math.min(20,zoom*factor));
      const origin=[canvas.clientWidth/2,canvas.clientHeight/2-10];
      pan=sub(sub(to,origin),mul(sub(sub(from,origin),pan),next/zoom));
      zoom=next;hover=null;$('readout').textContent='';redraw();
    }
    function pinch() {
      const [a,b]=pointers.values();
      return {centre:mul(add(a,b),.5),distance:norm(sub(a,b))};
    }
    canvas.addEventListener('pointerdown',e=>{
      if (!active()||e.button!==0) return;
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId,[e.offsetX,e.offsetY]);
      const hit=hits[target(e)];
      drag=pointers.size>1?{pinch:pinch()}:
        {x:e.clientX,y:e.clientY,yaw,pitch,pan,rotate:!e.shiftKey&&Model.periodic_axes(model.cell).length===3,row:hit?.request??hit?.row};
    });
    canvas.addEventListener('pointermove',e=>{
      if (!active()) return;
      if (!drag) return highlight(target(e));
      if (!pointers.has(e.pointerId)) return;
      pointers.set(e.pointerId,[e.offsetX,e.offsetY]);
      if (drag.pinch) {
        if (pointers.size<2) return;
        const prev=drag.pinch,next=drag.pinch=pinch();
        if (prev.distance>0) magnify(next.distance/prev.distance,prev.centre,next.centre);
        return;
      }
      const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
      if (Math.hypot(dx,dy)<4 && !drag.moved) return;
      drag.moved=true;canvas.style.cursor='grabbing';hover=null;
      if (drag.rotate) {
        yaw=drag.yaw+dx*.008;pitch=Math.max(-1.55,Math.min(1.55,drag.pitch+dy*.008));
      } else pan=add(drag.pan,[dx,dy]);
      redraw();
    });
    canvas.addEventListener('pointerup',e=>{
      pointers.delete(e.pointerId);
      const state=drag;
      if (pointers.size) return;
      drag=null;
      if (!active() || !state) return;
      if (!state.moved && state.row) {
        try {append(state.row);} catch (error) {message(error);}
      }
      highlight(state.pinch||state.moved?null:target(e));
    });
    canvas.addEventListener('pointercancel',()=>{drag=null;pointers.clear();});
    canvas.addEventListener('pointerleave',()=>{if (active()&&!drag) highlight(null);});
    canvas.addEventListener('wheel',e=>{
      if (!active()) return;
      e.preventDefault();
      const pos=[e.offsetX,e.offsetY];
      magnify(Math.exp(-e.deltaY*.001),pos,pos);
    },{passive:false});
  }
  return {draw,bind,reset,fit,neighbours};
})();
