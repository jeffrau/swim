"use strict";
const Plane=(()=>{
  const M=typeof module!=='undefined'?require('./model.js'):Model;
  const {dot,mul,unit,norm,cross,cartesian,reciprocal}=M;
  // Plane coordinates include the transverse component even in a slab.
  // Sampling in the periodic subspace happens later, inside sampler().
  function frame(m,basis) {
    M.ensure(basis!=='conventional'||m.symmetry,'Conventional HKL requires a space or layer group.');
    const C=typeof module!=='undefined'?require('./coordinates.js'):Coordinates;
    return C.reciprocal(m,basis);
  }
  function convert(m,p,basis) {
    const source=p.basis??'primitive';
    if (source===basis) return p;
    const from=frame(m,source),to=frame(m,basis);
    function transform(x) {
      const v=to.show(from.read(x)),eps=norm(v)*1e-14;
      return v.map(t=>Math.abs(t)<eps?0:t);
    }
    return {...p,basis,origin:transform(p.origin),u:transform(p.u),v:transform(p.v)};
  }
  // The parent frame can disappear on detach, or rotate with a domain.
  // Transfer the active plane and all saved slab cuts through laboratory Q.
  function change_parent(before,after,plan) {
    if (![plan.plane,...Object.values(plan.boundary_planes??{})].some(p=>p?.basis==='conventional')) return plan;
    const next=M.clone(plan);
    for (const p of [next.plane,...Object.values(next.boundary_planes??{})]) {
      if (p?.basis!=='conventional') continue;
      const lab=convert(before,p,'cartesian');
      Object.assign(p,convert(after,lab,after.symmetry?'conventional':'primitive'));
    }
    return next;
  }
  function point(p,x,y) {
    return p.origin.map((q,i)=>q+x*p.u[i]+y*p.v[i]);
  }
  // Legacy projects and linked ranges store a single interval.
  function limits(p) {
    const {min,max,min2=min,max2=max}=p;
    return {min,max,min2,max2};
  }
  function ranges(p,separate) {
    const {min2,max2,...common}=p;
    return separate?{...common,...limits(p)}:common;
  }
  function patch(p) {
    const {min,max,min2,max2}=limits(p);
    return [[min,min2],[max,min2],[max,max2],[min,max2]];
  }
  // The two dual vectors of a slab lie in its physical plane. Express
  // them in full cell HKL so a tilted surface has the right basis phases.
  function slab(cell,p) {
    const axes=M.periodic_axes(cell),dual=reciprocal(M.momentum_cell(cell));
    const [u,v]=axes.map(i=>cell.vectors.map((a,k)=>cell.open[k]?dot(a,dual[i]):+(i===k)));
    return {...ranges(p,false),basis:'primitive',origin:[0,0,0],u,v,min:-1,max:1};
  }
  function bisectors(cell) {
    const zone=typeof module!=='undefined'?require('./zone.js'):Zone;
    const d=cell.dimension,b=reciprocal(cell).slice(0,d);
    return zone.normals(b).map(v=>({
      offset:cell.vectors.slice(0,d).map(a=>Math.round(dot(a,v))),
      // Twice the projection onto v, in fractional grid coordinates.
      normal:b.map(a=>2*dot(a,v)/dot(v,v))
    }));
  }

  // Fold the residual into the Wigner-Seitz cell of the finite grid.
  // Its reciprocal translations are b_i/L_i for each periodic direction.
  // Independent rounding alone fails even on a triangular lattice.
  function nearest_node(cell,sides=bisectors(cell),legacy=false) {
    const d=cell.dimension;
    return grid=>{
      const node=grid.map(t=>Math.floor(t+.5+1e-12));
      for (let step=0;step<256;step++) {
        let moved=false;
        for (const {normal,offset} of sides) {
          let projection=0;
          for (let k=0;k<d;k++) projection+=(grid[k]-node[k])*normal[k];
          // An entire plane patch can be equidistant from two nodes.
          // Use half-open faces, preferring the larger lifted index tuple.
          // This also resolves multi-way ties independently of the seed.
          const tie=projection<=1+1e-11;
          if (tie&&(legacy||projection<1-1e-11||offset.find(x=>x)<0)) continue;
          const hops=tie?1:Math.round(projection/2);
          for (let k=0;k<d;k++) node[k]+=hops*offset[k];
          moved=true;
        }
        if (!moved) return node;
      }
      throw Error('Cannot locate the nearest momentum for this cell.');
    };
  }
  // Intersect the actual plane patch with successive reciprocal Wigner-Seitz
  // cells, walking from its centre. Coordinates run from 0 to 1 along each
  // edge of the patch, independent of both the display basis and solver L.
  function zone_edges(m,p,budget=Infinity) {
    const cell=M.reduced_cell(m.cell),axes=M.periodic_axes(m.cell);
    if (!axes.length) return [];
    const a=convert(m,p,'primitive'),sides=bisectors(cell);
    const {min,max,min2,max2}=limits(a),project=v=>axes.map(i=>v[i]);
    const start=project(point(a,min,min2));
    const seed=nearest_node(cell,sides)(project(point(a,(min+max)/2,(min2+max2)/2)));
    const queue=[seed],seen=new Set([seed.join()]),edges=[];
    const cuts=sides.map(({normal,offset})=>({normal,offset,
      u:dot(normal,project(a.u))*(max-min),v:dot(normal,project(a.v))*(max2-min2)}));
    const eps=1e-10;
    for (const centre of queue) {
      const origin=M.sub(start,centre);
      let poly=[[0,0],[1,0],[1,1],[0,1]];
      for (const {normal,u,v} of cuts) {
        const c=dot(origin,normal)-1;
        const distance=([x,y])=>c+x*u+y*v;
        const out=[];
        let prev=poly.at(-1),dp=distance(prev);
        for (const curr of poly) {
          const dc=distance(curr);
          if ((dp>eps)!==(dc>eps)) {
            const t=Math.max(0,Math.min(1,dp/(dp-dc)));
            out.push([prev[0]+t*(curr[0]-prev[0]),prev[1]+t*(curr[1]-prev[1])]);
          }
          if (dc<=eps) out.push(curr);
          prev=curr;dp=dc;
        }
        poly=out;
        if (!poly.length) break;
      }
      if (poly.length<3) continue;
      for (let i=0;i<poly.length;i++) {
        const x=poly[i],y=poly[(i+1)%poly.length];
        if (Math.hypot(x[0]-y[0],x[1]-y[1])<eps) continue;
        if (x.some((t,k)=>Math.abs(t-y[k])<eps&&(t<eps||t>1-eps))) continue;
        edges.push([x,y]);
      }
      for (const {offset} of sides) {
        const next=M.add(centre,offset),key=next.join();
        if (!seen.has(key)) {seen.add(key);queue.push(next);}
      }
      // At extreme zoom-out, rasterize directly at preview resolution.
      if (queue.length>budget) return null;
    }
    return edges;
  }
  function sampler(m,p,legacy=false) {
    const cell=M.reduced_cell(m.cell),axes=M.periodic_axes(m.cell);
    const lengths=M.grid_lengths(m,p),L=axes.map(i=>lengths[i]),d=L.length;
    const a=convert(m,p.plane,'primitive'),dual={vectors:reciprocal(m.cell)};
    const basis=reciprocal(cell);
    const nearest=a.sampling!=='cells'?null:!d?()=>[]:nearest_node({
      dimension:d,vectors:cell.vectors.map((v,i)=>mul(v,L[i]??1))
    },undefined,legacy);
    function grid(x,y) {
      const q=[];
      for (let k=0;k<d;k++) {
        const i=axes[k],t=L[k]*(a.origin[i]+x*a.u[i]+y*a.v[i]);
        M.ensure(Number.isSafeInteger(Math.ceil(Math.abs(t))),'Momentum exceeds exact integer grid precision.');
        q.push(Math.abs(t-Math.round(t))<1e-9?Math.round(t):t);
      }
      return q;
    }
    // As in the Monte Carlo rasterizer, phase at the lifted grid node,
    // polarize at the requested Q. Transverse coordinates stay continuous.
    function vector(x,y,node) {
      const q=point(a,x,y);
      if (node && m.cell.open) {
        // Snap only the projection onto the periodic span. The physical
        // transverse Q still enters interference between finite layers.
        let v=cartesian(dual,q);
        for (let k=0;k<d;k++) v=M.add(v,mul(basis[k],node[k]/L[k]-q[axes[k]]));
        return mul(v,2*Math.PI);
      }
      if (node) for (let k=0;k<d;k++) q[k]=node[k]/L[k];
      return mul(cartesian(dual,q),2*Math.PI);
    }
    return {grid,nearest,vector};
  }

  // At one sample per grid node, a square canvas pixel still gives the
  // wrong cell on an oblique mesh. Use the in-plane metric for both the
  // image and the cursor. Coordinates here are continuous pixel indices.
  function pixel_lookup(m,p) {
    const {min,max,min2,max2}=limits(p);
    const a=convert(m,p,'cartesian'),n=p.n;
    const u=a.u,v=mul(a.v,(max2-min2)/(max-min));
    const uu=dot(u,u),vv=dot(v,v),uv=dot(u,v);
    if (p.sampling!=='cells'||Math.abs(uv)<1e-12*Math.sqrt(uu*vv)) return null;
    const b=[[Math.sqrt(uu),0,0],[uv/Math.sqrt(uu),norm(cross(unit(u),v)),0],[0,0,1]];
    const nearest=nearest_node({dimension:2,vectors:reciprocal({vectors:b})});
    const clip=t=>Math.min(n-1,Math.max(0,Math.round(t)));
    return (x,y)=>{
      const [i,j]=nearest([x,y]);
      if (i>=0&&i<n&&j>=0&&j<n) return j*n+i;
      // The infinite mesh can put the nearest centre outside the patch.
      // Finish the clipped edges with samples from the requested patch.
      let best=Infinity,index;
      function consider(a,b) {
        const s=x-a,t=y-b,d=uu*s*s+2*uv*s*t+vv*t*t;
        if (d<best) {best=d;index=b*n+a;}
      }
      for (const edge of [0,n-1]) {
        consider(edge,clip(y+uv/vv*(x-edge)));
        consider(clip(x+uv/uu*(y-edge)),edge);
      }
      return index;
    };
  }

  // As in the structure-factor plots, set the other scan variable to zero.
  // Simplify only the printed coefficients, never the sampled momentum.
  function scan_labels({origin,u,v}) {
    function term(x,letter='') {
      if (Math.abs(x)<1e-12) return '';
      const a=Math.abs(x);
      let number=String(Number(a.toPrecision(4)));
      for (let d=1;d<=24;d++) {
        const n=Math.round(a*d);
        if (n && Math.abs(n/d-a)<1e-12) {
          number=(n===1&&letter?'':String(n))+letter+(d>1?'/'+d:'');
          letter='';
          break;
        }
      }
      return (x<0?'-':'')+number+letter;
    }
    return [u,v].map((direction,i)=>{
      const parts=direction.map((value,j)=>{
        const start=term(origin[j]),step=term(value,'HK'[i]);
        return start+(start&&step&&!step.startsWith('-')?'+':'')+step||'0';
      });
      return '['+parts.join(', ')+']';
    });
  }
  // Map an arbitrary sample parallelogram to two physical plot coordinates.
  // The largest minor gives a nonsingular pair even for vertical planes.
  function axes(m,p,basis) {
    const a=convert(m,p,basis),cart=basis==='cartesian',normal=unit(cross(a.u,a.v));
    // In the input HKL frame the ticks are the two actual scan parameters.
    // Their reciprocal lengths need not match, even in a cubic cell (HHL).
    if (!cart && basis===(p.basis??'primitive')) {
      const lab=convert(m,a,'cartesian');
      return {plane:a,labels:scan_labels(a),aspect:norm(lab.v)/norm(lab.u),
        corners:patch(a),inverse:(h,k)=>[h,k]};
    }
    // For ties in a conventional HHL plane, prefer H and L to K and L.
    const magnitude=normal.map(Math.abs),largest=Math.max(...magnitude);
    const omitted=basis==='conventional'?magnitude.findLastIndex(x=>largest-x<1e-12):magnitude.indexOf(largest);
    const active=M.periodic_axes(m.cell);
    // The omitted HKL component can be large for a thick, oblique slab.
    // Keep the same two axes as the path for an in-plane scan.
    const slab_axes=basis==='primitive' && m.cell.open && active.length===2 &&
      Math.abs(normal[m.cell.open.indexOf(true)])>1e-10;
    const pair=slab_axes?active:[0,1,2].filter(k=>k!==omitted);
    let directions=pair.map(i=>M.identity[i]);
    let labels=pair.map(i=>cart?'Q'+('xyz'[i])+' (Å⁻¹)':'HKL'[i]+' (r.l.u.)');
    // For tilted Cartesian planes preserve distances in the plane, including
    // oblique input axes. Label the actual orthonormal directions.
    if (cart && pair.some(i=>Math.abs(normal[i])>1e-10)) {
      const first=unit(a.u);
      directions=[first,unit(cross(normal,first))];
      labels=directions.map(v=>'Q · ('+v.map(t=>Number(t.toFixed(3))).join(', ')+') (Å⁻¹)');
    }
    const project=v=>directions.map(row=>dot(row,v));
    const origin=project(a.origin),u=project(a.u),v=project(a.v);
    const corners=patch(a).map(([x,y])=>point({origin,u,v},x,y));
    const det=u[0]*v[1]-u[1]*v[0];
    function inverse(h,k) {
      h-=origin[0];k-=origin[1];
      return [(v[1]*h-v[0]*k)/det,(u[0]*k-u[1]*h)/det];
    }
    if (!cart) {
      // In a different HKL frame the ticks are projected components. Derive
      // the third component, including its intercept, in that same frame.
      const offset=point(a,...inverse(0,0));
      labels=scan_labels({origin:offset,
        u:mul(M.sub(mul(a.u,v[1]),mul(a.v,u[1])),1/det),
        v:mul(M.sub(mul(a.v,u[0]),mul(a.u,v[0])),1/det)});
    }
    return {plane:a,labels,corners,inverse,aspect:1};
  }
  return {frame,convert,change_parent,point,limits,ranges,patch,scan_labels,slab,bisectors,nearest_node,sampler,pixel_lookup,axes,zone_edges};
})();
if (typeof module!=='undefined') module.exports=Plane;
