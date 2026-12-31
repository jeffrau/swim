"use strict";
// The native planner operates on periodic grid coordinates. Keep a separate
// projection request for every lift, domain, pixel and interpolation term.
const MomentumReuse=(()=>{
  const M=typeof module!=='undefined'?require('./model.js'):Model;
  const S=typeof module!=='undefined'?require('./symmetry.js'):Symmetry;
  function grid_at(index,L,axes) {
    const q=[0,0,0];
    for (let j=L.length-1;j>=0;j--) {
      q[axes[j]]=index%L[j];index=Math.floor(index/L[j]);
    }
    return q;
  }
  // Sparse list of requested nodes in ascending flat-grid order.
  function rows(head) {
    const ids=[];
    for (let i=0;i<head.length;i++) if (head[i]>=0) ids.push(i);
    return ids;
  }
  function phase_cycles(shift,k,length) {
    const product=shift*k;
    const residue=Number.isSafeInteger(product)?product%length:
      Number((BigInt(shift)*BigInt(k))%BigInt(length));
    return residue/length;
  }
  function direct(requested,reason='') {
    return {requested,count:requested,reason};
  }
  function plan(m,p,layout,nodes) {
    const requested=nodes?nodes.length:layout.solves;
    if (p.symmetry_reuse===false||requested<2) return direct(requested);
    if (m.spiral||m.dipolar?.enabled) return direct(requested);
    try {
      const domains=typeof module!=='undefined'?require('./domains.js'):Domains;
      const h=domains.decorated(m);
      const active=M.periodic_axes(m.cell);
      const axes=[...active,...[0,1,2].filter(i=>!active.includes(i))];
      const reorder=v=>axes.map(i=>v[i]??1);
      const grid=reorder(M.grid_lengths(m,p));
      const ids=nodes?null:layout.ids??rows(layout.head);
      const keys=nodes?nodes.map(n=>reorder(n.grid)):
        ids.map(i=>grid_at(i,layout.L,[0,1,2]));
      const input={...h,grid,keys};
      function build(allowed) {
        const reply=S.request('reuse_plan',allowed?{...input,allowed}:input);
        const {operations,source,transform}=reply;
        if (source.length!==requested||transform.length!==requested) throw Error('Incomplete reuse plan.');
        const batches=[],groups=new Map();
        const index=i=>ids?ids[i]:i;
        for (let i=0;i<requested;i++) {
          if (source[i]===i) {
            batches.push({index:index(i),key:i});
            continue;
          }
          if (source[source[i]]!==source[i]||!operations[transform[i]]) throw Error('Invalid reuse plan.');
          if (!groups.has(source[i])) groups.set(source[i],[]);
          groups.get(source[i]).push(i);
        }
        if (!groups.size) return direct(requested,allowed?'Quartic correction breaks the candidate symmetries.':'');
        for (const row of batches) row.images=groups.get(row.key);
        function image(i) {
          const {sites,offsets,rotation,spin}=operations[transform[i]];
          // Target tensor V C V†, with V_j = exp(-2πi offset_j·k/L).
          // Add to the target site's basis phase before either contraction.
          const phase=offsets.map(shift=>2*Math.PI*shift.reduce((v,s,a)=>
            v+phase_cycles(s,keys[i][a],grid[a]),0));
          return {sites,rotation,phase,spin:p.moments===false?spin:null};
        }
        const work={requested,count:batches.length,batches,image,index};
        if (p.self_consistent&&!allowed) {
          // The solver retains the original axis slots even for an open cut.
          const inverse=[0,1,2].map(i=>axes.indexOf(i));
          const restore=v=>inverse.map(i=>v[i]);
          work.checks=operations.map(({action,sites,offsets,spin})=>Float64Array.from([
            ...restore(action).flatMap(restore),...sites,...offsets.flatMap(restore),...spin.flat(2)]));
          work.verify=results=>{
            if (!results.length||results.some(r=>!Array.isArray(r)))
              return direct(requested,'Quartic symmetry check unavailable.');
            const accepted=results.map(row=>new Set(row));
            const keep=results[0].filter(i=>accepted.every(row=>row.has(i)));
            if (keep.length===operations.length) return work;
            try {return build(keep);}
            catch {return direct(requested,'Could not verify quartic symmetry.');}
          };
        }
        return work;
      }
      return build();
    } catch (err) {
      // Symmetry discovery is an optimization. A valid measurement must
      // remain available with legacy modules and unsupported symmetries.
      return direct(requested,err.message||'Could not verify a grid symmetry.');
    }
  }
  // Build and transfer only the active representative and its images.
  function requests(work,layout,read) {
    let node=-1;
    return i=>{
      const batch=work.batches?.[i];
      if (!batch&&layout) while (layout.head[++node]===-1) {}
      const item=read(batch?batch.index:layout?node:i);
      const images=(batch?.images||[]).map(k=>({...work.image(k),...read(work.index(k))}));
      return {...item,images};
    };
  }
  return {plan,requests,grid_at};
})();
if (typeof module!=='undefined') module.exports=MomentumReuse;
