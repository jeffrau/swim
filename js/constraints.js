"use strict";
// Inverse of the Wyckoff and exchange editors. A candidate is accepted only
// after expanding it back into the original cell and checking every image.
const Constraints=(()=>{
const M=typeof module!=='undefined'?require('./model.js'):Model;
const S=typeof module!=='undefined'?require('./symmetry.js'):Symmetry;
const {clone,identity,add,sub,dot,norm,mul,unit,transpose,ensure}=M;
const {product,apply,wrap,shifts}=S;
const zero=[0,0,0];
function near(a,b) {
  if (Array.isArray(a[0])) return a.every((row,i)=>near(row,b[i]));
  return a.every((v,i)=>Math.abs(v-b[i])<=1e-11*Math.max(1,Math.abs(v)));
}
// A small energy scale must not make an incompatible tensor appear zero.
function same_tensor(A,B) {
  const a=A.flat(),b=B.flat(),scale=Math.max(...a.map(Math.abs),...b.map(Math.abs));
  return a.every((x,i)=>Math.abs(x-b[i])<=1e-12*scale);
}
const frac=(a,b,d)=>near(sub(a,b),shifts(d,sub(a,b)));
const inverse=A=>transpose(M.reciprocal({vectors:A}));

function metric(cell,info,setting={}) {
  const {dimension:d,vectors}=cell;
  const raw=product(inverse(S.primitive(info,setting)),vectors);
  const angle=(u,v)=>Math.acos(Math.min(1,Math.max(-1,dot(unit(u),unit(v)))))*180/Math.PI;
  const [x,y,z]=raw,[a,b,c]=raw.map(norm);
  const all={a,b,c,α:angle(y,z),β:angle(x,z),γ:angle(x,y)};
  const params=Object.fromEntries(S.fields(d,info).map(k=>[k,all[k]]));
  if (!setting.orientation) {
    const first=unit(x),last=unit(M.cross(first,y)),second=M.cross(last,first);
    const orientation=[first,second,d===2?identity[2]:dot(last,z)<0?mul(last,-1):last];
    if (!near(orientation,identity)) setting.orientation=orientation;
  }
  return near(S.lattice(d,info,params,setting),vectors)?params:null;
}

// In Moyo's tables each coordinate is constant or affine in a single
// independent variable. Try all centring cosets and equivalent points.
function identify(d,info,g,indices,sites,letter) {
  const multiplicity=indices.length*S.centeringCount[info.centering];
  const to_conventional=inverse(g.fromConventional);
  const cosets=[],eye=identity.flat();
  for (const op of info.ops) {
    const t=op.slice(9);
    if (op.slice(0,9).every((x,i)=>x===eye[i])&&!cosets.some(q=>near(t,q))) cosets.push(t);
  }
  for (const [n,key,text] of info.sites) {
    if (n!==multiplicity||letter&&letter!==key) continue;
    const constant=S.representative(text,zero),cols=identity.map(v=>sub(S.representative(text,v),constant));
    for (const index of indices) for (const t of cosets) {
      const v=sub(add(apply(to_conventional,sub(sites[index].position,g.origin)),t),constant);
      const xyz=cols.map(col=>{
        const i=col.findIndex(c=>Math.abs(c)===1);
        return i<0?0:v[i]/col[i];
      });
      if (!frac(v,apply(transpose(cols),xyz),d)) continue;
      const orbit={letter:key,xyz:wrap(xyz,d)};
      const points=S.expand(d,info,g,orbit);
      const members=points.map(p=>{
        const index=indices.find(k=>frac(sites[k].position,p.position,d));
        if (index!=null) return {index,name:sites[index].name,shift:shifts(d,sub(sites[index].position,p.position))};
      });
      if (members.every(Boolean)&&new Set(members.map(m=>m.index)).size===indices.length) return {...orbit,members};
    }
  }
}

function orbits(m,info,g) {
  const {sites,cell:{dimension:d}}=m,result=[],seen=new Set();
  for (const [i,site] of sites.entries()) {
    if (seen.has(i)) continue;
    const indices=new Set([i]);
    for (const op of g.ops) {
      const q=add(apply(op.W,site.position),op.t);
      const k=sites.findIndex(s=>frac(q,s.position,d));
      if (k<0||seen.has(k)) return;
      indices.add(k);
    }
    const orbit=identify(d,info,g,[...indices],sites);
    if (!orbit) return;
    result.push(orbit);
    for (const k of indices) seen.add(k);
  }
  return result;
}

function fit_sites(m,next) {
  const s=next.symmetry,d=m.cell.dimension;
  ensure(m.sites.length===next.sites.length,'The number of sites changed.');
  const g=S.geometry(d,S.byModel(next),s.params,s.setting);
  let changed=false;
  for (const [i,o] of s.orbits.entries()) {
    const ids=next.sites.flatMap((site,k)=>site.orbit===i?[k]:[]);
    const first=ids[0],ref=m.sites[first];
    if (ids.some(k=>!near(m.sites[k].position,next.sites[k].position))) {
      const match=identify(d,S.byModel(next),g,ids,m.sites,o.letter);
      ensure(match,'The sites no longer form the original Wyckoff orbit.');
      Object.assign(o,match);changed=true;
    } else if (ids.some(k=>m.sites[k].name!==next.sites[k].name)) {
      // Keep the chosen crystallographic representative when only labels changed.
      o.members??=ids.map(index=>({index}));
      for (const member of o.members) member.name=m.sites[member.index].name;
      changed=true;
    }
    if (ref.axes&&!near(ref.axes,next.sites[first].axes)) {o.axes=clone(ref.axes);changed=true;}
    if (!same_tensor(ref.frame,next.sites[first].frame)) {
      const tensor=product(ref.frame,transpose(m.spin_axes||identity));
      o.g=S.project(S.moment_basis(next,i),tensor);
      changed=true;
    }
  }
  if (changed) S.rebuild(next);
  const op=S.context(next)[0];
  for (const [i,site] of m.sites.entries()) {
    const t=next.sites[i];
    ensure(site.name===t.name&&near(site.position,t.position),'A site moved outside its orbit.');
    ensure(same_tensor(site.frame,t.frame)&&(!site.axes||near(site.axes,t.axes))&&
      near(site.time||identity.map(v=>mul(v,-1)),S.time_map(op,i)),
      'The axes, magnetic response or time reversal at '+site.name+' are incompatible.');
  }
}

function fit_bonds(m,next,prior) {
  const ops=S.context(next),bonds=new Map(),names=new Set();
  for (const group of m.groups) for (const link of group.links)
    bonds.set(M.key(link),{link,name:group.name,J:M.matrix(group.J)});
  const original=new Map(prior.map(term=>{
    const {a,b,shift}=term.ref;
    return [M.key({a,b,shift:add(shift,sub(next.sites[b].offset,next.sites[a].offset))}),term];
  }));
  for (const [key,{link,J,name}] of bonds) {
    const analysis=S.analyse(link,ops),old=original.get(key);
    let values=old?.values;
    if (!values||values.length!==analysis.basis.length||!same_tensor(S.evaluate(analysis,values).J,J))
      values=S.project(analysis.basis,J);
    const group=S.evaluate(analysis,values);
    for (const image of group.links) {
      const id=M.key(image),target=bonds.get(id);
      ensure(target,'An equivalent bond of '+name+' is missing.');
      const same=image.a===target.link.a&&near(image.shift,target.link.shift);
      ensure(same_tensor(image.J,same?target.J:transpose(target.J)),
        'The exchange tensors in '+name+' do not obey the group.');
      bonds.delete(id);
    }
    let label=name;
    for (let n=2;names.has(label);n++) label=name+'_'+n;
    names.add(label);
    S.addExchange(next,analysis,label,values);
  }
}

function fit(m,symmetry) {
  const next=clone(m),prior=symmetry.terms;
  delete next.source_symmetry;
  next.symmetry={...symmetry,terms:[]};
  S.rebuild(next);
  ensure(near(m.cell.vectors,next.cell.vectors),'The lattice vectors changed.');
  fit_sites(m,next);
  fit_bonds(m,next,prior);
  return S.rebuild(next);
}
function restore(m) {
  const s=clone(m.source_symmetry),info=S.tables[m.cell.dimension]?.[s.number];
  ensure(info,'The cell dimension changed.');
  if (!near(S.lattice(m.cell.dimension,info,s.params,s.setting),m.cell.vectors)) {
    s.setting??={};
    s.params=metric(m.cell,info,s.setting);
    ensure(s.params,'The cell metric is incompatible with the original group.');
  }
  return fit(m,s);
}

// Search standard settings by decreasing number of distinct operations.
// Try the supplied origin first, then align a fixed Wyckoff representative
// to the first site. A successful match need not be the maximal group in
// an arbitrary change of basis.
function* origins(m,info,g) {
  yield zero;
  if (!m.sites.length) return;
  const d=m.cell.dimension,seen=[zero];
  for (const [n,letter,text] of info.sites) {
    if (n>m.sites.length*S.centeringCount[info.centering]||/[xyz]/.test(text)) continue;
    for (const p of S.expand(d,info,g,{letter,xyz:zero})) {
      const origin=wrap(sub(m.sites[0].position,p.position),d);
      if (!seen.some(x=>near(x,origin))) {seen.push(origin);yield origin;}
    }
  }
}
function search(m) {
  const d=m.cell.dimension;
  const rank=g=>g.ops.length/S.centeringCount[g.centering];
  const groups=S.tables[d].slice(1).sort((a,b)=>rank(b)-rank(a)||b.number-a.number);
  for (const info of groups) {
    const setting={};
    if (d===2&&S.fixed_gamma(info)===120&&dot(...m.cell.vectors.slice(0,2))>0) setting.acute=true;
    let params;
    try {params=metric(m.cell,info,setting);}
    catch {continue;} // A trial conventional metric may be degenerate.
    if (!params) continue;
    const base=S.geometry(d,info,params,setting);
    for (const origin of origins(m,info,base)) {
      const placement=origin===zero?setting:{...setting,origin};
      const g=origin===zero?base:S.geometry(d,info,params,placement);
      const seeds=orbits(m,info,g);
      if (!seeds) continue;
      try {
        return fit(m,{number:info.number,params,orbits:seeds,terms:[],
          ...(Object.keys(placement).length?{setting:placement}:{})});
      } catch (e) {
        // A geometric symmetry may be broken by an exchange, g tensor or axes.
        if (info.number===1) throw e;
      }
    }
  }
  throw Error('No compatible standard setting found.');
}
return {restore,search};
})();
if (typeof module!=='undefined') module.exports=Constraints;
