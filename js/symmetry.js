"use strict";
// Moyo's Wyckoff coordinates are conventional. The editor resolves the cell
// and every directed bond in one primitive basis before export.
const Symmetry=(()=>{
const M=typeof module!=='undefined'?require('./model.js'):Model;
const vista=typeof module!=='undefined'?require('./vista-site.js'):VistaSite;
const tables=typeof module!=='undefined'?require('./groups.js'):MoyoGroups;
const {add,sub,mul,dot,norm,ensure,transpose,reciprocal,identity}=M;
const apply=(a,v)=>a.map(row=>dot(row,v));
const product=(a,b)=>a.map(row=>apply(transpose(b),row));
const clean=x=>Math.abs(x-Math.round(x))<1e-10?Math.round(x)||0:x;
const mat=v=>[v.slice(0,3),v.slice(3,6),v.slice(6,9)];
const same=(p,q)=>norm(sub(p,q))<1e-7;
const byModel=m=>tables[m.cell.dimension]?.[m.symmetry.number];
const wrap=(v,d)=>v.map((x,i)=>i<d?clean(x)-Math.floor(clean(x)):clean(x));
const shifts=(d,v)=>v.map((x,i)=>i<d?Math.round(x):0);
const centering={
  P:identity,I:M.lattices.bcc[2],F:M.lattices.fcc[2],
  C:[[.5,-.5,0],[.5,.5,0],[0,0,1]],
  A:[[1,0,0],[0,.5,-.5],[0,.5,.5]],
  R:[[2/3,1/3,1/3],[-1/3,1/3,1/3],[-1/3,-2/3,1/3]]
};
const centeringCount={P:1,A:2,C:2,I:2,F:4,R:3};
const parameters={
  Triclinic:['a','b','c','α','β','γ'],Monoclinic:['a','b','c','β'],
  Orthorhombic:['a','b','c'],Tetragonal:['a','c'],Cubic:['a'],
  Trigonal:['a','c'],Hexagonal:['a','c'],
  Oblique:['a','b','γ'],Rectangular:['a','b'],Square:['a']
};
const fields=(d,info)=>parameters[info.system].filter(k=>d===3||k!=='c');
const defaults=(d,info)=>Object.fromEntries(fields(d,info).map(k=>[k,'abc'.includes(k)?1:90]));
const fixed_gamma=info=>['Hexagonal','Trigonal'].includes(info.system)?120:90;
// A conventional length can occupy a primitive component only when that
// translation is unmixed and the axis stays aligned for every allowed metric.
// An oblique cell at 90° still needs an independent conventional b.
function parameter_slots(d,info) {
  const keys=fields(d,info),slots={},P=centering[info.centering];
  const aligned=[true,!keys.includes('γ') && fixed_gamma(info)===90,
    !keys.includes('α') && !keys.includes('β')];
  for (const key of keys) {
    const col='abc'.indexOf(key);
    if (!aligned[col]) continue;
    const row=P.findIndex(r=>r.every((x,j)=>x===identity[col][j]));
    if (row>=0 && row<d) slots[3*row+col]=key;
  }
  return {slots,extra:keys.filter(k=>!Object.values(slots).includes(k))};
}
// A fitted cell retains its laboratory axes, primitive indexing and origin.
// The standard 60-degree layer basis has b' = a + b in the 120-degree setting.
function primitive(info,setting) {
  return setting?.acute?[[1,0,0],[1,1,0],[0,0,1]]:centering[info.centering];
}
function lattice(d,info,params,setting={}) {
  const keys=fields(d,info);
  for (const k of keys) ensure(Number.isFinite(params[k])&&params[k]>0&&('abc'.includes(k)||params[k]<180),
    'Use positive lengths and angles between 0° and 180°.');
  const {a,b=a,c=info.system==='Cubic'?a:1,α=90,β=90,γ=0}=Object.fromEntries(keys.map(k=>[k,params[k]]));
  const cos=angle=>clean(Math.cos(angle*Math.PI/180));
  const ca=cos(α),cb=cos(β),cg=cos(γ||fixed_gamma(info));
  const sg=Math.sqrt(1-cg*cg),cy=(ca-cb*cg)/sg,cz=Math.sqrt(1-cb*cb-cy*cy);
  ensure(cz>1e-8 && sg>1e-8,'The angles must form a nondegenerate cell.');
  const conventional=[[a,0,0],[b*cg,b*sg,0],[c*cb,c*cy,c*cz]];
  const {orientation=identity,origin=[0,0,0],acute}=setting;
  ensure(M.triple(origin)&&orientation.length===3&&orientation.every(M.triple)&&
    norm(sub(product(orientation,transpose(orientation)).flat(),identity.flat()))<1e-10&&
    (!acute||d===2&&fixed_gamma(info)===120&&info.centering==='P'),'Invalid symmetry setting.');
  return product(primitive(info,setting),product(conventional,orientation));
}
function geometry(d,info,params,setting={}) {
  const vectors=lattice(d,info,params,setting),P=primitive(info,setting);
  const origin=setting.origin||[0,0,0];
  const fromConventional=reciprocal({vectors:P});
  const A=transpose(vectors),inv=reciprocal({vectors});
  const ops=[];
  for (const raw of info.ops) {
    const W=product(product(fromConventional,mat(raw)),transpose(P)).map(row=>row.map(clean));
    const t=wrap(add(apply(fromConventional,raw.slice(9)),sub(origin,apply(W,origin))),d);
    // Conventional centring translations are whole primitive translations.
    if (ops.some(op=>same(op.W.flat(),W.flat()) && same(op.t,t))) continue;
    const rotation=product(product(A,W),inv);
    ensure(same(product(rotation,transpose(rotation)).flat(),identity.flat()),'Metric incompatible with group.');
    // Spin is an axial vector. The two determinant factors cancel in R J Rᵀ.
    ops.push({W,t,R:rotation});
  }
  return {vectors,fromConventional,ops,origin};
}

const entry=(info,letter)=>info.sites.find(w=>w[1]===letter);
function representative(text,xyz) {
  // The standard table uses constants and signed terms like 2x or -y+1/4.
  return text.split(',').map(expr=>expr.match(/[+-]?[^+-]+/g).reduce((sum,term)=>{
    const symbol=term.match(/^([+-]?)(\d*)([xyz])$/);
    if (!symbol) return sum+M.readNumber(term);
    return sum+(symbol[1]==='-'?-1:1)*Number(symbol[2]||1)*xyz['xyz'.indexOf(symbol[3])];
  },0));
}
function expand(d,info,geometry,orbit) {
  const wy=entry(info,orbit.letter);
  ensure(wy&&M.triple(orbit.xyz),'Unknown Wyckoff position or invalid coordinate.');
  const p=add(geometry.origin,apply(geometry.fromConventional,representative(wy[2],orbit.xyz)));
  const points=[];
  for (const op of geometry.ops) {
    const image=add(apply(op.W,p),op.t);
    const q=wrap(image,d);
    if (!points.some(s=>same(s.position,q))) points.push({position:q,offset:shifts(d,sub(image,q))});
  }
  ensure(points.length*centeringCount[info.centering]===wy[0],
    'These coordinates reduce the multiplicity. Choose the corresponding special Wyckoff position.');
  return points;
}

function mappings(m,ops) {
  const d=m.cell.dimension;
  return ops.map(op=>{
    const sites=m.sites.map(site=>{
      const v=add(apply(op.W,site.position),op.t);
      for (const [i,s] of m.sites.entries()) {
        if (site.orbit!==s.orbit) continue;
        const delta=sub(v,s.position),shift=shifts(d,delta);
        if (same(delta,shift)) return {i,shift};
      }
      throw Error('The generated sites do not form a complete orbit.');
    });
    // The columns of U are explicit spin axes in laboratory coordinates.
    // Positions and g tensors still transform in the laboratory frame.
    const U=m.spin_axes;
    const spin_rotation=U?product(product(transpose(U),op.R),U).map(row=>row.map(clean)):op.R;
    return {...op,sites,spin_rotation};
  });
}
// Site axes are rows in the laboratory frame. Transport an orbit's
// reference triad with a proper carrier, preferring lab-axis preserving
// operations when the site stabilizer permits more than one choice.
const proper=R=>dot(R[0],M.cross(R[1],R[2]))<0?R.map(v=>mul(v,-1)):R;
const clean_matrix=A=>A.map(row=>row.map(clean));
const representation_cache=new Map();
function site_info(m,orbit,full=true) {
  const ref=m.sites.findIndex(s=>s.orbit===orbit);
  const rotations=context(m).filter(op=>op.sites[ref].i===ref).map(op=>clean_matrix(op.R));
  const key=rotations.flat(2).map(x=>x.toFixed(10)).join(',');
  let info=representation_cache.get(key);
  if (!info||full&&!info.doublets) {
    info=full?vista.siteRepresentations(rotations):vista.localPointGroup(rotations);
    representation_cache.set(key,info);
  }
  return info;
}
function site_actions(m,ops) {
  const U=m.spin_axes||identity,carriers=[],scores=[];
  for (const [i,orbit] of m.symmetry.orbits.entries()) {
    const ref=m.sites.findIndex(s=>s.orbit===i);
    const info=site_info(m,i,!!orbit.doublet);
    const axes=orbit.axes?M.check_axes(orbit.axes):info.axes;
    for (const op of ops) {
      const j=op.sites[ref].i,R=proper(op.R);
      const score=R.reduce((s,r,k)=>s+Math.abs(r[k]),0);
      if (j===ref) carriers[j]=identity;
      else if (!carriers[j]||score>scores[j]+1e-9) {carriers[j]=R;scores[j]=score;}
    }
    const indices=m.sites.flatMap((s,k)=>s.orbit===i?[k]:[]);
    for (const j of indices) m.sites[j].axes=clean_matrix(product(axes,transpose(carriers[j])));
    if (!orbit.doublet) continue;
    const state=info.doublets().find(d=>d.key===orbit.doublet);
    ensure(state,'Choose a doublet of the current site group.');
    // Vista's doublet rotations use its natural frame, independent of
    // the editable display convention. Embed tau in the solver spin basis.
    const local=j=>product(info.axes,product(transpose(carriers[j]),U));
    const parity=identity.map((v,k)=>mul(v,state.parity[k]));
    for (const j of indices) {
      const A=local(j),inv=transpose(A);
      for (const op of ops) {
        const k=op.sites[j].i,B=local(k);
        const R=product(product(transpose(U),proper(op.R)),U);
        const operation=product(B,product(R,inv));
        const g=info.pointGroup.elements.findIndex(e=>same(proper(e.cartesian).flat(),operation.flat()));
        ensure(g>=0,'Cannot match the site operation to this doublet.');
        op.tau??=[];
        op.tau[j]=clean_matrix(product(transpose(B),product(state.rotations[g],A)));
        op.time??=[];
        op.time[j]=clean_matrix(product(inv,product(parity,A)));
      }
    }
  }
}
const odd=identity.map(row=>mul(row,-1));
const spin_map=(op,i)=>op.tau?.[i]||proper(op.spin_rotation||op.R);
const time_map=(op,i)=>op.time?.[i]||odd;
const carry=(A,X,B)=>product(product(A,X),transpose(B));
function transform_tensor({R,left,right},J) {
  return left?carry(left,J,right):rotate(R,J);
}
function transform({a,b,shift},op) {
  const from=op.sites[a],to=op.sites[b];
  return {a:from.i,b:to.i,shift:add(apply(op.W,shift),sub(to.shift,from.shift)).map(clean)};
}
const rotate=(R,J)=>product(product(R,J),transpose(R));

// Reduced row echelon form adapted from Vista.
// The stabilizer average projects any trial tensor onto the allowed subspace.
function echelon(rows) {
  let n=0;
  for (let col=0;col<rows[0].length && n<rows.length;col++) {
    let pivot=n;
    for (let i=n+1;i<rows.length;i++) if (Math.abs(rows[i][col])>Math.abs(rows[pivot][col])) pivot=i;
    if (Math.abs(rows[pivot][col])<1e-8) continue;
    [rows[pivot],rows[n]]=[rows[n],rows[pivot]];
    rows[n]=mul(rows[n],1/rows[n][col]);
    for (let i=0;i<rows.length;i++) if (i!==n) rows[i]=sub(rows[i],mul(rows[n],rows[i][col]));
    n++;
  }
  return rows.slice(0,n).map(row=>row.map(clean));
}
const {dm,gamma}=M;
function allowed(stabilizer) {
  // Same J, D and symmetric-traceless Γ decomposition as Vista's Interactions page.
  const basis=[{label:'J',tensor:identity}];
  function block(names,decode,encode) {
    const rows=names.map((_,i)=>{
      const trial=decode(names.map((_,k)=>Number(k===i)));
      let sum=names.map(()=>0);
      for (const {R,swapped} of stabilizer) {
        const j=rotate(R,trial);
        sum=add(sum,encode(swapped?transpose(j):j));
      }
      return mul(sum,1/stabilizer.length);
    });
    for (const row of echelon(rows)) basis.push({label:names[row.findIndex(x=>x!==0)],tensor:decode(row)});
  }
  block(['Dx','Dy','Dz'],dm,j=>[j[1][2],j[2][0],j[0][1]]);
  block(['Γxx','Γyy','Γxy','Γxz','Γyz'],gamma,j=>[j[0][0],j[1][1],j[0][1],j[0][2],j[1][2]]);
  return basis;
}
// Project the nine independent entries, including time reversal. The
// rotations of two pseudospins need not be the same even within an orbit.
function projected_basis(stabilizer,ta,tb,letter) {
  const rows=identity.flat().map((_,i)=>{
    const trial=mat(Array.from({length:9},(_,k)=>Number(k===i)));
    const even=mat(mul(add(trial.flat(),carry(ta,trial,tb).flat()),.5));
    let sum=Array(9).fill(0);
    for (const op of stabilizer) {
      const image=transform_tensor(op,even);
      sum=add(sum,(op.swapped?transpose(image):image).flat());
    }
    return mul(sum,1/stabilizer.length);
  });
  return echelon(rows).map(row=>{
    const i=row.findIndex(x=>x!==0);
    return {label:letter+'xyz'[Math.floor(i/3)]+'xyz'[i%3],tensor:mat(row),initial:0};
  });
}
function analyse({a,b,shift},ops) {
  const ref={a,b,shift},pseudo=!!(ops[0].tau?.[a]||ops[0].tau?.[b]);
  const members=new Map(),stabilizer=[],key=M.key(ref);
  members.set(key,{link:ref,R:identity});
  for (const op of ops) {
    const link=transform(ref,op),id=M.key(link);
    const map=pseudo?{left:spin_map(op,a),right:spin_map(op,b)}:{R:op.spin_rotation??op.R};
    if (!members.has(id)) members.set(id,{link,...map});
    if (key===id) stabilizer.push({...map,swapped:ref.a!==link.a||!same(ref.shift,link.shift)});
  }
  const basis=pseudo?projected_basis(stabilizer,time_map(ops[0],a),time_map(ops[0],b),'J'):allowed(stabilizer);
  return {ref,basis,pseudo,members:[...members.values()]};
}
function imageBasis({basis,members},index) {
  const member=members[index];
  // Clean roundoff on the dimensionless coefficients, never on an energy.
  return basis.map(({label,tensor})=>[label,transform_tensor(member,tensor).flat().map(clean)]);
}
function evaluate(analysis,values) {
  ensure(Array.isArray(values)&&values.length===analysis.basis.length&&values.every(Number.isFinite),'Check the independent exchange parameters.');
  const links=analysis.members.map(({link},index)=>{
    const basis=imageBasis(analysis,index);
    const J=mat(basis.reduce((v,[,b],i)=>add(v,mul(b,values[i])),Array(9).fill(0)));
    ensure(J.every(M.triple),'The exchange tensor exceeds the numerical range.');
    return {...link,J};
  });
  return {J:links[0].J,links};
}

const cache=new WeakMap();
// Generic spins have a symmetric Cartesian moment tensor R g Rᵀ.
// A doublet instead intertwines the axial-vector and pseudospin actions.
// Keep the laboratory field on the left, and compose U only on export
// to the expanded site frame.
function moment_action(m,op,ref) {
  if (!op.tau?.[ref]) return {R:op.R};
  const U=m.spin_axes||identity;
  return {left:proper(op.R),right:carry(U,spin_map(op,ref),U)};
}
function moment_basis(m,orbit) {
  const ref=m.sites.findIndex(s=>s.orbit===orbit);
  const ops=context(m).filter(op=>op.sites[ref].i===ref);
  if (ops[0].tau?.[ref]) {
    const U=m.spin_axes||identity;
    return projected_basis(ops.map(op=>moment_action(m,op,ref)),odd,carry(U,time_map(ops[0],ref),U),'g');
  }
  const names=['xx','yy','zz','xy','xz','yz'];
  const unpack=([a,b,c,d,e,f])=>[[a,d,e],[d,b,f],[e,f,c]];
  const rows=names.map((_,i)=>{
    const trial=unpack(names.map((_,j)=>Number(i===j)));
    let sum=Array(6).fill(0);
    for (const {R} of ops) {
      const [[a,d,e],[,b,f],[,,c]]=rotate(R,trial);
      sum=add(sum,[a,b,c,d,e,f]);
    }
    return mul(sum,1/ops.length);
  });
  return echelon(rows).map(row=>{
    const k=row.findIndex(x=>x!==0);
    return {label:'g'+names[k],tensor:unpack(row),initial:Number(k<3)};
  });
}
function expand_moment(m,orbit,values) {
  const basis=moment_basis(m,orbit);
  ensure(Array.isArray(values)&&values.length===basis.length&&values.every(Number.isFinite),
    'Check the independent components of the site g tensor.');
  const ref=m.sites.findIndex(s=>s.orbit===orbit);
  const tensor=mat(basis.reduce((v,b,i)=>add(v,mul(b.tensor.flat(),values[i])),Array(9).fill(0)));
  const done=new Set();
  for (const op of context(m)) {
    const {i}=op.sites[ref];
    if (done.has(i)) continue;
    m.sites[i].frame=transform_tensor(moment_action(m,op,ref),tensor);
    done.add(i);
  }
}
function context(m) {
  if (!cache.has(m)) {
    const info=byModel(m),g=geometry(m.cell.dimension,info,m.symmetry.params,m.symmetry.setting);
    cache.set(m,mappings(m,g.ops));
    site_actions(m,cache.get(m));
  }
  return cache.get(m);
}
function available(m,shells) {
  const ops=context(m),used=new Set(m.groups.flatMap(g=>g.links.map(M.key))),out=[];
  for (const [i,s] of shells.entries()) for (const l of s.links) {
    if (used.has(M.key(l))) continue;
    const orbit=analyse(l,ops);
    for(const member of orbit.members) used.add(M.key(member.link));
    out.push({...orbit,shell:i+1,distance:s.distance});
  }
  return out;
}
function rebuild(m) {
  const d=m.cell.dimension,s=m.symmetry,info=byModel(m);
  ensure(info && Number.isInteger(s.number)&&Array.isArray(s.orbits)&&Array.isArray(s.terms),'Choose a valid symmetry group.');
  const g=geometry(d,info,s.params,s.setting);
  m.cell={dimension:d,vectors:g.vectors,...(m.cell.open?{open:m.cell.open}:{})};
  const prior=m.sites,shared=!M.local_fields(m)&&prior[0]?.field;
  // A recognized manual basis can interleave orbits or use sites outside
  // the primitive parallelepiped. Preserve the IDs and the bond gauge.
  const points=s.orbits.map(seed=>expand(d,info,g,seed));
  const count=points.reduce((n,row)=>n+row.length,0);
  m.sites=Array(count);
  let sequential=0;
  const names=new Set(s.orbits.flatMap(o=>o.members?.map(t=>t.name)||[]));
  for (const [orbit,row] of points.entries()) {
    const members=s.orbits[orbit].members;
    ensure(!members||members.length===row.length,'Check the saved site mapping.');
    for (const [i,p] of row.entries()) {
      const member=members?.[i],index=member?.index??sequential,shift=member?.shift||[0,0,0];
      sequential++;
      ensure(Number.isInteger(index)&&index>=0&&index<count&&!m.sites[index]&&M.triple(shift)&&
        shift.every(Number.isSafeInteger)&&!shift.slice(d).some(Boolean),'Invalid symmetry site mapping.');
      const site=M.site(index,add(p.position,shift));
      const base=String.fromCharCode(65+orbit%26)+(orbit>=26?'_'+(orbit+1)+'_':'')+(row.length>1?i+1:'');
      site.name=member?member.name:base;
      if (!member) for (let n=2;names.has(site.name);n++) site.name=base+'_'+n;
      names.add(site.name);
      site.order=prior[index]?.order||[0,0,1];
      site.field=prior[index]?.field||(shared?[...shared]:[0,0,0]);
      m.sites[index]={...site,orbit,offset:sub(p.offset,shift)};
    }
  }
  m.groups=[];
  M.validate(m);
  const ops=mappings(m,g.ops);
  cache.set(m,ops);
  site_actions(m,ops);
  for (const [i,orbit] of s.orbits.entries()) {
    if (orbit.g!==undefined) expand_moment(m,i,orbit.g);
    else if (orbit.doublet) expand_moment(m,i,project(moment_basis(m,i),identity));
  }
  if (m.spin_axes) for (const site of m.sites) site.frame=product(site.frame,m.spin_axes);
  for (const term of s.terms) {
    const {a,b,shift}=term.ref;
    ensure([a,b].every(i=>Number.isInteger(i)&&m.sites[i]) && M.triple(shift) && shift.every(Number.isSafeInteger),'Invalid reference bond.');
    // Follow the original pair if a free coordinate crosses a cell boundary.
    const ref={a,b,shift:add(shift,sub(m.sites[b].offset,m.sites[a].offset))};
    const analysis=analyse(ref,ops);
    m.groups.push({name:term.name,...evaluate(analysis,term.values)});
  }
  return M.validate(m);
}
function addExchange(m,analysis,name,values) {
  const {a,b,shift}=analysis.ref;
  const ref={a,b,shift:sub(shift,sub(m.sites[b].offset,m.sites[a].offset))};
  m.symmetry.terms.push({name,ref,values});
}
function removeOrbit(m,i) {
  const map=[];
  let count=0;
  m.sites=m.sites.filter((s,j)=>{
    if(s.orbit===i) return false;
    map[j]=count++;return true;
  });
  m.symmetry.orbits.splice(i,1);
  for (const o of m.symmetry.orbits) for (const member of o.members||[]) member.index=map[member.index];
  m.symmetry.terms=m.symmetry.terms.filter(({ref})=>{
    if (map[ref.a]==null||map[ref.b]==null) return false;
    ref.a=map[ref.a];ref.b=map[ref.b];return true;
  });
}
function create(d,number,spin=.5) {
  const info=tables[d][number];
  const symmetry={number,orbits:[],terms:[],params:defaults(d,info)};
  return rebuild({name:info.hm.replaceAll(' ', '')+' model',spin,units:1,
    cell:{dimension:d},symmetry,sites:[],groups:[]});
}
function detach(model,remember=false) {
  const m=M.clone(model);
  const op=context(model)[0];
  if (remember) m.source_symmetry=m.symmetry;
  delete m.symmetry;
  m.sites.forEach((s,i)=>{
    if (op.time?.[i]) s.time=op.time[i];
    delete s.orbit;delete s.offset;
  });
  const names=new Set(m.groups.map(g=>g.name));
  m.groups=m.groups.flatMap(g=>{
    const distinct=[];
    for(const {a,b,shift,J} of g.links) {
      let target=distinct.find(h=>h.J.every((row,i)=>row.every((x,j)=>x===J[i][j])));
      if (!target) {
        let name=g.name;
        if (distinct.length) {
          let i=2;
          while(names.has(name)) name=g.name+'_'+i++;
          names.add(name);
        }
        target={name,links:[],J};distinct.push(target);
      }
      target.links.push({a,b,shift});
    }
    return distinct;
  });
  return M.validate(m);
}
// Least-squares coefficients of a reference tensor in a new allowed
// subspace. Orthogonalize the small independent basis, retaining its
// coordinate transform. This also handles a completely forbidden tensor.
function project(basis,tensor) {
  const result=basis.map(()=>0),orthogonal=[];
  for (const [i,b] of basis.entries()) {
    let v=b.tensor.flat(),weights=basis.map((_,j)=>Number(i===j));
    for (const q of orthogonal) {
      const c=dot(v,q.v);
      v=sub(v,mul(q.v,c));weights=sub(weights,mul(q.weights,c));
    }
    const scale=1/norm(v);
    v=mul(v,scale);weights=mul(weights,scale);
    orthogonal.push({v,weights});
    const value=dot(v,tensor.flat());
    weights.forEach((w,j)=>result[j]+=value*w);
  }
  return result;
}
function set_doublet(m,i,key) {
  const orbit=m.symmetry.orbits[i],ref=m.sites.find(s=>s.orbit===i);
  const g=product(ref.frame,transpose(m.spin_axes||identity)),prior=m.groups,terms=m.symmetry.terms;
  if (key) orbit.doublet=key;else delete orbit.doublet;
  delete orbit.g;
  m.symmetry.terms=[];rebuild(m);
  orbit.g=project(moment_basis(m,i),g);
  for (const [k,term] of terms.entries()) {
    const l=prior[k].links[0];
    if (m.sites[l.a].orbit===i||m.sites[l.b].orbit===i)
      term.values=project(analyse(l,context(m)).basis,l.J);
  }
  m.symmetry.terms=terms;
  return rebuild(m);
}
return {lattice,primitive,apply,product,shifts,wrap,representative,centeringCount,spin_map,time_map,site_info,set_doublet,project,tables,centering,byModel,fields,defaults,fixed_gamma,parameter_slots,entry,create,expand,geometry,context,transform,analyse,available,imageBasis,evaluate,addExchange,removeOrbit,rebuild,detach,moment_basis};
})();
if (typeof module!=='undefined') module.exports=Symmetry;
