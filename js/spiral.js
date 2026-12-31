"use strict";
// One reference cell. q is stored in primitive turns, regardless of the
// pitch editor's display basis. The order and Hamiltonian stay in the lab.
const Spiral=(()=>{
  const M=typeof module!=='undefined'?require('./model.js'):Model;
  const {ensure,identity,dot,transpose,mul,periodic_axes}=M;
  const product=(a,b)=>a.map(row=>transpose(b).map(col=>dot(row,col)));
  const apply=(a,v)=>a.map(r=>dot(r,v));
  const mat=fn=>identity.map((row,i)=>row.map((x,j)=>fn(i,j,x)));
  const finite=v=>Array.isArray(v)&&v.length===3&&v.every(Number.isFinite);
  const eps=Number.EPSILON;
  function normal(axis) {
    ensure(finite(axis),'Enter three finite components for the spin-plane normal.');
    const scale=Math.max(...axis.map(Math.abs));
    ensure(scale>0,'Enter a nonzero normal for the spin plane.');
    return M.unit(axis.map(v=>v/scale));
  }
  function validate(m) {
    const s=m.spiral;
    ensure(s&&finite(s.q)&&s.q.every(x=>Number.isSafeInteger(Math.floor(x))),'Enter a finite pitch vector.');
    ensure(!s.spiral&&!s.parent,'Remove the current spiral before adding another.');
    ensure(['primitive','conventional','cartesian'].includes(s.basis??'primitive'),'Choose pitch coordinates.');
    const axes=periodic_axes(m.cell);
    ensure(axes.length,'A spiral needs a periodic direction.');
    ensure(s.q.every((x,i)=>axes.includes(i)||x===0),'Set the pitch along open directions to zero.');
    normal(s.axis);
  }
  // Same lifted, nearest-even convention as spinwaves/_rotation.py.
  function resolve(u,L,nearest,waypoint=false) {
    const lift=Math.ceil(u-.5),v=u-lift;
    let x=v*L;
    const half=Math.round(2*x)/2;
    // For a lifted waypoint, subtracting a large integer can lose a tie
    // (e.g. 4.1 on L=15). Compare the original input to the full midpoint.
    if (Math.abs(x-half)<=16*eps*Math.max(1,Math.abs(x)) ||
        (waypoint&&u===(lift*L+half)/L)) x=half;
    const lower=Math.floor(x);
    const step=(x-lower===.5&&lower%2===0)?lower:Math.round(x);
    const turn=nearest||Number.isInteger(x)?step/L:v;
    return {turn,steps:nearest?step:x,value:nearest?lift+turn:u,index:lift*L+step};
  }
  function law(m,p) {
    validate(m);
    const {q,axis}=m.spiral,n=normal(axis),[x,y,z]=n;
    const grid=p?[...M.grid_lengths(m,p),1,1].slice(0,3):[1,1,1];
    const policy=p?.spiral_q??'exact';
    ensure(['exact','nearest'].includes(policy),'Choose Exact or Nearest for the spiral pitch.');
    const values=q.map((u,i)=>resolve(u,grid[i],policy==='nearest'));
    const turns=values.map(v=>v.turn),steps=values.map(v=>v.steps);
    const cross=[[0,-z,y],[z,0,-x],[-y,x,0]],along=mat((i,j)=>n[i]*n[j]);
    const across=mat((i,j,d)=>d-along[i][j]);
    const active=turns.some(Boolean),half=turns.every(t=>Number.isInteger(2*t));
    const phase=d=>turns.reduce((sum,t,i)=>sum+(Number.isInteger(steps[i])?
      Number(BigInt(steps[i])*BigInt(d[i])%BigInt(grid[i]))/grid[i]:t*d[i]%1),0)%1;
    function at(d) {
      const a=phase(d);
      if (!a) return identity;
      const quarter=Number.isInteger(a*4);
      const cos=quarter?Math.round(Math.cos(2*Math.PI*a)):Math.cos(2*Math.PI*a);
      const sin=quarter?Math.round(Math.sin(2*Math.PI*a)):Math.sin(2*Math.PI*a);
      return mat((i,j)=>along[i][j]+cos*across[i][j]+sin*cross[i][j]);
    }
    const info={requested_q:q.slice(),effective_q:values.map(v=>v.value),axis:n,policy};
    return {n,cross,along,across,turns,steps,active,half,phase,at,grid,info};
  }
  // An ideal helix has a phase inside the reference cell as well as
  // between cells. Only an opted-in preset with intact phases follows q.
  function basis_sites(m,r) {
    const {requested_q,effective_q}=r.info;
    if (m.spiral.follow_basis!==true||!m.sites.length||
        requested_q.every((x,i)=>Math.abs(x-effective_q[i])<1e-14)) return m.sites;
    const origin=m.sites[0],spin=M.unit(origin.order);
    const axial=apply(r.along,spin),radial=apply(r.across,spin),tangent=apply(r.cross,spin);
    function order(site,q) {
      const a=2*Math.PI*dot(q,M.sub(site.position,origin.position));
      return axial.map((x,i)=>x+Math.cos(a)*radial[i]+Math.sin(a)*tangent[i]);
    }
    if (!m.sites.every(s=>M.norm(M.sub(M.unit(s.order),order(s,requested_q)))<1e-10)) return m.sites;
    r.info.follow_basis=true;
    return m.sites.map(s=>({...s,order:order(s,effective_q)}));
  }
  function periodic(m,p,r=law(m,p)) {
    ensure(!m.dipolar?.enabled,'Turn off dipolar interactions in Exchanges or remove the spiral.');
    const basis=basis_sites(m,r);
    if (!r.active) return {...m,sites:basis,spiral:undefined};
    const gen=r.half?r.at(identity[r.turns.findIndex(Boolean)]):r.cross;
    const max=a=>Math.max(...a.flat().map(Math.abs));
    const sites=basis.map(s=>{
      const field=apply(transpose(s.frame),s.field);
      ensure(max(apply(r.cross,field))<=128*eps*max(field),
        'The effective field at '+s.name+' must be parallel to the spiral normal. Check Field and the g tensor in Sites.');
      return {...s,frame:identity,field};
    });
    // Studio guarantees unique undirected links. Each directed transpose
    // is created by Model.native after applying J U_d, never before.
    const groups=[];
    for (const {group,link,J,onsite} of M.interactions(m)) {
      const a=product(J,gen),b=product(gen,J);
      const label=onsite?'Single-ion tensor at '+sites[link.a].name:'Exchange '+group.name;
      ensure(max(mat((i,j)=>a[i][j]-b[i][j]))<=128*eps*max(J),
        label+' changes under the spiral. Edit the tensor in '+(onsite?'Sites':'Exchanges')+' or change the spin plane or pitch.');
      if (!onsite) groups.push({name:'J'+(groups.length+1),J:product(J,r.at(link.shift)),links:[link]});
    }
    return {...m,spiral:undefined,symmetry:undefined,sites,groups};
  }
  function sectors(m,p,r=law(m,p)) {
    if (!r.active) return [];
    const moments=p.observable==='dynamic'||!p.observable||p.moments!==false;
    const rows=[];
    for (const h of r.half?[0,1]:[0,1,-1]) {
      const f=r.half?1:.5;
      const re=h?mat((i,j)=>f*r.across[i][j]):r.along;
      const im=mat((i,j)=>r.half?0:-.5*h*r.cross[i][j]);
      let visible=false;
      const blocks=m.sites.map(s=>{
        const g=moments?s.frame:identity,a=product(g,re),b=product(g,im);
        return a.flatMap((row,i)=>row.flatMap((v,j)=>{
          const bound=g[i].reduce((t,x,k)=>t+Math.abs(x)*Math.hypot(re[k][j],im[k][j]),0);
          if (Math.hypot(v,b[i][j])>16*eps*bound) visible=true;
          return [v,b[i][j]];
        }));
      });
      if (h&&!visible) continue;
      rows.push({shift:r.steps.map(x=>h*x),blocks});
    }
    return rows;
  }
  function prepare(m,p,scan=false) {
    ensure(!p.domains,'Choose a single domain before adding a spiral.');
    const r=law(m,p),periodicModel=periodic(m,p,r);
    const rows=scan?[]:sectors(m,p,r);
    for (const row of rows) for (const [i,x] of row.shift.entries())
      ensure(Number.isInteger(x),'Missing rotating momentum along '+'abc'[i]+' ('+Number(x.toPrecision(7))+
        ' grid steps). Use a compatible grid or choose Nearest.');
    return {periodic:periodicModel,sectors:rows,info:r.info};
  }
  return {validate,normal,law,periodic,sectors,prepare,apply,
    waypoint:(u,L)=>resolve(u,L,true,true).index};
})();
if (typeof module!=='undefined') module.exports=Spiral;
