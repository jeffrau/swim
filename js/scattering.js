"use strict";
function defaultPlan(id) {
  const path=['fcc','diamond','pyrochlore'].includes(id)?
    [['Γ',0,0,0],['X',.5,0,.5],['L',.5,.5,.5],['Γ',0,0,0]]:
    id==='bcc'?[['Γ',0,0,0],['H',-.5,.5,.5],['N',.5,0,0],['Γ',0,0,0]]:
    id==='hexagonal'?[['Γ',0,0,0],['M',.5,0,0],['K',1/3,1/3,0],['Γ',0,0,0]]:
    ['honeycomb','triangular','kagome'].includes(id)?
    [['Γ',0,0,0],['M',.5,0,0],['K',2/3,1/3,0],['Γ',0,0,0]]:
    ['chain','ladder'].includes(id)?[['Γ',0,0,0],['X',.5,0,0],['Γ',1,0,0]]:
    [['Γ',0,0,0],['X',.5,0,0],['M',.5,.5,0],['Γ',0,0,0]];
  return {spin:.5,kind:'path',mode:'inelastic',channel:'neutron',path,count:13,
    plane:{origin:[0,0,0],u:[1,0,0],v:[0,1,0],min:-2,max:2,n:161},
    powder:{min:.1,max:7,n:180,angles:256},cells:7,lo:0,hi:id==='honeycomb'?2.6:5,nw:200,delta:.035,L:id==='honeycomb'?36:6};
}

function change_geometry(plan,kind) {
  if (kind===plan.kind) return plan;
  const {path_mode,...next}=plan;
  if (kind==='path') return {...next,kind,mode:path_mode||'inelastic'};
  return {...next,kind,mode:'elastic',path_mode:plan.kind==='path'?plan.mode:path_mode||'inelastic'};
}

// Plan coordinates use the primitive reciprocal basis in cycles per cell.
// Transverse elastic coordinates use the model's Cartesian embedding.
function validatePlan(p) {
  const {ensure,triple,cross,norm}=Model;
  const bounded=(x,lo,hi)=>Number.isInteger(x)&&x>=lo&&x<=hi;
  ensure(Number.isFinite(p.spin)&&p.spin>0,'Spin length must be positive.');
  ensure(['path','plane','powder'].includes(p.kind) && ['neutron','trace'].includes(p.channel)
    && ['elastic','inelastic'].includes(p.mode),'Choose a measurement and a projection.');
  ensure(p.mode==='elastic'||p.kind==='path','Inelastic runs currently support momentum paths.');
  ensure(p.path_mode===undefined || ['elastic','inelastic'].includes(p.path_mode),'Invalid path scattering mode.');
  ensure(Array.isArray(p.path) && p.path.length>=2 && p.path.length<=100 &&
    p.path.every(v=>Array.isArray(v)&&typeof v[0]==='string'&&v[0].length<=20&&triple(v.slice(1))),
    'Use 2 to 100 labelled waypoints.');
  ensure(bounded(p.count,2,1001),'Use 2 to 1,001 points per segment.');
  const {origin,u,v,min,max,n}=p.plane;
  ensure([origin,u,v].every(triple) && norm(cross(u,v))>1e-10,'Choose independent plane directions.');
  ensure(Number.isFinite(max-min) && max>min && bounded(n,2,501),'Choose increasing plane limits and 2 to 501 points per axis.');
  const powder=p.powder;
  ensure(Number.isFinite(powder.max-powder.min) && powder.max>powder.min && powder.min>=0 &&
    bounded(powder.n,2,1000)&&bounded(powder.angles,8,4096),'Use increasing nonnegative |Q| limits, 2–1,000 points and 8–4,096 directions.');
  ensure(bounded(p.cells,1,500),'Use 1 to 500 cells per periodic direction.');
  ensure(bounded(p.L,1,256)&&bounded(p.nw,2,2048)&&Number.isFinite(p.hi-p.lo)&&p.hi>p.lo&&
    Number.isFinite(p.delta)&&p.delta>0,'Use L from 1 to 256, 2–2,048 energy points, increasing energy limits and positive broadening.');
  return p;
}
function reciprocalPoint(m,hkl) {
  return Model.cartesian({vectors:Model.reciprocal(m.cell)},hkl);
}
function pathSamples(m,p) {
  const {norm,add,sub,mul,ensure}=Model;
  const discrete=p.mode==='inelastic';
  function gcd(a,b) { return b===0?Math.abs(a):gcd(b,a%b); }
  const way=p.path.map(row=>{
    const coords=row.slice(1);
    if (!discrete) return coords;
    ensure(!coords.slice(m.cell.dimension).some(Boolean),'Use zero for nonperiodic directions on a solver path.');
    const grid=mul(coords,p.L);
    ensure(grid.every(x=>Math.abs(x-Math.round(x))<1e-8 && Math.abs(x)<=1e6),
      'A waypoint is off the solver grid. Choose L divisible by every coordinate denominator.');
    return grid.map(Math.round);
  });
  const points=[],x=[],ticks=[];
  let start=0;
  way.slice(1).forEach((to,i)=>{
    const from=way[i],d=sub(to,from);
    const length=norm(reciprocalPoint(m,d))*(2*Math.PI/m.units)/(discrete?p.L:1);
    ensure(length>1e-10 && Number.isFinite(length),'Successive waypoints must differ.');
    ticks.push([p.path[i][0],start]);
    const count=discrete?d.reduce(gcd):p.count-1;
    ensure(points.length+count<100001,'This path has too many samples. Reduce the grid or path length.');
    for (let k=0;k<count;k++) {
      const q=add(from,mul(d,k/count));
      points.push(discrete?q.map(Math.round):q);x.push(start+length*k/count);
    }
    start+=length;
  });
  points.push(way.at(-1));x.push(start);ticks.push([p.path.at(-1)[0],start]);
  return {points,x,ticks};
}
function elasticIntensity(m,p) {
  const {dot,unit,mul,norm}=Model;
  const sites=m.sites.map(s=>{
    const direction=unit(s.order);
    return {moment:mul(s.frame.map(row=>dot(row,direction)),p.spin),r:s.position};
  });
  const twoPi=2*Math.PI;
  return hkl=>{
    // Squared finite lattice sum divided by the square of the number of cells.
    let shape=1;
    for(let k=0;k<m.cell.dimension;k++) {
      const phase=Math.PI*(hkl[k]-Math.round(hkl[k]));
      if (Math.abs(phase)>1e-10) shape*=(Math.sin(p.cells*phase)/(p.cells*Math.sin(phase)))**2;
    }
    const q=reciprocalPoint(m,hkl),qhat=norm(q)>1e-12?unit(q):[1,0,0];
    const re=[0,0,0],im=[0,0,0];
    for (const {moment,r} of sites) {
      const angle=twoPi*dot(hkl,r),c=Math.cos(angle),s=Math.sin(angle);
      for (let k=0;k<3;k++) {re[k]+=moment[k]*c;im[k]+=moment[k]*s;}
    }
    const total=dot(re,re)+dot(im,im);
    const along=p.channel==='neutron'?dot(qhat,re)**2+dot(qhat,im)**2:0;
    return Math.max(0,total-along)*shape;
  };
}
const spaced=(lo,hi,n)=>Array.from({length:n},(_,i)=>lo+(hi-lo)*i/(n-1));
function planePoint(plane,x,y) {
  return plane.origin.map((q,i)=>q+x*plane.u[i]+y*plane.v[i]);
}
async function elasticRun(m,p,progress) {
  const intensity=elasticIntensity(m,p);
  const data=[];
  if (p.kind==='path') {
    const path=pathSamples(m,p);
    for (const q of path.points) {
      data.push(intensity(q));
      if (data.length%32===0 || data.length===path.points.length) await progress(data.length,path.points.length);
    }
    return {...path,data};
  }
  if (p.kind==='plane') {
    const {min,max,n}=p.plane;
    const x=spaced(min,max,n);
    for (const y of x) {
      for (const u of x) {
        data.push(intensity(planePoint(p.plane,u,y)));
        if (data.length%128===0 && data.length%n!==0) await progress(data.length,n*n);
      }
      await progress(data.length,n*n);
    }
    return {data,x,y:x};
  }
  const {min,max,n,angles}=p.powder;
  // Equal-weight Fibonacci directions on each sphere, in Cartesian space.
  const dirs=Array.from({length:angles},(_,i)=>{
    const z=1-2*(i+.5)/angles, r=Math.sqrt(1-z*z),phi=i*Math.PI*(3-Math.sqrt(5));
    return m.cell.vectors.map(v=>Model.dot(v,[r*Math.cos(phi),r*Math.sin(phi),z])*m.units/(2*Math.PI));
  });
  const x=spaced(min,max,n);
  for (const q of x) {
    let sum=0;
    for (let j=0;j<angles;j++) {
      sum+=intensity(Model.mul(dirs[j],q));
      if ((j+1)%128===0 && j+1<angles) await progress(data.length*angles+j+1,n*angles);
    }
    data.push(sum/angles);await progress(data.length*angles,n*angles);
  }
  return {data,x};
}
async function spectrumRun(m,p,job,progress) {
  const {ensure}=Model;
  ensure(typeof SpinWaveSolver!=='undefined','The solver bundle is missing. Elastic calculations are available offline.');
  const path=pathSamples(m,p);
  const {L,lo,hi,nw,delta}=p;
  ensure(m.sites.length<=8 && m.groups.reduce((n,g)=>n+g.links.length,0)<=2048,
    'This WebAssembly build accepts at most eight sites and 2,048 bond pairs.');
  ensure(path.x.length*nw<=2000000,'Reduce the path or the energy sample count to keep the plot below two million values.');
  const worker=new SpinWaveSolver({custom:Model.native(m),S:p.spin,L,lo,hi,nw,delta});
  job.worker=worker;
  const channels=Array.from({length:4},()=>new Float64Array(path.x.length*nw));
  let y;
  try {
    for (const [i,q] of path.points.entries()) {
      const point=await worker.point(q);
      y=point.ws;
      point[p.channel].forEach((row,j)=>row.forEach((value,k)=>channels[j][k*path.x.length+i]=value));
      await progress(i+1,path.points.length);
    }
  } finally {worker.close();}
  return {...path,channels,y};
}
// Map raw intensities onto the plot. Keep the signed mixed channel continuous
// through zero and invert the mapping for tick labels in the original units.
function intensity_scale(peak,logarithmic,signed,decades) {
  const span=decades*Math.LN10,range=Math.expm1(span);
  function position(value) {
    const v=Math.min(1,Math.max(signed?-1:0,value/peak));
    if (!logarithmic) return v;
    if (signed) return Math.sign(v)*Math.log1p(Math.abs(v)*range)/span;
    return v>0?Math.max(0,1+Math.log(v)/span):0;
  }
  function intensity(t) {
    if (!logarithmic) return t*peak;
    if (signed) return Math.sign(t)*peak*(Math.expm1(Math.abs(t)*span)/range);
    return peak*Math.exp((t-1)*span);
  }
  return {position,intensity};
}
if (typeof module!=='undefined') module.exports={defaultPlan,change_geometry,validatePlan,pathSamples,elasticIntensity,elasticRun,spectrumRun,intensity_scale};
