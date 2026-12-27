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
  // Leave room above the easy-axis starter bands. A custom Hamiltonian
  // keeps the user's requested range when they change an exchange.
  const hi=({chain:2.5,ladder:4,honeycomb:2.5,kagome:4,diamond:3,cubic:7,bcc:10,fcc:10,hexagonal:8})[id]??5;
  return {spin:.5,kind:'path',mode:'inelastic',channel:'neutron',path,count:13,
    plane:{origin:[0,0,0],u:[1,0,0],v:[0,1,0],min:-2,max:2,n:161},
    powder:{min:.1,max:7,n:180,angles:256},cells:7,lo:0,hi,nw:200,delta:.035,L:id==='honeycomb'?36:['fcc','diamond','pyrochlore','bcc'].includes(id)?8:6};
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
  const bounded=(x,lo,hi=Number.MAX_SAFE_INTEGER)=>Number.isSafeInteger(x)&&x>=lo&&x<=hi;
  ensure(Number.isFinite(p.spin)&&p.spin>0,'Spin length must be positive.');
  ensure(p.pinning===undefined || (Number.isFinite(p.pinning)&&p.pinning>=0),'Pinning must be a nonnegative energy.');
  // Display settings are local to the viewer. New calculations start linear.
  delete p.intensity;
  ensure(['path','plane','powder'].includes(p.kind) && ['neutron','trace'].includes(p.channel)
    && ['elastic','inelastic'].includes(p.mode),'Choose a measurement and a projection.');
  ensure(p.mode==='elastic'||p.kind==='path','Inelastic runs currently support momentum paths.');
  ensure(p.path_mode===undefined || ['elastic','inelastic'].includes(p.path_mode),'Invalid path scattering mode.');
  ensure(Array.isArray(p.path) &&
    p.path.every(v=>Array.isArray(v)&&typeof v[0]==='string'&&v[0].length<=20&&triple(v.slice(1))),
    'Use a label and three coordinates for each waypoint.');
  ensure(bounded(p.count,2),'Use at least two points on the longest segment.');
  const {origin,u,v,min,max,n}=p.plane;
  ensure([origin,u,v].every(triple) && norm(cross(u,v))>1e-10,'Choose independent plane directions.');
  ensure(Number.isFinite(max-min) && max>min && bounded(n,2),'Choose increasing plane limits and at least two points per axis.');
  const powder=p.powder;
  ensure(Number.isFinite(powder.max-powder.min) && powder.max>powder.min && powder.min>=0 &&
    bounded(powder.n,2)&&bounded(powder.angles,1),'Use increasing nonnegative |Q| limits, at least two radii and a positive number of directions.');
  ensure(bounded(p.cells,1),'Use a positive integer number of cells per periodic direction.');
  ensure(bounded(p.L,1,256),'The WebAssembly solver accepts integer grid lengths from 1 to 256.');
  ensure(bounded(p.nw,2,2048),'The WebAssembly worker allocates the full frequency tensor at each Q. It accepts 2 to 2,048 energy points.');
  ensure(Number.isFinite(p.hi-p.lo)&&p.hi>p.lo&&Number.isFinite(p.delta)&&p.delta>0,
    'Use increasing energy limits and positive broadening.');
  return p;
}
function reciprocalPoint(m,hkl) {
  return Model.cartesian({vectors:Model.reciprocal(m.cell)},hkl);
}
// Bounds in the shipped web/bridge.cpp, independent of plot resolution.
function grid_bounds(m) {
  const n=m.sites.length,d=m.cell.dimension;
  return [
    {name:'grid length',cap:256,count:L=>L},
    {name:'grid tables',cap:262144,count:L=>L**d*n**2,power:2},
    {name:'two-magnon residues',cap:2000000,count:L=>L**d*n**4,power:4}
  ];
}
function max_grid(m) {
  if (!m.sites.length || m.sites.length>8 || m.groups.reduce((count,g)=>count+g.links.length,0)>2048) return 0;
  const bounds=grid_bounds(m);
  let L=bounds[0].cap;
  while (L>0 && bounds.some(b=>b.count(L)>b.cap)) L--;
  return L;
}
function check_grid(m,p) {
  const max=max_grid(m);
  Model.ensure(m.sites.length,'Add a site to the model first.');
  Model.ensure(max,'This WebAssembly build accepts at most eight sites and 2,048 bond pairs.');
  if (p.L>max) {
    const bound=grid_bounds(m).find(b=>b.count(max+1)>b.cap);
    throw Error('The browser worker allows up to L = '+max+' for this cell. At L = '+p.L+
      ' the size estimate for '+bound.name+' is '+bound.count(p.L).toLocaleString('en-US')+
      ', above the cap of '+bound.cap.toLocaleString('en-US')+'.');
  }
}
// One budget for sampled numbers across all geometries. Excludes browser
// objects, renderer, exports and the solver's own working memory.
function check_samples(values) {
  const mib=values*Float64Array.BYTES_PER_ELEMENT/(1024*1024);
  Model.ensure(mib<=64,'This sampling needs about '+Math.ceil(mib).toLocaleString()+
    ' MiB for numeric arrays. Studio allows up to 64 MiB per result to keep the browser responsive. Reduce the sampling.');
}
function path_layout(m,p) {
  const {norm,sub,mul,ensure}=Model;
  ensure(p.path.length>=2,'Choose at least two waypoints.');
  const discrete=p.mode==='inelastic';
  function gcd(a,b) { return b===0?Math.abs(a):gcd(b,a%b); }
  const way=p.path.map(row=>{
    const coords=row.slice(1);
    if (!discrete) return coords;
    ensure(!coords.slice(m.cell.dimension).some(Boolean),'Use zero for nonperiodic directions on a solver path.');
    const grid=mul(coords,p.L);
    ensure(grid.every(x=>Math.abs(x)<=1e6),'Each solver grid index must be within ±1,000,000.');
    ensure(grid.every(x=>Math.abs(x-Math.round(x))<1e-8),
      'A waypoint is off the solver grid. Choose L divisible by every coordinate denominator.');
    return grid.map(Math.round);
  });
  // Match the plotting scripts in Cartesian Q space. Preserve lifted Q
  // across zone boundaries, including equivalent but distinct Γ points.
  const vectors=Model.reciprocal(m.cell);
  const factor=2*Math.PI/m.units/(discrete?p.L:1);
  const length=v=>norm(Model.cartesian({vectors},v))*factor;
  const lengths=way.slice(1).map((to,i)=>length(sub(to,way[i])));
  const longest=lengths.reduce((a,b)=>Math.max(a,b),0);
  const intervals=lengths.map((l,i)=>{
    ensure(l>1e-10 && Number.isFinite(l),'Successive waypoints must differ.');
    return discrete?sub(way[i+1],way[i]).reduce(gcd):Math.max(1,Math.round((p.count-1)*l/longest));
  });
  const count=intervals.reduce((a,b)=>a+b,1);
  check_samples(count*(4+(discrete?4*p.nw+m.sites.length+2:1))+(discrete?p.nw:0));
  return {way,discrete,length,intervals,count};
}
function check_elastic(p) {
  if (p.kind==='plane') check_samples(p.plane.n**2+p.plane.n);
  if (p.kind==='powder') check_samples(2*p.powder.n+3*p.powder.angles);
}
function pathSamples(m,p,layout=path_layout(m,p)) {
  const {add,mul,sub}=Model;
  const {way,discrete,length,intervals}=layout;
  const points=[],ticks=[],x=[0];
  function append(q) {
    if (points.length) x.push(x.at(-1)+length(sub(q,points.at(-1))));
    points.push(q);
  }
  append(way[0]);ticks.push([p.path[0][0],0]);
  way.slice(1).forEach((to,i)=>{
    const from=way[i],d=sub(to,from),count=intervals[i];
    for (let k=1;k<count;k++) {
      const q=add(from,mul(d,k/count));
      append(discrete?q.map(Math.round):q);
    }
    append(to);
    ticks.push([p.path[i+1][0],x.at(-1)]);
  });
  return {points,x,ticks};
}
// Boundaries of constant-intensity columns, clipped at the path ends.
function distance_edges(x) {
  return [x[0],...x.slice(1).map((v,i)=>(x[i]+v)/2),x.at(-1)];
}
function axis_ticks(lo,hi,count=6) {
  const step=(hi-lo)/count,base=10**Math.floor(Math.log10(step));
  const delta=base*[1,2,2.5,5,10].find(n=>base*n>=step*(1-1e-12));
  const first=Math.ceil(lo/delta-1e-9);
  const ticks=[];
  for (let i=0;i<=count+1;i++) {
    const tick=(first+i)*delta;
    if (tick>hi+delta*1e-9) break;
    ticks.push(Number(tick.toPrecision(12)));
  }
  return ticks;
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
  check_elastic(p);
  if (p.kind==='path') {
    const data=[];
    const path=pathSamples(m,p);
    for (const q of path.points) {
      data.push(intensity(q));
      if (data.length%32===0 || data.length===path.points.length) await progress(data.length,path.points.length);
    }
    return {...path,data};
  }
  if (p.kind==='plane') {
    const {min,max,n}=p.plane;
    const x=spaced(min,max,n),data=new Float64Array(n*n);
    let index=0;
    for (const y of x) for (const u of x) {
      data[index++]=intensity(planePoint(p.plane,u,y));
      if (index%128===0 || index===n*n) await progress(index,n*n);
    }
    return {data,x,y:x};
  }
  const {min,max,n,angles}=p.powder;
  // Equal-weight Fibonacci directions on each sphere, in Cartesian space.
  const dirs=new Float64Array(3*angles);
  for (let i=0;i<angles;i++) {
    const z=1-2*(i+.5)/angles, r=Math.sqrt(1-z*z),phi=i*Math.PI*(3-Math.sqrt(5));
    const v=[r*Math.cos(phi),r*Math.sin(phi),z];
    for (let k=0;k<3;k++) dirs[3*i+k]=Model.dot(m.cell.vectors[k],v)*m.units/(2*Math.PI);
    // Yield during setup without counting unevaluated directions.
    if ((i+1)%8192===0 && i+1<angles) await progress(0,0);
  }
  const x=spaced(min,max,n),data=new Float64Array(n);
  for (let i=0;i<n;i++) {
    const q=x[i];
    let sum=0;
    for (let j=0;j<angles;j++) {
      sum+=intensity([dirs[3*j]*q,dirs[3*j+1]*q,dirs[3*j+2]*q]);
      if ((j+1)%128===0 && j+1<angles) await progress(i*angles+j+1,n*angles);
    }
    data[i]=sum/angles;await progress((i+1)*angles,n*angles);
  }
  return {data,x};
}
// The standalone worker reads h = Fᵀ B / S. Implement the native solver's
// local longitudinal shift h += pinning * n on a calculation-only copy.
function spectrum_cell(m,p) {
  if (!p.pinning) return Model.native(m);
  const cell=Model.clone(m);
  for (const s of cell.sites) {
    let inverse_transpose;
    try {inverse_transpose=Model.reciprocal({vectors:s.frame});}
    catch {throw Error('Order pinning requires invertible site frames. Check site '+s.name+'.');}
    const n=Model.unit(s.order);
    const shift=inverse_transpose.map(row=>Model.dot(row,n)*p.pinning*p.spin);
    s.field=Model.add(s.field,shift);
  }
  return Model.native(cell);
}
async function spectrumRun(m,p,job,progress) {
  const {ensure}=Model;
  ensure(typeof SpinWaveSolver!=='undefined','The solver bundle is missing. Elastic calculations are available offline.');
  check_grid(m,p);
  const path=pathSamples(m,p);
  const {L,lo,hi,nw,delta}=p;
  const worker=new SpinWaveSolver({custom:spectrum_cell(m,p),S:p.spin,L,lo,hi,nw,delta});
  job.worker=worker;
  const channels=Array.from({length:4},()=>new Float64Array(path.x.length*nw));
  const modes=Array.from({length:m.sites.length},()=>new Float64Array(path.x.length));
  const edges=[new Float64Array(path.x.length),new Float64Array(path.x.length)];
  let y;
  try {
    for (const [i,q] of path.points.entries()) {
      const point=await worker.point(q);
      y=point.ws;
      // Keep energies ordered at each Q. At crossings the lines indicate
      // the ordered eigenvalues, without claiming a particular eigenvector.
      const energies=Array.from(point.energies).sort((a,b)=>a-b);
      modes.forEach((branch,j)=>branch[i]=energies[j]);
      edges.forEach((edge,j)=>edge[i]=point.edges[j]);
      point[p.channel].forEach((row,j)=>row.forEach((value,k)=>channels[j][k*path.x.length+i]=value));
      await progress(i+1,path.points.length);
    }
  } finally {worker.close();}
  return {...path,channels,y,modes,edges};
}
// Use one vote per momentum, so a narrow divergent mode cannot set the
// brightness of the entire spectrum. Only the map uses these colour limits.
function colour_limits(data,columns,signed=false,first=0,end=data.length/columns) {
  const peaks=new Float64Array(columns);
  for (let j=first;j<end;j++) for (let i=0;i<columns;i++) {
    const v=data[j*columns+i];
    peaks[i]=Math.max(peaks[i],signed?Math.abs(v):v);
  }
  peaks.sort();
  const start=peaks.findIndex(v=>v>0);
  const peak=start<0?1:peaks[start+Math.floor(.6*(columns-start-1))];
  const top=Number(peak.toPrecision(3))||peak;
  return [signed?-top:0,top];
}
// Colour and tick positions share the same transform. The mixed channel
// crosses zero, so use a smooth symmetric log with a linear region near 0.
function intensity_scale(low,high,log,signed) {
  const knee=Math.max(Math.abs(low),Math.abs(high))*1e-4;
  const forward=!log?v=>v:signed?v=>Math.asinh(v/knee):Math.log;
  const inverse=!log?v=>v:signed?v=>Math.sinh(v)*knee:Math.exp;
  const base=forward(low),span=forward(high)-base;
  return {
    position:v=>v<=low?0:v>=high?1:(forward(v)-base)/span,
    tick:t=>t===0?low:t===1?high:inverse(base+t*span)
  };
}

// Use a shared vertical scale while stepping along Q. If a few columns
// have exceptionally large peaks, keep the other traces readable. Passing
// a column explicitly fits that one trace, including its full signed range.
function cut_limits(arrays,columns,first,end,column=null) {
  const n=column===null?columns:1;
  const up=new Float64Array(n),down=new Float64Array(n);
  for (const a of arrays) for (let k=first;k<end;k++) {
    const base=k*columns+(column??0);
    for (let i=0;i<n;i++) {
      const v=a[base+i];
      if (v>up[i]) up[i]=v;
      if (-v>down[i]) down[i]=-v;
    }
  }
  function bound(peaks) {
    peaks.sort();
    const start=peaks.findIndex(v=>v>0);
    if (start<0) return 0;
    const typical=peaks[start+Math.floor(.85*(n-1-start))];
    const peak=peaks[n-1]>2*typical?typical:peaks[n-1];
    const unit=10**(Math.floor(Math.log10(peak))-1);
    return Number((Math.ceil(1.05*peak/unit)*unit).toPrecision(3));
  }
  const lower=bound(down),upper=bound(up);
  if (!lower && !upper) return [0,1];
  return [lower>upper*1e-10?-lower:0,upper];
}
if (typeof module!=='undefined') module.exports={intensity_scale,cut_limits,defaultPlan,change_geometry,validatePlan,max_grid,check_grid,check_elastic,path_layout,pathSamples,distance_edges,axis_ticks,elasticIntensity,elasticRun,spectrum_cell,spectrumRun,colour_limits};
