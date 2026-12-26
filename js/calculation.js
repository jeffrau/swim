"use strict";
let running=null, contribution=0, palette='ember', contrast=1, probe;
let intensity_mode='linear',decades=4;
const geometries={path:'Momentum path',plane:'Momentum plane',powder:'Powder average'};
const channels=['Total','TT','LL','TL'];
const projections={neutron:'Unpolarized neutrons',trace:'Spin trace'};
const labels={path:'Path',plane:'Plane',powder:'Powder'};
const rangeFields=(label,low,high,a,b)=>field(label,'<span class="inline">'+num(low,a,label+' minimum')+' to '+num(high,b,label+' maximum')+'</span>');
function precisionNote(m,p) {
  if (p.mode!=='inelastic' || p.L>4 || m.cell.dimension!==3 || m.sites.length!==4 ||
      p.lo>.01 || p.hi<=0) return '';
  // Custom models have no material identifier. Warn for the matching grid and
  // geometry without assuming that the current couplings are Thompson's.
  try {
    if (!pathSamples(m,p).points.some(q=>q.every(i=>i%p.L===0))) return '';
  } catch {return '';}
  return '<p class="error">On small grids, Thompson tests found TT precision differences near Γ below 0.01 meV. Check this region against a reference before interpreting it.</p>';
}
function samples(m,p) {
  if (p.kind==='path') return plural(pathSamples(m,p).x.length,'momentum point');
  if (p.kind==='plane') return p.plane.n+' × '+p.plane.n+' points';
  return p.powder.n+' radii · '+p.powder.angles+' directions';
}
function measurePanel() {
  const p=plan, dynamic=p.mode==='inelastic';
  const mode=field('Scattering',choose('mode',[['inelastic','Inelastic spectrum'],['elastic','Elastic']],p.mode,'Scattering'));
  let html=block('Measurement',(p.kind==='path'?mode:'<p class="hint">Elastic scattering from the specified spin order.</p>')+
    field('Projection',choose('channel',Object.entries(projections),p.channel,'Projection'))+
    field('Spin length <i>S</i>',num('spin',p.spin,'Spin length')));
  if (p.kind==='path') {
    const rows=p.path.map(([name,...point],i)=>'<div class="path-row">'+textBox('path.'+i+'.0',name,'Label '+(i+1),20)+
      point.map((v,j)=>num('path.'+i+'.'+(j+1),v,'Point '+(i+1)+' '+'hkl'[j])).join('')+
      tool('remove:'+i,'close','Remove point '+(i+1),p.path.length<=2)+'</div>').join('');
    html+=block('Waypoints','<p class="hint">Primitive reciprocal coordinates</p>'+
      '<div class="path-row muted"><span>Label</span><i>h</i><i>k</i><i>l</i></div>'+rows+
      (dynamic?field('Grid length <i>L</i>',num('L',p.L,'Grid length'))+
        '<p class="hint">Each segment includes every grid point on the line. Shared corners count once.</p>':
        field('Points per segment',num('count',p.count,'Points per segment'))),plus('waypoint','Add point'));
  }
  if (p.kind==='plane') {
    const a=p.plane;
    html+=block('Plane in reciprocal space','<p class="hint">Origin and directions in the primitive reciprocal basis</p>'+
      axisLabels('hkl')+['origin','u','v'].map((k,i)=>vector('plane.'+k,a[k],['O','u','v'][i])).join('')+
      rangeFields('Both axes','plane.min','plane.max',a.min,a.max)+
      field('Points per axis',num('plane.n',a.n,'Points per axis')));
  }
  if (p.kind==='powder') {
    const a=p.powder;
    html+=block('Radial sampling',rangeFields('|Q| (Å⁻¹)','powder.min','powder.max',a.min,a.max)+
      field('Radial points',num('powder.n',a.n,'Radial points'))+
      field('Directions per point',num('powder.angles',a.angles,'Directions per point'))+
      '<p class="hint">Equal weights over a Fibonacci sphere. Increase the direction count to check convergence.</p>');
  }
  if (dynamic) html+=block('Energy',rangeFields('Range (meV)','lo','hi',p.lo,p.hi)+
    field('Energy points',num('nw',p.nw,'Energy points'))+field('Broadening δ (meV)',num('delta',p.delta,'Broadening'))+
    '<p class="hint">The WebAssembly solver uses the supplied order and exchanges. The upper energy limit is excluded.</p>');
  else html+=block('Finite crystal',field('Cells per periodic direction',num('cells',p.cells,'Calculation cells'))+
    '<p class="hint">Uses the current spin directions, spin length and site frames. No minimization or ion form factor is applied.</p>');
  return html+precisionNote(model,p);
}

function calculationInput(path,value) {
  if (workspace==='results') {
    if (path==='palette') palette=value;
    if (path==='contrast') {ensure(value>0 && value<=100,'Use a positive scale up to 100.');contrast=value;}
    if (path==='decades') {ensure(value>=1 && value<=12,'Choose a log range from 1 to 12 decades.');decades=value;}
    render();return;
  }
  const next=clone(plan);
  setValue(next,path,value);
  plan=validatePlan(next);persist();render();
}

function calculationAction(act,key) {
  switch (act) {
    case 'geometry':
      plan=change_geometry(plan,key);persist();return render();
    case 'intensity':intensity_mode=key;return render();
    case 'waypoint': {
      ensure(plan.path.length<100,'Use at most 100 waypoints.');
      const [,h,k,l]=plan.path.at(-1);
      plan=clone(plan);plan.path.push(['Q'+plan.path.length,h+.5,k,l]);persist();return render();
    }
    case 'remove':plan=clone(plan);plan.path.splice(Number(key),1);persist();return render();
    case 'run':return run();
    case 'stop':running.cancelled=true;running.worker?.close();return;
    case 'back':location.hash='model';return;
    case 'plan':location.hash='calculation';return;
    case 'channel':contribution=Number(key);return render();
    case 'csv':return saveCSV();
    case 'image':$('chart').toBlob(blob=>download(slug(result.model.name)+'-'+result.plan.kind+'.png',blob));return;
  }
}
function progress_bar() {
  return '<div class="run-progress"><div class="row"><span id="progress-label"></span><b id="percent"></b></div>'+
    '<progress id="progress" aria-label="Calculation progress"></progress></div>'+btn('stop','Stop','primary');
}
function show_progress(job) {
  const bar=$('progress');
  if (!bar) return;
  if (!job.total) {
    $('progress-label').textContent='Preparing calculation…';
    return;
  }
  bar.max=job.total;bar.value=job.done;
  $('percent').textContent=Math.floor(100*job.done/job.total)+'%';
  const unit=job.plan.kind==='powder'?'directions':'points';
  $('progress-label').textContent=job.done.toLocaleString()+' / '+job.total.toLocaleString()+' '+unit;
}
async function run() {
  if (running) return;
  ensure(model.sites.length,'Add a basis site before running.');
  const job={model:clone(model),plan:clone(plan),cancelled:false};
  running=job;render();
  let last=performance.now();
  async function progress(n,total) {
    if (!job.total || n===total || performance.now()-last>32) {
      job.done=n;job.total=total;show_progress(job);
      await new Promise(resolve=>setTimeout(resolve,0));
      last=performance.now();
    }
    if (job.cancelled) throw Error('Calculation stopped.');
  }
  try {
    await new Promise(resolve=>requestAnimationFrame(()=>setTimeout(resolve,0)));
    if (job.cancelled) throw Error('Calculation stopped.');
    const data=job.plan.mode==='inelastic' ? await spectrumRun(job.model,job.plan,job,progress) :
      await elasticRun(job.model,job.plan,progress);
    if (job.cancelled) throw Error('Calculation stopped.');
    result={model:job.model,plan:job.plan,...data};contribution=0;contrast=1;
    running=null;
    if (workspace==='calculation') location.hash='results';
    else {render();toast('Calculation complete. Open Results to inspect it.');}
  } catch(e) {
    running=null;render();
    if (!job.cancelled) message(e);else toast('Calculation stopped.');
  }
}
function showCalculation() {
  const planning=workspace==='calculation';
  const tabs=$('tabs'),panel=$('panel'),foot=$('foot');
  $('plot-tools').innerHTML='';
  $('readout').textContent='';
  tabs.innerHTML='';
  panel.inert=!!running && planning;
  if (planning) {
    tabs.innerHTML=Object.entries(labels).map(([k,label])=>btn('geometry:'+k,label,'',
      'aria-pressed="'+(plan.kind===k)+'" '+(running?'disabled':''))).join('');
    $('title').textContent=geometries[plan.kind];
    $('formula').textContent=model.name;
    let problem;
    try {
      $('counts').textContent=samples(model,plan);
      ensure(model.sites.length,'Add a site to the model first.');
    } catch (e) {problem=e;$('counts').textContent='Check inputs';message(e);}
    patch(panel,measurePanel());
    foot.innerHTML=running?progress_bar():
      btn('back','Back to model')+btn('run',icon('play')+' Run','primary',problem?'disabled':'');
    if (running) show_progress(running);
  } else if (!result) {
    $('title').textContent='Results';
    $('formula').textContent=model.name;
    $('counts').textContent='';
    panel.innerHTML=block('No results yet','<p>Choose a momentum path, plane or powder average in Calculation and run the model.</p>');
    foot.innerHTML=btn('plan','Plan calculation '+icon('arrow'),'primary');
  } else {
    const p=result.plan,dynamic=!!result.channels;
    const stale=JSON.stringify([model,plan])!==JSON.stringify([result.model,p]);
    $('title').textContent=dynamic?'Inelastic spectrum':p.kind==='plane'?'Elastic scattering map':'Elastic scattering';
    $('formula').textContent=result.model.name;
    $('counts').textContent=samples(result.model,p);
    $('plot-tools').innerHTML=btn('csv',icon('save')+' CSV')+btn('image',icon('save')+' PNG');
    panel.innerHTML=block('Calculation',
      (stale?'<p class="error">The model or plan has changed since this run.</p>':'')+precisionNote(result.model,p)+
      '<h3>'+esc(result.model.name)+'</h3><p>'+geometries[p.kind]+' · '+projections[p.channel]+'</p>'+
      '<p class="hint"><i>S</i> = '+fmt(p.spin)+' · '+samples(result.model,p)+'</p>'+
      (dynamic?'<p class="hint">L = '+p.L+' · '+p.nw+' energies · δ = '+p.delta+' meV</p>':
       '<p class="hint">'+p.cells+' cells per periodic direction. Intensity is normalized by the square of the cell count.</p>'))+
      (dynamic?block('Contribution',switches('channel',channels.map((s,i)=>[i,s]),contribution)+
        '<p class="hint">Total = TT + LL + TL. The mixed term can be negative.</p>'):'')+
      block('Intensity',switches('intensity',[['linear','Linear'],['log','Logarithmic']],intensity_mode)+
        (intensity_mode==='log'?field('Range in decades',num('decades',decades,'Range in decades'))+
          (dynamic&&contribution===3?'<p class="hint">Signed log scale centred on zero.</p>':''):'')+
        (result.y?field('Colour scale',choose('palette',[['ember','Ember'],['sea','Ocean'],['gray','Greyscale']],palette,'Colour scale'))+
          field('Intensity gain',num('contrast',contrast,'Intensity gain')):''))+
      block('Coordinates',p.kind==='path'?p.path.map(([label,...v])=>'<p class="row"><b>'+esc(label)+'</b><span>'+coord(v)+'</span></p>').join(''):
        p.kind==='plane'?'<p>O = '+coord(p.plane.origin)+'</p><p>u = '+coord(p.plane.u)+'</p><p>v = '+coord(p.plane.v)+'</p>':
        '<p>|Q| = '+p.powder.min+' to '+p.powder.max+' Å⁻¹</p>');
    foot.innerHTML=btn('plan','Edit calculation')+btn('back','Model');
  }
  requestAnimationFrame(drawPlot);
}
function saveCSV() {
  const {x,y,channels,data,plan:p,points}=result;
  const rows=[(p.kind==='path'?'h,k,l,distance_A^-1':p.kind==='plane'?'u,v':'Q_A^-1')+
    (channels?',energy_meV,total,TT,LL,TL':',intensity')];
  for (let j=0;j<(y?.length||1);j++) for(let i=0;i<x.length;i++) {
    const index=j*x.length+i;
    const axis=p.kind==='path'?[...mul(points[i],channels?1/p.L:1),x[i]]:p.kind==='plane'?[x[i],y[j]]:[x[i]];
    rows.push([...axis,...(channels?[y[j],...channels.map(c=>c[index])]:[data[index]])].join(','));
  }
  download(slug(result.model.name)+'-'+p.kind+'.csv',rows.join('\n')+'\n','text/csv');
}


const chart=$('chart');
new ResizeObserver(drawPlot).observe(chart);
document.fonts.ready.then(drawPlot);
function drawPlot() {
  if (workspace==='model') return;
  const w=chart.clientWidth,h=chart.clientHeight;
  if (!w||!h) return;
  const ratio=Math.max(1,window.devicePixelRatio);
  chart.width=w*ratio;chart.height=h*ratio;
  const ctx=chart.getContext('2d');
  ctx.scale(ratio,ratio);
  ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h);
  function line(a,b,color='#d1d7dd',width=1) {
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();
  }
  function label(text,x,y,size=15,c='#24292f',align='center') {
    ctx.font=size+'px STIX, serif';ctx.textBaseline='middle';ctx.textAlign=align;ctx.fillStyle=c;ctx.fillText(text,x,y);
  }
  function marker([x,y],r,color) {
    ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fillStyle=color;ctx.fill();
  }
  probe=null;
  if (workspace==='calculation') return preview({ctx,w,h,label,marker,line});
  if (!result) {label('Run a calculation to see its result here.',w/2,h/2,18,'#696d73');return;}
  drawData({ctx,w,h,label,line});
}

// Plot the reciprocal path in a Cartesian projection and the zone of a 2D lattice.
function preview({ctx,w,h,label,marker,line}) {
  const {kind,path}=plan;
  const blue='#1875a1',red='#ce522c';
  if (kind==='powder') {
    const radius=Math.min(w,h)*.36,center=[w/2,h/2];
    const frac=plan.powder.min/plan.powder.max;
    for (const t of spaced(frac,1,8)) {
      ctx.beginPath();ctx.arc(...center,radius*t,0,Math.PI*2);ctx.strokeStyle='#94bbce';ctx.lineWidth=1.3;ctx.stroke();
    }
    for (let i=0;i<plan.powder.angles;i++) {
      const z=1-2*(i+.5)/plan.powder.angles,phi=i*Math.PI*(3-Math.sqrt(5));
      const r=radius*Math.sqrt(1-z*z);
      marker([w/2+r*Math.cos(phi),h/2+r*Math.sin(phi)],2,z>0?blue:'#9abfcf');
    }
    label('|Q| = '+plan.powder.min+' – '+plan.powder.max+' Å⁻¹',w/2,h/2+radius+25);
    return;
  }
  const isPlane=kind==='plane',zone=model.cell.dimension===2;
  const project=hkl=>{
    const [a,b,c]=reciprocalPoint(model,hkl);
    return [a-.38*c,b+.62*c];
  };
  const a=project([1,0,0]),b=project([0,1,0]);
  const p=plan.plane;
  const corners=isPlane?[[p.min,p.min],[p.max,p.min],[p.max,p.max],[p.min,p.max]].map(([x,y])=>project(planePoint(p,x,y))):
    path.map(row=>project(row.slice(1)));
  const bounds=[...corners,a,b,[0,0]];
  let polygon=[];
  if (zone) {
    const l=norm(a)+norm(b);
    polygon=[[-l,-l],[-l,l],[l,l],[l,-l]];
    // Clip to the perpendicular bisector of each neighbouring reciprocal translation.
    for (let i=-4;i<=4;i++) for(let j=-4;j<=4;j++) {
      if (!i&&!j) continue;
      const cut=add(mul(a,i),mul(b,j)),side=x=>dot(x,cut)-dot(cut,cut)/2;
      const clipped=[];
      polygon.forEach((x,k)=>{
        const y=polygon[(k+1)%polygon.length],u=side(x),v=side(y);
        if (u<=0) clipped.push(x);
        if ((u<=0)!==(v<=0)) clipped.push(add(x,mul(sub(y,x),u/(u-v))));
      });polygon=clipped;
    }
    bounds.push(...polygon);
  }
  const low=[0,1].map(k=>Math.min(...bounds.map(q=>q[k]))),high=[0,1].map(k=>Math.max(...bounds.map(q=>q[k])));
  const scale=Math.min((w-100)/(high[0]-low[0]),(h-108)/(high[1]-low[1]));
  if (!Number.isFinite(scale) || scale<=0) return;
  const point=([x,y])=>[w/2+(x-(low[0]+high[0])/2)*scale,h/2-(y-(low[1]+high[1])/2)*scale];
  function outline(poly,fill,color) {
    ctx.beginPath();poly.forEach(v=>ctx.lineTo(...point(v)));ctx.closePath();ctx.fillStyle=fill;ctx.fill();
    ctx.strokeStyle=color;ctx.lineWidth=1.5;ctx.stroke();
  }
  if (polygon.length) outline(polygon,'#f4f7fa','#a0b3c1');
  for (const [i,v] of [a,b].entries()) {
    const end=point(v);line(point([0,0]),end,'#63707c',1.4);
    marker(end,3,'#63707c');label(['b₁','b₂'][i],end[0],end[1]-16,17);
  }
  if (isPlane) {
    outline(corners,'#2275ae16',blue);
    for (let i=0;i<4;i++) marker(point(corners[i]),4,blue);
    const n=Math.min(25,p.n);
    for (const x of spaced(p.min,p.max,n)) for (const y of spaced(p.min,p.max,n))
      marker(point(project(planePoint(p,x,y))),1.5,blue);
    for (const [k,t] of [[1,'u'],[3,'v']]) {
      const mid=point(mul(add(corners[0],corners[k]),.5));
      label(t,mid[0]+10,mid[1]-10,18);
    }
  } else {
    const nodes=corners.map(point);
    nodes.slice(1).forEach((v,i)=>line(nodes[i],v,blue,2.5));
    try {
      const {points}=pathSamples(model,plan);
      for (const v of points) marker(point(project(mul(v,plan.mode==='inelastic'?1/plan.L:1))),2.8,blue);
    } catch { /* The form reports which grid coordinate needs attention. */ }
    nodes.forEach((pos,i)=>{
      if (nodes.slice(0,i).some(q=>norm(sub(q,pos))<.01)) return;
      marker(pos,7,'white');marker(pos,5,red);
      label(path[i][0],pos[0],pos[1]+19,19);
    });
  }
  label(isPlane?'Reciprocal plane · grid preview':path.map(v=>v[0]).join('   →   '),w/2,h-19,17);
}

function colorAt(t,signed) {
  const stops=signed?[[47,86,167],[249,249,249],[175,39,34]]:
    palette==='sea'?[[246,251,255],[159,212,220],[47,151,176],[25,70,143],[11,24,64]]:
    palette==='gray'?[[255,255,255],[0,0,0]]:
    [[13,12,34],[54,24,87],[121,36,108],[199,55,72],[242,124,52],[251,202,85],[255,252,208]];
  const v=Math.max(0,Math.min(1,t))*(stops.length-1),i=Math.min(stops.length-2,Math.floor(v));
  return stops[i].map((c,k)=>Math.round(c+(v-i)*(stops[i+1][k]-c)));
}
function nearest(axis,value) {
  let i=0,j=axis.length-1;
  while (j-i>1) {const mid=(i+j)>>1;if (axis[mid]<value) i=mid;else j=mid;}
  return value-axis[i]<axis[j]-value?i:j;
}
function drawData({ctx,w,h,label,line}) {
  const {x,y,ticks,plan:p}=result;
  const data=result.channels?result.channels[contribution]:result.data;
  const signed=!!result.channels && contribution===3;
  let max=0;
  for (const v of data) max=Math.max(max,Math.abs(v));
  max=(max||1)/(y?contrast:1);
  const log=intensity_mode==='log',scale=intensity_scale(y?max:max*1.05,log,signed,decades);
  const tick=v=>v!==0&&(Math.abs(v)<.01||Math.abs(v)>=1e4)?v.toExponential(1).replace('e+','e'):String(Number(v.toPrecision(3)));
  const left=w<460?(y?53:70):79, right=w-(y?88:25),top=32,bottom=h-79;
  const width=right-left,height=bottom-top;
  if (width<5 || height<5) return;
  const lo=y?y[0]:0,hi=y?y.at(-1):1;
  const X=v=>left+width*(v-x[0])/(x.at(-1)-x[0]);
  const Y=v=>bottom-height*(v-lo)/(hi-lo);
  const xAt=f=>x[0]+f*(x.at(-1)-x[0]);
  const small=w<450?12:14;
  if (y) {
    const img=document.createElement('canvas');img.width=Math.ceil(width);img.height=y.length;
    const c=img.getContext('2d'), pixels=c.createImageData(img.width,img.height);
    for (let i=0;i<img.width;i++) {
      const j=nearest(x,xAt(i/(img.width-1)));
      for (let k=0;k<y.length;k++) {
        const v=scale.position(data[(y.length-1-k)*x.length+j]);
        const color=colorAt(signed ? .5+v/2 : v,signed);
        pixels.data.set([...color,255],(k*img.width+i)*4);
      }
    }
    c.putImageData(pixels,0,0);ctx.drawImage(img,left,top,width,height);
    const bar=right+15;
    for (let k=0;k<height;k++) {
      ctx.fillStyle='rgb('+colorAt(1-k/height,signed).join(',')+')';
      ctx.fillRect(bar,top+k,11,1);
    }
    label(log?'I (log)':'I',bar+6,top-16,13);
    for (let n=0;n<=4;n++) label(tick(scale.intensity(signed?1-n/2:1-n/4)),bar+15,top+height*n/4,12,'#464b53','left');
  }
  for (const [name,v] of ticks||spaced(x[0],x.at(-1),5).map(v=>[decimal(v),v])) {
    if (v>x[0]&&v<x.at(-1)) line([X(v),top],[X(v),bottom],y?'#8888':'#e2e6eb');
    label(name,X(v),bottom+17,ticks?17:small);
  }
  for (const v of spaced(lo,hi,!y&&log?5:6)) {
    if (!y) line([left,Y(v)],[right,Y(v)],'#e2e6eb');
    line([left-4,Y(v)],[left,Y(v)],'#252833');label(tick(y?v:scale.intensity(v)),left-8,Y(v),small,'#333','right');
  }
  if (!y) {
    ctx.beginPath();x.forEach((v,i)=>ctx.lineTo(X(v),Y(scale.position(data[i]))));
    ctx.strokeStyle='#147aaa';ctx.lineWidth=2;ctx.stroke();
  }
  ctx.strokeStyle='#2c3741';ctx.lineWidth=1;ctx.strokeRect(left,top,width,height);
  label(p.kind==='path'?'Momentum path':p.kind==='plane'?'u (r.l.u.)':'|Q| (Å⁻¹)',(left+right)/2,bottom+42,16);
  ctx.save();ctx.translate(13,(top+bottom)/2);ctx.rotate(-Math.PI/2);
  label(!y?(log?'Intensity (log)':'Intensity'):p.kind==='plane'?'v (r.l.u.)':'Energy (meV)',0,0,16);ctx.restore();
  probe=(px,py)=>{
    if (px<left||px>right||py<top||py>bottom) return '';
    const i=nearest(x,xAt((px-left)/width)),j=y?nearest(y,lo+(bottom-py)/height*(hi-lo)):0;
    const coords=p.kind==='path'?coord(mul(result.points[i],y?1/p.L:1))+(y?' · '+decimal(y[j])+' meV':''):
      p.kind==='plane'?coord(planePoint(p.plane,x[i],y[j])):decimal(x[i])+' Å⁻¹';
    return 'Q = '+coords+'   ·   I = '+decimal(data[j*x.length+i]);
  };
}
chart.onpointermove=e=>{$('readout').textContent=probe?.(e.offsetX,e.offsetY)||'';};
chart.onpointerleave=()=>$('readout').textContent='';
