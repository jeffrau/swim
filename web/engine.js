// Factor the basis phases and both contractions out of the frequency loop.
// Use the imaginary part after applying the phases. The
// q=0 transverse convention takes the scattering direction along +x.
function project(data, ns, nw, q, sites) {
  const length = Math.hypot(...q);
  const unit = length < 1e-12 ? [1,0,0] : q.map(v => v/length);
  const width = 3*ns, stride = width*width*2;
  const trace = Array.from({length:4}, () => new Float64Array(nw));
  const neutron = Array.from({length:4}, () => new Float64Array(nw));
  const angles = sites.map(r => r.reduce((v,x,i) => v+x*q[i], 0));
  for (let a=0; a<ns; ++a) for (let b=0; b<ns; ++b) {
    const angle = angles[b]-angles[a], c = Math.cos(angle), s = Math.sin(angle);
    for (let u=0; u<3; ++u) for (let v=0; v<3; ++v) {
      const element = 2*((3*a+u)*width+3*b+v);
      const p = Number(u===v) - unit[u]*unit[v];
      for (let h=1; h<=3; ++h) {
        let k = (h-1)*stride*nw + element;
        for (let w=0; w<nw; ++w, k+=stride) {
          const y = data[k]*s + data[k+1]*c;
          if (u===v) trace[h][w] += y;
          neutron[h][w] += p*y;
        }
      }
    }
  }
  for (const x of [trace,neutron])
    for (let w=0; w<nw; ++w) x[0][w] = x[1][w] + x[2][w] + x[3][w];
  return {trace, neutron};
}

function prepare_model(m, cfg) {
  const {model,grid,spin,params,custom,temperature=0} = cfg;
  if (model !== 2) return m._prepare_thermal(model,grid,spin,...params,temperature);
  const ptr = m.stringToNewUTF8(custom);
  try { return m._prepare_custom_thermal(grid,spin,ptr,temperature); }
  finally { m._free(ptr); }
}

function solve_point(m, ns, cfg, indices, raw) {
  const {nw,lo,hi,delta} = cfg;
  const ptr = m._solve(...indices,nw,lo,hi,delta);
  if (!ptr) throw Error(m.UTF8ToString(m._last_error()));
  // Memory may have grown. Obtain both views only after the C++ call.
  const meta = m._metadata()/8;
  const data = m.HEAPF64.subarray(ptr/8,ptr/8+3*nw*(3*ns)**2*2);
  const read = (i,n) => Array.from(m.HEAPF64.subarray(meta+i,meta+i+n));
  const q = read(0,3), edges = read(3,2);
  const sites = Array.from({length:ns}, (_,i) => read(5+3*i,3));
  const energies = read(5+3*ns,ns), ws = read(5+4*ns,nw);
  const point = {indices,q,edges,sites,energies,ws,...project(data,ns,nw,q,sites)};
  if (raw) point.raw = data.slice();
  return point;
}

if (typeof module === 'object') {
  module.exports = {project,prepare_model,solve_point};
} else {
  const ready = vertex_module();
  let ns, cfg;
  self.onmessage = async ({data}) => {
    try {
      const m = await ready;
      if (data.cfg) {
        cfg = data.cfg;
        ns = prepare_model(m,cfg);
        if (!ns) throw Error(m.UTF8ToString(m._last_error()));
      }
      const point = solve_point(m,ns,cfg,data.indices,data.raw);
      self.postMessage(point,point.raw ? [point.raw.buffer] : []);
    } catch (e) {
      self.postMessage({error:e.message || String(e)});
    }
  };
}
