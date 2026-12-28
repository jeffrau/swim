"use strict";
// Generate a standalone script from the same expanded, directed tensors used by
// Model.native. No serialized browser state or external project file is needed.
function python_script(m,input) {
  const node=typeof module!=='undefined';
  const M=node?require('./model.js'):Model;
  const planes=node?require('./plane.js'):Plane;
  const domains=node?require('./domains.js'):Domains;
  const S=node?require('./scattering.js'):{validatePlan,path_layout};
  M.validate(m);
  M.ensure(m.sites.length,'Add a site before exporting.');
  const p=S.validatePlan(M.clone(input),m.cell.dimension);
  const path=p.kind==='path',plane=p.kind==='plane';
  const group=path?S.path_layout(m,p).group:domains.resolve(m,p);
  const grid=M.grid_lengths(m,p),vectors=M.momentum_cell(m.cell).vectors.slice(0,m.cell.dimension);
  // JSON quotes are valid Python string literals. Keep names out of comments,
  // variable names and format strings, including on imported models.
  const py=v=>Array.isArray(v)?'['+v.map(py).join(', ')+']':JSON.stringify(v);
  const rows=a=>'[\n'+a.map(row=>'    '+py(row)+',').join('\n')+'\n]';
  const bool=b=>b?'True':'False';
  const lines=['# Swim • '+(path?'Momentum path':plane?'Momentum plane':'Powder average'),
    'import numpy as np','import swim as sw','', 'name = '+py(m.name),
    'site_names = '+py(m.sites.map(s=>s.name)), '',
    '# Cartesian positions in model units. Frames map local spins to moments.',
    'vectors = '+rows(vectors),'positions = '+rows(m.sites.map(s=>M.cartesian(m.cell,s.position))),
    'frames = '+rows(m.sites.map(s=>s.frame)),
    'cell = sw.unit_cell(vectors, sites=positions, frames=frames, angstrom='+m.units+')',
    'fields = '+rows(m.sites.map(s=>s.field)),'order = '+rows(m.sites.map(s=>M.unit(s.order))),
    'model = sw.spin_model(cell, fields=fields, order=order)','',
    '# One exchange per bond in local spin coordinates. Swim adds the transpose.'];
  let previous,n=0;
  const tensors=new Map();
  for (const {group,link:l,J} of M.exchanges(m)) {
    if (group!==previous) {
      lines.push('','# '+String(group.name??'Exchange').replace(/[\x00-\x1f\u2028\u2029]/g,' '));
      tensors.clear();previous=group;
    }
    const iso=J.every((row,i)=>row.every((v,j)=>v===(i===j?J[0][0]:0)));
    const literal=py(iso?J[0][0]:J);
    if (!tensors.has(literal)) {
      const key='J'+(++n);
      tensors.set(literal,key);lines.push(key+' = '+(iso?literal:rows(J)));
    }
    lines.push('model.add_exchange('+[l.a,l.b,py(l.shift),tensors.get(literal)].join(', ')+')');
  }
  lines.push('', '# Energies and k_B T are in meV.',
    'lo, hi, bins = '+[p.lo,p.hi,p.nw].join(', '),'calc = sw.calculation(',
    '    model, grid='+py(grid)+', spin='+m.spin+',',
    '    energy=(lo, hi), bins=bins, delta='+p.delta+', supersample=1,',
    '    temperature='+p.temperature+', pinning='+(p.pinning??0)+', linear='+bool(p.linear)+',');
  if (p.self_consistent==='quartic') lines.push('    self_consistent="quartic",',
    '    solver=dict('+['mu','mixing','mf_tol','mf_iter'].map(k=>k+'='+p[k]).join(', ')+'),');
  lines.push(')', '# The browser takes one sample per bin at the lower edge.',
    'calc.nraw = bins','omega = calc.edges[:-1]','');
  if (p.domains) lines.push('# Active domain orientations in the laboratory frame.',
    'domain_rotations = np.array('+rows(group.map(d=>d.R))+')',
    'domain_populations = '+py(group.map(d=>d.weight)),'');
  if (path) {
    lines.push('waypoints = '+rows(p.path.map(w=>w.slice(1))),
      'labels = '+py(p.path.map(w=>w[0])),
      'line = sw.path(waypoints, frame="primitive", labels=labels)',
      'cut = calc.run(line'+(p.domains?', domains=domain_rotations, domain_populations=domain_populations':'')+')',
      '# Keep one copy of each junction, including a return to the first Q.',
      'take = np.r_[True, np.diff(cut.axes["x"]) > 0]',
      'x = cut.axes["x"][take] / cell.angstrom',
      'q = cut.q[take] / cell.angstrom  # inverse angstroms');
    if (p.channel==='trace') lines.push('signal = cut.tensor().trace(axis1=-2, axis2=-1).real');
    else lines.push('signal = cut.intensity().values.copy()',
      '# At Q = 0 the browser uses +x as the neutron approach direction.',
      'for i in np.flatnonzero(np.linalg.norm(cut.q, axis=1) < 1e-12):',
      '    tensor = cut.tensor(row=int(i)).real',
      '    signal[i] = tensor[:, 1, 1] + tensor[:, 2, 2]');
    lines.push('intensity = signal[take].T','y = omega');
  } else {
    const a=plane?p.plane:p.powder,axes=M.periodic_axes(m.cell);
    const cells=plane&&a.sampling==='cells';
    lines.push('x = np.linspace('+[a.min,a.max,a.n].join(', ')+')',
      'y = '+(plane?'x':'omega'),'active = np.array('+py(axes)+', dtype=int)',
      'step = calc.step[active]', 'lengths = np.asarray(calc.grid)[active]',
      'direct = np.asarray(vectors)[active]','');
    if (plane) {
      const {origin,u,v}=planes.convert(m,a,'cartesian');
      lines.push('# Plane vectors in inverse angstroms. Integrate [lo, hi).',
        'origin, u, v = np.array('+rows([origin,u,v])+')',
        'def samples():','    for j, t in enumerate(y):','        for i, s in enumerate(x):',
        '            yield (j, i), (origin + s*u + t*v) * cell.angstrom, 1.0');
    } else lines.push('# Fibonacci sphere at each radius, including the endpoints.',
      'angles = '+a.angles,'def samples():','    j = np.arange(angles)',
      '    z = 1 - 2 * (j + 0.5) / angles','    r = np.sqrt(1 - z*z)',
      '    phi = j * np.pi * (3 - np.sqrt(5))',
      '    directions = np.column_stack((r*np.cos(phi), r*np.sin(phi), z))',
      '    for i, radius in enumerate(x):','        for direction in directions:',
      '            yield i, direction * radius * cell.angstrom, 1 / angles');
    if (cells) {
      const cell=M.reduced_cell(m.cell);
      const faces=axes.length?planes.bisectors({dimension:axes.length,
        vectors:cell.vectors.map((v,i)=>M.mul(v,grid[axes[i]]??1))}):[];
      lines.push('','# Reciprocal grid cell faces for these translations and grid lengths.',
        'faces = '+rows(faces.map(f=>[f.normal,f.offset])),
        'def nodes(g):','    node = np.floor(g + 0.5 + 1e-12).astype(int)',
        '    for _ in range(256):','        moved = False','        for normal, offset in faces:',
        '            d = (g - node) @ normal','            if d > 1 + 1e-11:',
        '                node += int(np.floor(d/2 + 0.5)) * np.array(offset)','                moved = True',
        '        if not moved:','            yield node, 1.0','            return',
        '    raise ValueError("Cannot locate the nearest momentum for this cell.")');
    } else lines.push('','# Interpolate the periodic site tensor before phase and projection.',
      'def nodes(g):','    low = np.floor(g).astype(int)','    for corner in np.ndindex(*(2,) * len(g)):',
      '        node = low + corner','        w = np.prod(1 - np.abs(g - node))','        if w:',
      '            yield node, w');
    if (!p.domains) lines.push('','domain_rotations, domain_populations = [np.eye(3)], [1.0]');
    lines.push('','# Group by periodic grid node so that each tensor is solved once.',
      'uses = {}','for pixel, lab, share in samples():','    for R, weight in zip(domain_rotations, domain_populations):',
      '        q = lab @ R','        g = (direct @ q) * lengths / (2*np.pi)',
      '        g = np.where(np.abs(g - np.rint(g)) < 1e-9, np.rint(g), g)',
      '        for node, fraction in nodes(g):','            index = np.zeros(3, dtype=int)',
      '            index[active] = node % lengths',
      '            phase_q = q'+(cells?' + (node - g) @ step':''),
      '            uses.setdefault(tuple(index), []).append(',
      '                (pixel, q, phase_q, R[0], share * weight * fraction))',
      '','intensity = np.zeros((len(y), len(x)))',
      'for index, requests in sorted(uses.items()):','    point = sw.point(index, frame="grid", approach=(1, 0, 0))',
      '    cut = calc.run(point, keep="sites"'+(plane?', band=(lo, hi)':'')+')',
      '    response = cut.array("sites", row=0).sum(axis=0)',
      '    for pixel, q, phase_q, approach, weight in requests:',
      '        phase = np.exp(-1j * (positions @ phase_q))','        projector = np.eye(3)');
    if (p.channel==='neutron') lines.push('        norm = np.linalg.norm(q)',
      '        direction = q / norm if norm >= 1e-12 else approach',
      '        projector -= np.outer(direction, direction)');
    lines.push('        coeff = np.kron(np.outer(phase, phase.conj()), projector)',
      '        value = np.einsum("ij,wij->w", coeff, response).imag',
      plane?'        intensity[pixel] += weight * value[0]':'        intensity[:, pixel] += weight * value');
  }
  lines.push('','if __name__ == "__main__":','    import matplotlib.pyplot as plt','',
    '    fig, ax = plt.subplots(layout="constrained")',
    '    image = ax.pcolormesh(x, y, intensity, cmap="Reds", shading="nearest")',
    '    fig.colorbar(image, ax=ax, label="Intensity")',
    '    ax.set_title(name, parse_math=False)');
  if (path) lines.push('    ax.set_xticks(cut.axes["ticks"] / cell.angstrom, labels, parse_math=False)',
    '    ax.set_xlim(x[0], x[-1])');
  if (plane) lines.push('    ax.set(xlabel="Plane coordinate along u", ylabel="Plane coordinate along v")');
  else lines.push('    ax.set_ylabel("Energy (meV)")');
  if (p.kind==='powder') lines.push('    ax.set_xlabel("|Q| (Å⁻¹)")');
  lines.push('    plt.show()','');
  return lines.join('\n');
}
function save_python(m,p) {
  try {download(slug(m.name)+'.py',python_script(m,p),'text/x-python;charset=utf-8');}
  catch(e) {message(e);}
}
if (typeof module!=='undefined') module.exports=python_script;
