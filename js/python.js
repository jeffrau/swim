"use strict";
// Keep the editable model representation in a standalone Python script.
// Both draft and Results exports use the supplied snapshot, never the open editor.
function python_script(m,input,build=globalThis.swim_build,saved) {
  const node=typeof module!=='undefined';
  const M=node?require('./model.js'):Model;
  const planes=node?require('./plane.js'):Plane;
  const domains=node?require('./domains.js'):Domains;
  const S=node?require('./scattering.js'):{validatePlan,path_layout,ion_key,active_factor};
  m=M.validate(M.clone(m));
  M.ensure(m.sites.length,'Add a site before exporting.');
  const p=S.validatePlan(M.clone(input),m.cell.dimension);
  const rotation=m.spiral&&(node?require('./spiral.js'):Spiral).prepare(m,p);
  if (rotation?.info.follow_basis)
    m.sites.forEach((site,i)=>{site.order=rotation.periodic.sites[i].order;});
  const dip=M.ewald(m,p),periods=dip?.axes;
  const pack=v=>periods?M.pack_axes(periods,v):v;
  const path=p.kind==='path',plane=p.kind==='plane';
  const route=path?S.path_layout(m,p):null;
  const group=route?route.group:domains.resolve(m,p);
  const split=path&&!!p.path_breaks?.length;
  const stat=node?S.is_static(p):is_static(p);
  const integrated=node?S.powder_integral(p):powder_integral(p);
  const chi=p.observable==='susceptibility',component=p.component??'perpendicular';
  const first=p.observable==='first_moment',equal=p.observable==='equal_time';
  const bool=b=>b?'True':'False';
  const response='calc.'+(first?'first_moment':chi?'static_susceptibility':'static_structure_factor');
  const options='moments='+bool(p.moments!==false)+(first?', symmetrized='+bool(p.symmetrized):
    equal?', include_bragg='+bool(p.include_bragg):'');
  const part=equal&&!p.include_bragg?'connected':'total';
  const unit=p.moments===false?'\\mathrm{spin}^2':'\\mu_{\\mathrm{B}}^2';
  const ylabel=integrated?'Integrated intensity':
    '$'+(first?(p.symmetrized?'F':'M_1'):chi?'\\chi':'S')+
    '\\,('+(first?'\\mathrm{meV}\\,':'')+unit+(chi?'/\\mathrm{meV}':'')+')$';
  const grid=M.grid_lengths(m,p);
  const vectors=periods?periods.map(i=>m.cell.vectors[i]):M.momentum_cell(m.cell).vectors.slice(0,m.cell.dimension);
  // JSON quotes are valid Python strings. User labels never become identifiers.
  const py=v=>Array.isArray(v)?'['+v.map(py).join(', ')+']':JSON.stringify(v);
  const rows=a=>'[\n'+a.map(row=>'    '+py(row)+',').join('\n')+'\n]';
  const lines=['# Swim • '+(path?'Momentum path':plane?'Momentum plane':'Powder average'),
    ...python_build(build,stat),
    'import numpy as np','import swim as sw','', 'name = '+py(m.name),
    'site_names = '+py(m.sites.map(s=>s.name)), ''];
  if (rotation?.info.follow_basis) lines.push('# Reference-cell phases use the effective pitch for this grid.');
  if (route&&p.waypoint_q==='nearest') lines.push(
    '# Nearest path waypoints for this grid. The calculation below uses the sampled coordinates.',
    '# Requested primitive coordinates: '+py(p.path.map(row=>row.slice(1))));
  const comment=name=>lines.push('','# '+String(name??'Exchange').replace(/[\x00-\x1f\u2028\u2029]/g,' '));
  const fields=target=>lines.push('# Laboratory field in tesla. Site frames supply the g tensor.',
    'field_tesla = np.array('+rows(m.sites.map(s=>M.field_tesla(s.field)))+')',
    target+' = '+M.tesla_to_mev+' * field_tesla  # mu_B B in meV');
  function state() {
    fields('fields');
    lines.push('order = '+rows(m.sites.map(s=>M.unit(s.order))));
  }
  function explicit_model() {
    lines.push('# Cartesian positions in model units. Frames map local spins to moments.',
      'vectors = '+rows(vectors),'positions = '+rows(m.sites.map(s=>M.cartesian(m.cell,s.position))),
      'frames = '+rows(m.sites.map(s=>s.frame)),
      'cell = sw.unit_cell(vectors, sites=positions, frames=frames, angstrom_per_unit='+m.units+')');
    state();
    lines.push('model = sw.spin_model(cell, fields=fields, order=order)','',
      '# One exchange per bond in local spin coordinates. Swim adds the transpose.');
    m.sites.forEach((s,i)=>{
      if (s.anisotropy) lines.push('model.add_single_ion('+i+', '+rows(s.anisotropy)+')');
    });
    let previous,n=0;
    const tensors=new Map();
    for (const {group,link:l,J} of M.exchanges(m)) {
      if (group!==previous) {
        comment(group.name);
        tensors.clear();previous=group;
      }
      const iso=J.every((row,i)=>row.every((v,j)=>v===(i===j?J[0][0]:0)));
      const literal=py(iso?J[0][0]:J);
      if (!tensors.has(literal)) {
        const key='J'+(++n);
        tensors.set(literal,key);lines.push(key+' = '+(iso?literal:rows(J)));
      }
      lines.push('model.add_exchange('+[l.a,l.b,py(pack(l.shift)),tensors.get(literal)].join(', ')+')');
    }
  }

  // A fitted crystal can interleave Wyckoff members and put them in
  // translated cells. Python appends each whole orbit in catalogue order.
  function catalogue_order(sym,m) {
    const indices=[],images=[];
    const orbits=m.symmetry.orbits;
    if (!orbits.some(o=>o.members?.length)) return {parent:m};
    const by_orbit=orbits.map(()=>[]);
    m.sites.forEach(({orbit},index)=>by_orbit[orbit].push({index}));
    for (const [k,o] of orbits.entries()) {
      const members=o.members?.length?o.members:by_orbit[k];
      for (const member of members) {
        indices.push(member.index);
        images.push(member.shift||[0,0,0]);
      }
    }
    if (indices.every((index,i)=>index===i&&!images[i].some(Boolean))) return {parent:m};

    const parent=M.clone(m),s=parent.symmetry,inverse=[];
    indices.forEach((index,i)=>inverse[index]=i);
    const terms=s.terms;
    s.terms=[];
    for (const seed of s.orbits) delete seed.members;
    sym.rebuild(parent);
    for (const [k,seed] of s.orbits.entries()) {
      const site=indices[parent.sites.findIndex(v=>v.orbit===k)];
      if (site===m.sites.findIndex(v=>v.orbit===k)) continue;
      // The independent moment tensor is defined at the first site.
      const ref=m.sites[site];
      if (seed.axes) seed.axes=ref.axes;
      if (seed.anisotropy) seed.anisotropy=sym.project(sym.single_ion(parent,k).basis,ref.anisotropy);
      if (seed.g) seed.g=sym.project(sym.moment_basis(parent,k),
        sym.product(ref.frame,M.transpose(m.spin_axes||M.identity)));
    }
    // Saved translations already refer to the unwrapped seeds. Only the
    // endpoint indices change before the native expansion in the new order.
    for (const {ref} of terms) {
      ref.a=inverse[ref.a];ref.b=inverse[ref.b];
    }
    s.terms=terms;
    sym.rebuild(parent);
    return {parent,indices,images};
  }

  let path_basis;
  function crystal_model() {
    const sym=node?require('./symmetry.js'):Symmetry;
    const base=sym.parent(m),{parent,indices,images}=catalogue_order(sym,base);
    const {number,params,setting={},orbits,terms}=parent.symmetry;
    const info=sym.byModel(parent),d=m.cell.dimension;
    const angles={α:'alpha',β:'beta',γ:'gamma'};
    const args=[number,...sym.fields(d,info).map(k=>(angles[k]||k)+'='+py(params[k]))];
    if (setting.acute) args.push('acute=True');
    if (setting.origin) args.push('origin='+py(setting.origin));
    if (setting.orientation) args.push('orientation='+rows(setting.orientation));
    if (m.spin_axes) args.push('spin_axes='+rows(m.spin_axes));
    args.push('angstrom_per_unit='+m.units);
    function call(prefix,args) {
      const line=prefix+'('+args.join(', ')+')';
      if (line.length<=96&&!line.includes('\n')) lines.push(line);
      else lines.push(prefix+'(',...args.map(a=>'    '+String(a).replaceAll('\n','\n    ')+','),')');
    }
    // Use the native basis labels, including every editable zero coefficient.
    function coefficients(basis,values) {
      M.ensure(values.length===basis.length&&values.every(Number.isFinite),'Check the independent coefficients.');
      const entries=basis.map(({label},i)=>py(label)+': '+py(values[i]));
      const inline='{'+entries.join(', ')+'}';
      return inline.length<=72?inline:'{\n'+entries.map(x=>'    '+x+',').join('\n')+'\n}';
    }
    const ops=sym.context(parent);
    call('crystal = sw.'+(d===2?'layer_group':'space_group'),args);
    lines.push('','# Wyckoff positions in the conventional setting.');
    for (const [i,o] of orbits.entries()) {
      const [n,letter,expression]=sym.entry(info,o.letter);
      const options=[py(letter)];
      if (/[xyz]/.test(expression)) options.push('xyz='+py(o.xyz));
      if (o.doublet) options.push('doublet='+py(o.doublet));
      if (o.axes) options.push('local_axes='+rows(o.axes));
      if (o.g) options.push('g='+coefficients(sym.moment_basis(parent,i),o.g));
      lines.push('# '+n+letter+' ('+expression+')');
      call('crystal.add_orbit',options);
    }
    for (const [i,o] of orbits.entries()) if (o.anisotropy) {
      const {ref,basis}=sym.single_ion(parent,i);
      call('crystal.add_single_ion',[String(ref.a),'coefficients='+coefficients(basis,o.anisotropy)]);
    }
    if (terms.length) lines.push('','# Reference bonds use zero-based sites and primitive cell translations.');
    for (const [i,t] of terms.entries()) {
      // A saved term tracks an unwrapped orbit. Python expects the wrapped
      // reference link, including both endpoints’ current image offsets.
      const ref=parent.groups[i].links[0],{basis}=sym.analyse(ref,ops);
      comment(t.name);
      call('crystal.add_exchange',[[ref.a,ref.b,py(ref.shift)].join(', '),'coefficients='+coefficients(basis,t.values)]);
    }
    lines.push('');
    const open=(m.cell.open||[]).flatMap((cut,i)=>cut?[i]:[]);
    const steps=m.symmetry.supercells||[];
    if (!steps.length&&!indices&&!open.length) {
      state();
      lines.push('model = crystal.model(fields=fields, order=order)','cell = model.cell');
    } else {
      lines.push('parent = crystal.model()');
      function reorder(indices,images) {
        lines.push('','# Restore the original site indices and cell images.',
        'site_index = np.array('+py(indices)+')', 'site_image = np.array('+rows(images)+')',
        'original_order = np.argsort(site_index)',
        'positions = (parent.cell.cartesian_positions + site_image[:, :parent.cell.dim] @ parent.cell.vectors)[original_order]',
        'cell = sw.unit_cell(parent.cell.vectors, sites=positions, frames=parent.cell.frames[original_order],',
        '                    angstrom_per_unit=crystal.angstrom_per_unit, hkl_basis=parent.cell.hkl_basis)',
        'ordered = sw.spin_model(cell)',
        'for i, j, shift, tensor in parent.exchanges:',
        '    shift = shift + site_image[i] - site_image[j]',
        '    ordered.add_exchange(site_index[i], site_index[j], shift, tensor, reverse=False)',
        'parent = ordered');
      }
      if (indices) reorder(indices,images);
      if (steps.length) {
        const construction=sym.construction(m);
        if (!open.length) path_basis=construction.basis;
        lines.push('','# Magnetic cell. Wavevectors use the conventional hkl of the parent crystal.');
        for (const [i,{transform,hkl}] of construction.steps.entries()) {
          const arg=hkl?'q='+py(hkl.length===1?hkl[0]:hkl):py(transform);
          const layout=steps[i].layout;
          lines.push((i===steps.length-1&&!layout?'model':'parent')+' = parent.supercell('+arg+')');
          if (layout) {
            reorder(layout.map(t=>t.index),layout.map(t=>M.mul(t.shift,-1)));
            if (i===steps.length-1) lines.push('model = parent');
          }
        }
      } else lines.push('model = parent');
      if (open.length) lines.push('','# Cut only the outer faces of the final cell.',
        'periodic = model','open_axes = '+py(open),
        ...(periods?['periods = '+py(periods),'vectors = periodic.cell.vectors[periods]']:[
        'vectors = periodic.cell.vectors.copy()','basis = []',
        'for i in '+py([...M.periodic_axes(m.cell),...open])+':',
        '    v = vectors[i].copy()', '    for u in basis:', '        v -= (v @ u) * u',
        '    basis.append(v / np.linalg.norm(v))','    if i in open_axes:', '        vectors[i] = basis[-1]']),
        'cell = sw.unit_cell(vectors, sites=periodic.cell.cartesian_positions, frames=periodic.cell.frames,',
        '                    angstrom_per_unit=crystal.angstrom_per_unit)',
        'model = sw.spin_model(cell)',
        'for i, j, shift, tensor in periodic.exchanges:',
        '    if np.any(shift[open_axes]):', '        continue',
        ...(periods?['    shift = np.r_[shift[periods], np.zeros(3 - len(periods), dtype=int)]']:[]),
        '    model.add_exchange(i, j, shift, tensor, reverse=False)');
      lines.push('','# Independent fields and spin directions in magnetic site order.');
      fields('model.fields');
      lines.push('model.order = '+rows(m.sites.map(s=>M.unit(s.order))),'cell = model.cell');
    }
    if (!path) lines.push('vectors = cell.vectors','positions = cell.cartesian_positions');
  }
  if (m.symmetry) crystal_model();
  else explicit_model();
  if (m.spiral) lines.push('', '# Reference spins in cell zero. Pitch in turns per primitive translation.',
    'model = model.rotating_frame(q='+py(m.spiral.q)+', axis='+py(m.spiral.axis)+', frame="primitive")');
  lines.push('', '# Energies and k_B T are in meV.',
    ...(stat?[]:['lo, hi, bins = '+[p.lo,p.hi,p.nw].join(', ')]),'calc = sw.calculation(',
    '    model, grid='+py(periods?periods.map(i=>grid[i]):grid)+', spin='+m.spin+',',
    ...(stat?[]:['    energy=(lo, hi), bins=bins, delta='+p.delta+', supersample=1,']),
    '    kbt='+p.temperature+', pinning='+(p.pinning??0)+', linear='+bool(p.linear)+',');
  if (m.spiral) lines.push('    spiral_q='+py(p.spiral_q??'exact')+',');
  const ew=dip?'ewald_cutoff='+dip.cutoff+(dip.lambda?', ewald_lambda='+dip.lambda:''):'';
  if (dip) {
    lines.push('    dipolar=True,');
    if (!p.self_consistent) lines.push('    solver=dict('+ew+'),');
  }
  if (p.vertex_product) lines.push('    vertex_product=True,');
  if (M.mori(p)) lines.push('    resummation='+py(p.resummation)+',');
  if (p.corrections) lines.push('    corrections="one_loop", tadpole='+py(p.tadpole)+',');
  if (p.self_consistent==='quartic') lines.push('    self_consistent="quartic",',
    '    solver=dict('+(dip?ew+', ':'')+'initial_shift='+p.mu+', mixing='+p.mixing+',',
    '                quartic_solver='+py(p.quartic_solver)+',',
    '                quartic_tol='+p.mf_tol+', quartic_max_iter='+p.mf_iter+'),');
  lines.push(')');
  if (periods&&!stat) lines.push('# At Q = 0, +x supplies the neutron convention only. The isolated dipole sum has a unique limit.');
  if (dip?.approach) lines.push('# Fixed Cartesian limit in the reference domain, independent of the neutron projector.',
    'gamma_direction = np.array('+py(dip.approach)+')',
    'grid_direction = gamma_direction @ np.linalg.inv(calc.step)');
  if (!stat) lines.push('# The browser takes one sample per bin at the lower edge.',
    'calc.nraw = bins','omega = calc.edges[:-1]','');
  if (p.domains) lines.push('# Active domain orientations in the laboratory frame.',
    'domain_rotations = np.array('+rows(group.map(d=>d.R))+')',
    'domain_populations = '+py(group.map(d=>d.weight)),'');
  if (stat) {
    lines.push('','# Project the lab-frame tensor at physical Q, including the reciprocal lift.',
      'def project(tensor, q):');
    if (component==='perpendicular') lines.push(
      '    norm = np.linalg.norm(q, axis=-1, keepdims=True)',
      '    unit = np.divide(q, norm, out=np.zeros_like(q), where=norm >= 1e-12)',
      '    unit = np.where(norm < 1e-12, [1., 0., 0.], unit)',
      '    longitudinal = np.einsum("...i,...ij,...j->...", unit, tensor, unit)',
      '    return (np.trace(tensor, axis1=-2, axis2=-1) - longitudinal).real');
    else if (component==='trace') lines.push('    return np.trace(tensor, axis1=-2, axis2=-1).real');
    else lines.push('    return tensor[..., '+[...component.slice(-2)].map(v=>'xyz'.indexOf(v)).join(', ')+'].'+
        (component.startsWith('im_')?'imag':'real'));
    if (!p.domains) lines.push('','domain_rotations, domain_populations = [np.eye(3)], [1.0]');
  }
  if (split) lines.push('','# Each break starts a new segment at the same accumulated distance.',
    'breaks = '+py(p.path_breaks));
  // Older History runs snapped the phase but used the pixel for the
  // projector and form factor. Preserve that choice independently of tie handling.
  const legacy_cells=saved&&!saved.cell_ties;
  const snap=plane&&p.plane.sampling==='cells'&&(!saved||saved.cell_q==='node');
  const ion=S.active_factor(p,m);
  if (ion) lines.push('','ion = '+(ion.source?
    'sw.form_factor('+py(ion.j0)+', source='+py(ion.source)+')':'sw.ion('+py(S.ion_key(m,p))+')'));
  if (path && (stat||dip)) {
    lines.push('','# Waypoints in the magnetic primitive basis. Use common exact grid intervals.',
      'waypoints = np.array('+rows(route.effective.map(row=>pack(row.slice(1))))+')',
      'labels = '+py(p.path.map(w=>w[0])), 'intervals = '+py(route.intervals),
      'pieces = [np.linspace(a, b, n, endpoint=False)'+(split?' if n else a[None, :]':''),
      '          for a, b, n in zip(waypoints, waypoints[1:], intervals)]',
      'q = np.vstack([*pieces, waypoints[-1]]) @ calc.frame("primitive")',
      'distances = np.linalg.norm(np.diff(q, axis=0), axis=1) / cell.angstrom_per_unit',
      'indices = np.r_[0, np.cumsum(np.maximum(intervals, 1))]',
      ...(split?['distances[indices[breaks] - 1] = 0.0']:[]),
      'x = np.r_[0, np.cumsum(distances)]',
      'ticks = x[indices]');
    if (stat) lines.push('intensity = np.zeros(len(q))',
      'for R, weight in zip(domain_rotations, domain_populations):',
      '    data = '+response+'(q @ R, frame="cartesian", '+(dip?.approach?'approach=gamma_direction, ':'')+options+')',
      '    intensity += weight * project(R @ data.'+part+' @ R.T, q)');
    else {
      // sw.path uses segment tangents. Preserve Studio's fixed limit at
      // every point, also for internal lines and rotated domains.
      if (!p.domains) lines.push('domain_rotations, domain_populations = [np.eye(3)], [1.0]');
      lines.push('y = omega', 'intensity = np.zeros((bins, len(q)))',
        'for i, lab in enumerate(q):', '    projector = np.eye(3)');
      if (p.channel==='neutron') lines.push(
        '    norm = np.linalg.norm(lab)',
        '    direction = lab / norm if norm >= 1e-12 else [1., 0., 0.]',
        '    projector -= np.outer(direction, direction)');
      lines.push('    for R, weight in zip(domain_rotations, domain_populations):',
        '        point = sw.point(lab @ R, frame="cartesian", approach='+(dip.approach?'gamma_direction':'(1, 0, 0)')+')',
        '        tensor = calc.run(point).tensor(row=0)',
        '        intensity[:, i] += weight * np.einsum("ij,wij->w", R.T @ projector @ R, tensor).real',
        'q = q / cell.angstrom_per_unit');
    }
  } else if (path) {
    const waypoints=route.effective.map(([label,...q])=>path_basis?path_basis.map(row=>M.dot(row,q)):q);
    lines.push('waypoints = '+rows(waypoints),'labels = '+py(p.path.map(w=>w[0])));
    if (split) lines.push('','def run_segment(waypoints, labels):');
    const start=lines.length;
    lines.push('line = sw.path(waypoints, frame="'+(path_basis?'hkl':'primitive')+'", labels=labels)',
      'cut = calc.run(line'+(p.domains?', domains=domain_rotations, domain_populations=domain_populations':'')+')',
      '# Keep one copy of each junction, including a return to the first Q.',
      'take = np.r_[True, np.diff(cut.axes["x"]) > 0]',
      'x = cut.axes["x"][take] / cell.angstrom_per_unit',
      'q = cut.q[take] / cell.angstrom_per_unit  # inverse angstroms');
    if (p.channel==='trace') lines.push('signal = cut.tensor().trace(axis1=-2, axis2=-1).real');
    else lines.push('signal = cut.intensity().values.copy()',
      '# At Q = 0 the browser uses +x as the neutron approach direction.',
      'for i in np.flatnonzero(np.linalg.norm(cut.q, axis=1) < 1e-12):',
      '    tensor = cut.tensor(row=int(i)).real',
      '    signal[i] = tensor[:, 1, 1] + tensor[:, 2, 2]');
    lines.push('intensity = signal[take].T');
    if (split) {
      for (let i=start;i<lines.length;i++) lines[i]='    '+lines[i];
      lines.push('    return x, q, intensity, cut.axes["ticks"] / cell.angstrom_per_unit','',
        'distances, momenta, spectra, marks = [], [], [], []',
        'offset = 0.0',
        'for a, b in zip([0, *breaks], [*breaks, len(labels)]):',
        '    u, points, values, positions = run_segment(waypoints[a:b], labels[a:b])',
        '    distances.append(offset + u)',
        '    momenta.append(points)',
        '    spectra.append(values)',
        '    marks.append(offset + positions)',
        '    offset += u[-1]',
        'x = np.concatenate(distances)',
        'q = np.vstack(momenta)',
        'intensity = np.hstack(spectra)',
        'ticks = np.concatenate(marks)');
    }
    lines.push('y = omega');
  } else {
    const a=plane?p.plane:p.powder,axes=M.periodic_axes(m.cell);
    const cells=plane&&a.sampling==='cells';
    const node_phase=cells||!saved||saved.interpolation_phase==='node';
    const interval=(lo,hi)=>'np.linspace('+[lo,hi,a.n].join(', ')+')';
    const vertical=plane&&a.min2!==undefined?interval(a.min2,a.max2):'x';
    lines.push('x = '+interval(a.min,a.max),
      ...((stat||integrated)&&!plane?[]:['y = '+(plane?vertical:'omega')]),'active = np.array('+py(periods?axes.map((_,i)=>i):axes)+', dtype=int)',
      'step = calc.step[active]', 'lengths = np.asarray(calc.grid)[active]',
      'direct = np.asarray(vectors)[active]','');
    if (plane) {
      const {origin,u,v}=planes.convert(m,a,'cartesian');
      lines.push('# Plane vectors in inverse angstroms.'+(stat?'':' Integrate [lo, hi).'),
        'origin, u, v = np.array('+rows([origin,u,v])+')',
        'def samples():','    for j, t in enumerate(y):','        for i, s in enumerate(x):',
        '            yield (j, i), (origin + s*u + t*v) * cell.angstrom_per_unit, 1.0');
    } else lines.push('# Fibonacci sphere at each radius, including the endpoints.',
      'angles = '+a.angles,'def samples():','    j = np.arange(angles)',
      '    z = 1 - 2 * (j + 0.5) / angles','    r = np.sqrt(1 - z*z)',
      '    phi = j * np.pi * (3 - np.sqrt(5))',
      '    directions = np.column_stack((r*np.cos(phi), r*np.sin(phi), z))',
      '    for i, radius in enumerate(x):','        for direction in directions:',
      '            yield i, direction * radius * cell.angstrom_per_unit, 1 / angles');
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
        ...(legacy_cells?[]:[
          '            # Half-open faces prefer the larger lifted primitive index tuple.',
          '            elif d >= 1 - 1e-11 and next(x for x in offset if x) > 0:',
          '                node += np.array(offset)','                moved = True']),
        '        if not moved:','            yield node, 1.0','            return',
        '    raise ValueError("Cannot locate the nearest momentum for this cell.")');
    } else lines.push('',node_phase?
      '# Apply basis phases at each lifted node before interpolating. Project at the detector Q.':
      '# Saved run used the detector Q for the phases of all contributing nodes.',
      'def nodes(g):','    low = np.floor(g).astype(int)','    for corner in np.ndindex(*(2,) * len(g)):',
      '        node = low + corner','        w = np.prod(1 - np.abs(g - node))','        if w:',
      '            yield node, w');
    if (!p.domains&&!stat) lines.push('','domain_rotations, domain_populations = [np.eye(3)], [1.0]');
    lines.push('','# Group by periodic grid node so that each tensor is solved once.',
      'uses = {}','for pixel, lab, share in samples():','    for R, weight in zip(domain_rotations, domain_populations):',
      '        q = lab @ R','        g = (direct @ q) * lengths / (2*np.pi)',
      '        g = np.where(np.abs(g - np.rint(g)) < 1e-9, np.rint(g), g)',
      '        for node, fraction in nodes(g):','            index = np.zeros(3, dtype=int)',
      '            index[active] = node % lengths',
      '            phase_q = '+(snap&&axes.length===3?'node @ step':node_phase?'q + (node - g) @ step':'q'),
      ...(snap&&ion?['            fraction *= ion(np.linalg.norm(phase_q) / cell.angstrom_per_unit)**2']:[]),
      '            uses.setdefault(tuple(index), []).append(',
      '                (pixel, '+(stat?(snap?'phase_q @ R.T':'lab'):(snap?'phase_q':'q'))+
        ', phase_q, '+(stat?'R':'R[0]')+', share * weight * fraction))');
    if (stat) lines.push('',
      'intensity = np.zeros('+(plane?'(len(y), len(x))':'len(x)')+')',
      'for index, requests in sorted(uses.items()):',
      '    data = '+response+'(index, frame="grid", sites=True, '+(dip?.approach?'approach=grid_direction, ':'')+options+')',
      '    tensor = data.'+part+'.reshape(len(positions), 3, len(positions), 3)',
      '    for pixel, lab, phase_q, R, weight in requests:',
      '        phase = np.exp(-1j * (positions @ phase_q))',
      '        phased = np.einsum("i,iajb,j->ab", phase, tensor, phase.conj())',
      '        intensity[pixel] += weight * project(R @ phased @ R.T, lab)');
    else {
    lines.push(
      '',integrated?'intensity = np.zeros(len(x))':'intensity = np.zeros((len(y), len(x)))',
      'for index, requests in sorted(uses.items()):','    point = sw.point(index, frame="grid", approach='+(dip?.approach?'grid_direction':'(1, 0, 0)')+')',
      '    cut = calc.run(point, keep="sites"'+(plane||integrated?', energy_window=(lo, hi)':'')+')',
      '    response = cut.array("sites", row=0).sum(axis=0)',
      '    for pixel, q, phase_q, approach, weight in requests:',
      '        phase = np.exp(-1j * (positions @ phase_q))','        projector = np.eye(3)');
    if (p.channel==='neutron') lines.push('        norm = np.linalg.norm(q)',
      '        direction = q / norm if norm >= 1e-12 else approach',
      '        projector -= np.outer(direction, direction)');
    lines.push('        coeff = np.kron(np.outer(phase, phase.conj()), projector)',
      '        value = np.einsum("ij,wij->w", coeff, response).imag',
      plane||integrated?'        intensity[pixel] += weight * value[0]':'        intensity[:, pixel] += weight * value');
    }
  }
  if (ion&&!snap) {
    lines.push('','# Common magnetic form factor at the requested |Q| in inverse angstroms.');
    if (plane) lines.push('lab_q = origin + x[None, :, None] * u + y[:, None, None] * v',
      'radius = np.linalg.norm(lab_q, axis=-1)');
    else if (path) lines.push('radius = np.linalg.norm(q, axis=-1)'+(stat?' / cell.angstrom_per_unit':''));
    else lines.push('radius = x');
    lines.push('intensity *= ion(radius)**2');
  }
  if (split) lines.push('segment = np.cumsum(np.r_[True, np.diff(x) == 0])',
    'for i in reversed(breaks):',
    '    labels[i-1:i+1] = [labels[i-1] + " | " + labels[i]]',
    'ticks = np.delete(ticks, breaks)');
  const colour=stat&&['xy','xz','yz'].includes(component.slice(-2))?'cmap="RdBu_r"':
    first?'cmap="cubehelix_r", vmin=min(0, intensity.min())':'cmap="cubehelix_r", vmin=0';
  lines.push('','if __name__ == "__main__":','    import matplotlib.pyplot as plt','',
    '    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",',
    '                         "axes.formatter.use_mathtext": True, "text.usetex": False,',
    '                         "pdf.fonttype": 42, "ps.fonttype": 42})',
    '    # STIXGeneral needs Mathtext for Unicode subscript digits. Never parse user TeX.',
    '    import re',
    '    def literal(text):',
    '        if "$" in text or "\\\\" in text:',
    '            return text',
    '        digits = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")',
    '        return re.sub("[₀-₉]+", lambda m: "$_{" + m[0].translate(digits) + "}$", text)',
    '',
    '    fig, ax = plt.subplots(layout="constrained")',
    ...(stat&&split?['    for n in np.unique(segment):',
    '        keep = segment == n',
    '        ax.plot(x[keep], intensity[keep], color="#b62321")',
    '    ax.set_ylabel('+py(ylabel)+')']:(stat||integrated)&&!plane?['    ax.plot(x, intensity, color="#b62321")','    ax.set_ylabel('+py(ylabel)+')']:[
    '    image = ax.pcolormesh(x, y, intensity, '+colour+', shading="nearest")',
    '    fig.colorbar(image, ax=ax, label='+py(stat?ylabel:'Intensity')+')']),
    '    title = literal(name)',
    '    ax.set_title(title, fontsize=12, parse_math=title != name)');
  if (split) lines.push('    for i in np.flatnonzero(np.diff(segment)):',
    '        ax.axvline(x[i], color="0.25", linewidth=0.8)');
  if (path) lines.push('    tick_labels = [literal(label) for label in labels]',
    '    ax.set_xticks('+(stat||split||dip?'ticks':'cut.axes["ticks"] / cell.angstrom_per_unit')+', tick_labels, parse_math=False)',
    '    for artist, label in zip(ax.get_xticklabels(), labels):',
    '        artist.set_parse_math(artist.get_text() != label)',
    '    ax.set_xlim(x[0], x[-1])');
  if (plane) {
    // pcolormesh uses the scan parameters, even when the viewer is rotated.
    const unit=p.plane.basis==='cartesian'?'\\mathrm{Å}^{-1}':'\\mathrm{r.l.u.}';
    const [h,k]=planes.scan_labels(p.plane).map(s=>py('$'+s+'\\,('+unit+')$'));
    lines.push('    ax.set(xlabel='+h+', ylabel='+k+', xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))',
      '    ax.set_aspect(np.linalg.norm(v) / np.linalg.norm(u))');
  }
  else if (!stat&&!integrated) lines.push('    ax.set_ylabel("Energy (meV)")');
  if (p.kind==='powder') lines.push('    ax.set_xlabel(r"$|\\mathbf{Q}|\\,(\\mathrm{Å}^{-1})$")');
  lines.push('    plt.show()','');
  return lines.join('\n');
}
// A saved result may have been computed by an older Studio, or predate
// provenance entirely. Only emit well-formed fields into executable scripts.
function python_build(build,stat) {
  const worker=stat?'swim-static.js':'spin-waves.js';
  const digest=build?.workers?.[worker];
  if (!/^[a-zA-Z0-9._+-]+$/.test(build?.version??'')||!/^[a-f0-9]{64}$/.test(digest??''))
    return ['# Solver revision not recorded.'];
  const lines=['# Swim Studio '+build.version];
  if (/^[a-f0-9]{40,64}(-dirty)?$/.test(build.revision??'')) lines.push('# Source revision '+build.revision);
  lines.push('# '+worker+' SHA256 '+digest);
  return lines;
}
function save_python(m,p,build=globalThis.swim_build,saved) {
  try {download(slug(m.name)+mori_suffix(p)+'.py',python_script(m,p,build,saved),'text/x-python;charset=utf-8');}
  catch(e) {message(e);}
}
if (typeof module!=='undefined') module.exports=python_script;
