"use strict";
// Ordinary symmetry editor inputs. Each bond gives the two site indices,
// its current primitive translation and the independent editor coefficients.
// No example identifier is kept in the model or consulted by the solver.
const Examples=(()=>{
  const node=typeof module!=='undefined';
  const M=node?require('./model.js'):Model;
  const S=node?require('./symmetry.js'):Symmetry;
  const plan_for=node?require('./scattering.js').defaultPlan:defaultPlan;
  const iteration_settings=node?require('./scattering.js').quartic_options:quartic_options;
  const zero=[0,0,0],up=[0,0,1],down=[0,0,-1];
  const coplanar=[[1,0,0],[-.5,Math.sqrt(3)/2,0],[-.5,-Math.sqrt(3)/2,0]];
  const gamma=['Γ',0,0,0];
  // Labels follow the *chemical* Brillouin zone. Waypoints are expressed
  // in the primitive reciprocal basis of each magnetic cell.
  const square=[gamma,['X',.5,-.5,0],['M',1,0,0],gamma];
  const kitaev_path=[['Γ′',1,0,0],['M',.5,0,0],gamma,['K',1/3,1/3,0],['M′',.5,.5,0]];
  // Cubic path in examples/yb_cut.py, expressed in the fcc primitive basis.
  const scheie=[['(000)',0,0,0],['(2 −2 0)',-1,1,0],['(200)',0,1,1],['(000)',0,0,0]];
  const iridium_a=9.663,iridium_extent=2.96*2*Math.PI/iridium_a;
  // One bc layer. The physical axes (b,c,a) become (x,y,z).
  // The classical minimum solves J sin(2πk) + J′ sin(πk) + D cos(πk) = 0.
  // Each primitive step advances b/2 and one of ±c/2.
  const cu_b=7.607,cu_c=12.394,cu_turn=.5532805259770576/2;
  // 16d sites at z=1/2, 1/4, 1/2, 1/4 in the wrapped fcc cell. A +z
  // helix advances by 2π qz / 4 between successive Cr planes. The
  // reference order already contains this phase within the basis.
  const qz=8/17,phase=-Math.PI*qz/2,lower=[Math.cos(phase),Math.sin(phase),0];
  // Conventional (H,0,L) in the primitive fcc basis. Connect G and P
  // directly with transverse legs either side. Every primitive
  // coordinate is 0 or ±qz/2 so the legs stay dense on rounded cubic grids.
  const h0l=(h,l,label)=>[label,l/2,(h+l)/2,h/2];
  // Specify the exchange once on the chemical lattice. The orientations
  // keep the magnetic translations and the neutron projection in the same
  // lab frame as the original cuts, including the canted square spins.
  const nearest=[0,0,[-1,0,0],[1,0,0],'J1'];
  const square_parent={number:61,params:{a:1}};
  const t=Math.SQRT1_2,r=Math.sqrt(3)/2;
  // The 1b parent puts the two spins at (0,½) and (½,0) in that order.
  const neel={...square_parent,letters:'b',bonds:[nearest],
    orientation:[[t,t,0],[-t,t,0],up],
    supercells:[{transform:[[1,-1,0],[1,1,0],up]}]};
  const triangle={number:80,letters:'a',params:{a:1},bonds:[nearest],
    orientation:[[r,-.5,0],[.5,r,0],up],
    supercells:[{transform:[[2,1,0],[-1,1,0],up]}]};
  const triangle_path=[gamma,['K',1,0,0],['M',1,-.5,0],gamma];
  // Explicit local convention of the tabulated exchange parameters.
  const titanate={dimension:3,number:227,letters:'d',axes:M.make_axes([-2,1,1],[1,1,1])};
  // In Cartesian spin coordinates g = g_perp I + (g_parallel - g_perp) z zᵀ.
  // The representative local z axis is [111]. The editor propagates g.
  const trigonal=(perp,parallel)=>[(2*perp+parallel)/3,(parallel-perp)/3];
  const u=.2157105662830532,v=.9523328741504669;
  const cant=Math.sqrt(1-.9**2);
  // Optional starting values never enter a model, a default plan or a saved file.
  const suggestions=new WeakMap();
  // Spin-only examples specify h = g μB B to keep their reduced fields
  // fixed. Material examples with a measured tensor provide its coefficients.
  const spin_g=2;
  function lattice(id,spin) {
    const m=M.template(id,spin);
    for (const s of m.sites) s.frame=M.matrix(spin_g);
    return m;
  }
  const entries=[
    {...neel,id:'square_af',name:'Square Heisenberg',subtitle:'Néel order',
      cue:'Compare the transverse magnon with the longitudinal continuum.',
      notes:String.raw`Nearest-neighbour $J = 1$ meV. The two-site magnetic cell is rotated by $45^\circ$. $X$ and $M$ label the original square zone.`,
      quartic:{mu:0,mixing:1},
      order:[up,down],spin:.5,plan:{path_basis:'conventional',path:square,L:96,hi:3.5,nw:280,delta:.035,pinning:.0001}},
    {...neel,id:'square_field',name:'Square in a field',subtitle:'Canted Néel order',
      cue:String.raw`At $90\%$ of saturation, follow the broadened branch from $M$ to $\Gamma$.`,
      notes:'$J = 1$ meV, $h = 7.2$ meV, $h_s = 8JS$. The spins have opposite $x$ components and a common $z$ component $h/h_s$. Swim uses its own non-self-consistent calculation.',
      reference:'Mourigal, Zhitomirsky & Chernyshev',url:'https://arxiv.org/abs/1006.4838',
      zeeman:[0,0,7.2],order:[[cant,0,.9],[-cant,0,.9]],
      spin:1,plan:{path_basis:'conventional',path:square,L:96,hi:9,nw:300,delta:.06,pinning:.0001}},
    {...square_parent,letters:'a',id:'stripe',name:'Square J₁–J₂',subtitle:'Stripe order',
      cue:'Compare the ordering point $X$ with the accidental soft mode at $Y$.',
      notes:'Edit $J_1 = 1$ meV for all nearest neighbours and $J_2 = 0.8$ meV for both diagonals. The stripe order doubles the cell along the first lattice vector.',
      reference:'Rau, McClarty & Moessner',url:'https://arxiv.org/abs/1805.00947',
      bonds:[nearest,[0,0,[-1,-1,0],[.8,0,0],'J2']],
      supercells:[{transform:[[2,0,0],[0,1,0],up]}],order:[up,down],
      quartic:{mu:1,mixing:.8},
      spin:1,plan:{path_basis:'conventional',path:[gamma,['X',1,0,0],['M',1,.5,0],['Y',0,.5,0],gamma],L:80,hi:7,nw:280,delta:.05,pinning:.0001}},
    {...triangle,id:'triangular_af',name:'Triangular Heisenberg',subtitle:'120° order',
      cue:'Follow the noncollinear spin waves and two-magnon continuum.',
      notes:String.raw`The $\sqrt3 \times \sqrt3$ magnetic cell shares one nearest-neighbour exchange, $J_1 = 1$ meV. $K$ and $M$ refer to the original triangular zone.`,
      reference:'Chernyshev & Zhitomirsky',url:'https://arxiv.org/abs/0901.4803',
      order:coplanar,spin:2.5,plan:{path_basis:'conventional',path:triangle_path,L:60,hi:11,nw:440,delta:.09,pinning:.0003}},
    {...triangle,id:'triangular_uud',name:'Triangular plateau',subtitle:'Up–up–down order',
      cue:'At $K$, compare the two low-energy peaks with the soft linear modes.',
      notes:'$J = 1$ meV and $h = 3JS = 1.5$ meV along $z$. The three spins give one third of saturation. Small pinning regularizes the harmonic zeros. This is a spectrum at one field. Finding the plateau boundaries requires a separate stability analysis.',
      reference:'Chubukov & Golosov',url:'https://doi.org/10.1088/0953-8984/3/1/005',
      order:[down,up,up],zeeman:[0,0,1.5],
      spin:.5,plan:{path_basis:'conventional',path:triangle_path,L:72,hi:4.2,nw:420,delta:.02,pinning:1e-5}},
    {id:'honeycomb_dm',name:'Honeycomb ferromagnet',subtitle:'Second-neighbour DM',
      cue:'Follow the gap at $K$ between the two magnon bands.',
      notes:'$J_1 = -1$ meV, $D_2^z = 0.3$ meV and $h = 1$ meV along $z$. The second-neighbour DM circulates in opposite senses on the two triangular sublattices. Set $D_2^z$ to zero to close the gap at $K$.',
      number:80,letters:'b',params:{a:Math.sqrt(3)},order:[up,up],zeeman:[0,0,1],
      bonds:[[0,1,[-1,0,0],[-1,0,0],'J1'],[0,0,[-1,-1,0],[0,.3,0,0],'D2']],
      spin:.5,plan:{path:[['Γ',1,0,0],['K',4/3,1/3,0],['M',1.5,0,0],['Γ',1,0,0]],
        L:144,hi:4.25,nw:425,delta:.015}},
    {id:'kitaev',name:'Honeycomb Kitaev',subtitle:'[111] polarized',
      cue:'Inspect the $XX$, $YY$ and $ZZ$ tensors generated by one bond.',
      notes:'Antiferromagnetic $K = 1$ meV and $h = 1.5$ meV. The exchange and order use cubic spin axes. The $[111]$ spin direction is the layer normal $z$.',
      reference:'McClarty et al.',url:'https://arxiv.org/abs/1802.04283',
      number:71,letters:'b',params:{a:Math.sqrt(3)},order:[[1,1,1],[1,1,1]],zeeman:[0,0,1.5],
      spin_axes:M.transpose([[1,-Math.sqrt(3),Math.SQRT2],[1,Math.sqrt(3),Math.SQRT2],[-2,0,Math.SQRT2]].map(M.unit)),
      bonds:[[0,1,[-1,0,0],[1/3,2/3,0,0]]],
      spin:.5,plan:{path:kitaev_path,L:72,hi:2.5,nw:250,delta:.025}},
    {id:'kagome_fm',name:'Kagome ferromagnet',subtitle:'Second-neighbour DM',
      cue:'Compare the in-plane ferromagnet with the LSWT branches.',
      notes:String.raw`$J_1 = -1$ meV and $D_2^z = 0.3$ meV on the second-neighbour triangles. Spins lie along $y$, perpendicular to $\mathbf{D}_2$. The path is shifted by $(1,-1,0)$ to give the upper modes neutron weight at $\Gamma$.`,
      number:80,letters:'d',params:{a:2},order:[[0,1,0],[0,1,0],[0,1,0]],
      bonds:[[0,1,[0,-1,0],[-1,0,0,0],'J1'],[0,1,[-1,-1,0],[0,.3,0,0],'D2']],
      spin:.5,plan:{path:[['K',5/3,-4/3,0],['Γ',1,-1,0],['M',1.5,-1,0],['K',5/3,-4/3,0]],
        L:120,hi:3.6,nw:360,delta:.025,pinning:.0001}},
    {id:'kagome_dm',ion:'fe3+',name:'Kagome antiferromagnet',subtitle:'q = 0 order with DM',
      cue:'Out-of-plane DM selects a chirality and lifts the flat mode.',
      notes:String.raw`A single layer of iron jarosite with Fe³⁺ and $a \simeq 7.30$ Å. $J_1 = 3.34$ meV, $|D^z| = 0.06 J_1$ on nearest neighbours and $J_2 = 0.03 J_1$. The first triangle follows Fig. 10. The extra zone shows how neutron weights change with $\mathbf{Q}$.`,
      reference:'Chernyshev & Zhitomirsky',url:'https://arxiv.org/abs/1508.06632',
      number:80,letters:'d',params:{a:2},units:7.30/2,order:coplanar,
      bonds:[[0,1,[0,-1,0],[3.34,-.06*3.34,0,0]],[0,1,[-1,-1,0],[.03*3.34,0,0,0]]],
      spin:2.5,plan:{path:[gamma,['X',2/3,-1/3,0],['Y',.5,0,0],gamma,
        ['Γ′',1,0,0],['X′',5/3,-1/3,0],['Y′',1.5,0,0],['Γ′',1,0,0]],
        L:72,hi:40,nw:500,delta:.16,pinning:.000334}},
    {id:'cs2cucl4',ion:'cu2+',name:'Cs₂CuCl₄',subtitle:'Single-layer spiral',
      cue:String.raw`Turn on LSWT to compare the three harmonic branches with the nonlinear spectrum.`,
      notes:String.raw`One $bc$ layer with $(x,y,z)=(b,c,a)$. The chains have $J=0.374$ meV. Both zigzags along positive $b$ have $J'=0.128$ meV and $D_z=-0.020$ meV. Crystal labels $(0,k,l)$ correspond to layer coordinates $(k,l)$. The classical pitch $k=0.55328$ rounds to $26/47$ on the $188^2$ grid. The measured pitch is about $0.530$. The nonlinear response keeps the classical pitch and includes the two-magnon continuum. Perturbative intensities can be negative. The small pinning $5\times10^{-6}$ meV is numerical.`,
      reference:'Veillette, James & Essler',url:'https://doi.org/10.1103/PhysRevB.72.134429',
      number:35,letters:'a',params:{a:1,b:cu_c/cu_b},units:cu_b,g:[2.08,2.30,2.20],spin:.5,
      order:[[1,0,0]],spiral:{q:[cu_turn,cu_turn,0],axis:up,basis:'conventional'},
      bonds:[[0,0,[1,1,0],[.374,0,0,0],'J'],[0,0,[1,0,0],[.128,-.020,0,0,0],'J′']],
      plan:{spiral_q:'nearest',waypoint_q:'nearest',path_basis:'conventional',
        path:[gamma,['Q',cu_turn,cu_turn,0],['(010)',.5,.5,0],['(011)',0,1,0],gamma],
        L:188,hi:.55,nw:300,delta:.008,pinning:5e-6,
        plane:{basis:'conventional',sampling:'cells',origin:[0,0,0],u:[1,0,0],v:[0,1,0],min:-1,max:1,n:189},
        windows:{plane:{lo:.14,hi:.18,nw:20}}}},
    {id:'zncr2se4',ion:'cr3+',name:'ZnCr₂Se₄',subtitle:'Incommensurate helix',
      cue:String.raw`Cross the Goldstone ($G$) and pseudo-Goldstone ($P$) modes in the $H0L$ plane.`,
      notes:String.raw`One $[001]$ domain of the cubic Cr³⁺ spinel, $a=10.497$ Å, $g=1.996$. The four shells have $J_1=-2.876$, $J_2=0.034$, $J_{3a}=J_{3b}=0.490$ and $J_4=-0.041$ meV. The grid uses $q_z=8/17$ near the measured $0.468$. Follow $(H,0,q_z)$ to $G=(0,0,q_z)$, cross diagonally to $P=(q_z,0,0)$, then follow $(q_z,0,L)$. Nonlinear spin waves use the suggested pinning field $1.843\times 10^{-4}$ meV for the $34^3$ grid. The peak at $P$ is near $0.58$ meV. For the unpinned comparison, choose Linear and set pinning to zero. The measured $0.166(7)$ meV pseudo-Goldstone gap along $[100]$ arises beyond linear theory. Plane shows $(H,0,L)$ near $0.2$ meV.`,
      reference:'Tymoshenko et al. · PRX (2017)',url:'https://doi.org/10.1103/PhysRevX.7.041049',
      dimension:3,number:227,letters:'d',units:10.497,g:[1.996,0],spin:1.5,
      spiral:{q:[qz/2,qz/2,0],axis:up,basis:'conventional',follow_basis:true},order:[[1,0,0],lower,[1,0,0],lower],
      bonds:[[0,1,zero,[-2.876,0,0,0]],[0,1,[0,0,1],[.034,0,0,0,0,0]],
        [0,0,[-1,0,0],[.490,0,0,0],'J3a'],[0,0,[-1,0,1],[.490,0,0,0],'J3b'],
        [0,1,[0,-1,1],[-.041,0,0,0,0,0],'J4']],
      plan:{spiral_q:'exact',path_basis:'conventional',
        path:[h0l(-qz,qz,'(−q 0 q)'),h0l(0,qz,'G'),h0l(qz,0,'P'),h0l(qz,-qz,'(q 0 −q)')],
        // Lorentzian half width from the IN5 elastic FWHM of 0.084 meV.
        // Set sensible pinning field on the default 34³ grid.
        L:34,hi:1,nw:200,delta:.042,pinning:.00018429229367437078,
        plane:{basis:'conventional',sampling:'cells',origin:[0,0,0],u:[1,0,0],v:[0,0,1],min:-1,max:1,n:35},
        windows:{plane:{lo:.18,hi:.22,nw:8}}}},
    // Cubic (1,0,1/2) gives four translation phases on the FCC lattice.
    {id:'k2ircl6',ion:'ir4+',name:'K₂IrCl₆',subtitle:'Type-III antiferromagnet',
      cue:String.raw`Look for the quartic gap at $(001)$. Choose Domains → Domain average for all three orientations.`,
      notes:String.raw`One $Z$ domain of the fcc Heisenberg–Kitaev model, in cubic coordinates. The conventional cell has $a=9.663$ Å. High-field ESR gives isotropic $g=1.79$ (Phys. Rev. B 104, 184404). One nearest-neighbour orbit has $J=0.74$ and $K=0.15$ meV. The editor separates the isotropic part $J+K/3=0.79$ meV from the traceless anisotropy. Quartic iteration starts at $\mu=0.1$ meV with pinning off. Compare the lowest dressed band at $(001)$ with the notebook gap of $0.6553$ meV. “Use linear settings” restores the reference with $\eta=10^{-9}$ meV. The harmonic spin reduction is singular as pinning vanishes. Choose Domains → Domain average to combine the $Z$, $X$ and $Y$ intensities. Plane shows $(h,k,0)$ at $1.2\pm0.15$ meV for the same domain.`,
      reference:'Wang et al. · PRX (2025)',url:'https://doi.org/10.1103/PhysRevX.15.021021',
      dimension:3,number:225,letters:'a',params:{a:1},units:iridium_a,g:[1.79],
      supercells:[{q:[[.25,.75,.5]]}],order:[up,up,down,down],
      bonds:[[0,0,[1,0,0],[.79,.10,0]]],
      quartic:{mu:.1,mixing:.5,pinning:0},linear_reference:{pinning:1e-9},
      spin:.5,plan:{path_basis:'conventional',path:[['(001)',0,0,1],['(000)',0,0,0],['(010)',0,-1,-.5],['(110)',-1,-1,0],
        ['(000)',0,0,0],['(½½½)',-.5,-.5,.5]],L:12,hi:3.2,nw:320,delta:.07,self_consistent:'quartic',
        plane:{basis:'cartesian',sampling:'cells',origin:[0,0,0],u:[1,0,0],v:[0,1,0],
          min:-iridium_extent,max:iridium_extent,n:75},
        windows:{plane:{lo:1.05,hi:1.35,nw:30}}}},
    {id:'lu',ion:'v4+',name:'Lu₂V₂O₇',subtitle:'Heisenberg ferromagnet with DM',
      cue:String.raw`At $\Gamma^\prime$ (cubic $020$), turn on LSWT to compare the optical peaks with the harmonic modes.`,
      notes:String.raw`V⁴⁺ on 16c in $Fd\bar{3}m$. The cubic cell has $a=9.94$ Å. One $[111]$ domain at zero field, with the spin-only estimate $g = 2$ and nearest-neighbour $J = -8.22$ meV. Indirect DM has magnitude 1.50 meV. On A1 → A2, $\mathbf{D} = (1.50/\sqrt{2})(0,1,-1)$ meV. Set $D_y$ to zero to recover the Heisenberg limit.`,
      reference:'Mena et al.',url:'https://doi.org/10.1103/PhysRevLett.113.047202',
      dimension:3,number:227,letters:'c',units:9.94,g:trigonal(2,2),
      order:[[1,1,1],[1,1,1],[1,1,1],[1,1,1]],
      bonds:[[0,1,zero,[-8.22,1.5/Math.SQRT2,0,0]]],
      spin:.5,plan:{path:[['X′',1.5,.5,1],['Γ′',1,0,1],['X',.5,0,.5],['W',.5,.25,.75],['K',.375,.375,.75],gamma],
        L:32,hi:40,nw:400,delta:.25,pinning:.0001}},
    {...titanate,id:'yb',ion:'yb3+',name:'Yb₂Ti₂O₇',subtitle:'Splayed ferromagnet',
      cue:String.raw`Compare domains along the $(000)$–$(2\,{-2}\,0)$–$(200)$–$(000)$ cut.`,
      notes:String.raw`Scheie et al., Fig. 2 path in cubic coordinates, $a=10.026$ Å. Zero field, one $[001]$ domain, Thompson exchanges $(J_{zz},J_{\pm},J_{\pm\pm},J_{z\pm}) = (0.026,0.074,0.048,-0.159)$ meV. $g_\perp = 4.17$, $g_\parallel = 2.14$. The zero-field nonlinear response can be unstable near $K$.`,
      reference:'Scheie et al.',url:'https://jeffrau.ca/assets/papers/ybtio-2025.pdf#page=3',
      units:10.026,g:trigonal(4.17,2.14),order:[[u,u,v],[-u,u,v],[-u,-u,v],[u,-u,v]],
      bonds:[[0,1,zero,[-.12720885014873082,-.04895331880577406,-.19860442507436546,-.27190663761154815]]],
      spin:.5,plan:{path:scheie,L:32,hi:1.25,nw:250,delta:.012}},
    {...titanate,id:'er',ion:'er3+',name:'Er₂Ti₂O₇',subtitle:'ψ₂ order',
      cue:'Look for the pseudo-Goldstone peak near 0.031 meV at $(220)$.',
      notes:String.raw`16d, $Fd\bar{3}m$, $a=10.0727$ Å. Local $(J_{zz},J_{\pm},J_{\pm\pm},J_{z\pm}) = (-0.025,0.065,0.042,-0.0088)$ meV. $g_\perp = 5.97$, $g_\parallel = 2.45$. The much smaller feature near zero is sensitive to pinning.`,
      reference:'Savary et al.',url:'https://arxiv.org/abs/1204.1320',
      units:10.0727,g:trigonal(5.97,2.45),order:[[-2,1,1],[-2,-1,-1],[2,-1,1],[2,1,-1]],
      bonds:[[0,1,zero,[.057937707245437155,.0028516402170389197,-.11353114637728148,-.09929671956592222]]],
      spin:.5,plan:{path:[['(222)',2,2,2],['(220)',1,1,2],['(000)',0,0,0]],L:32,hi:1.2,nw:1200,delta:.002,pinning:1e-5}}
  ];
  function project(id) {
    const e=entries.find(item=>item.id===id);
    M.ensure(e,'Unknown example.');
    const m=S.create(e.dimension??2,e.number,e.spin);
    m.name=e.name+' · '+e.subtitle;
    m.units=e.units??1;
    if (e.spin_axes) m.spin_axes=M.clone(e.spin_axes);
    Object.assign(m.symmetry.params,e.params);
    if (e.orientation) m.symmetry.setting={orientation:M.clone(e.orientation)};
    m.symmetry.orbits=[...e.letters].map(letter=>({letter,xyz:[...zero],...(e.axes?{axes:M.clone(e.axes)}:{}),...(e.g?{g:[...e.g]}:{})}));
    S.rebuild(m);
    if (!e.g) {
      m.symmetry.orbits.forEach((o,i)=>o.g=S.project(S.moment_basis(m,i),M.matrix(spin_g)));
      S.rebuild(m);
    }
    for (const [i,[a,b,shift,values,name]] of e.bonds.entries()) {
      const analysis=S.analyse({a,b,shift:[...shift]},S.context(m));
      S.addExchange(m,analysis,name||'J'+(i+1),[...values]);
    }
    if (e.supercells) m.symmetry.supercells=M.clone(e.supercells);
    S.rebuild(m);
    m.sites.forEach((site,i)=>{
      site.order=M.unit(e.order[i]);
      site.field=e.zeeman?M.mul(e.zeeman,1/spin_g):[...zero];
    });
    if (e.spiral) m.spiral=M.clone(e.spiral);
    const {path,...settings}=e.plan;
    const plan={...plan_for('square',m.units),...M.clone(settings),path:path.map(q=>[...q])};
    if (e.ion) {
      m.ion=e.ion;
      plan.form_factor=true;
    }
    // The order search also needs these settings while self-consistency is off.
    if (e.quartic||plan.self_consistent==='quartic') Object.assign(plan,iteration_settings(plan),e.quartic);
    if (e.quartic) suggestions.set(m,e);
    return {version:M.project_version(m,plan),model:m,plan};
  }
  function linear_suggestion(m) {
    const reference=suggestions.get(m)?.linear_reference;
    if (reference) return {linear:true,...reference};
  }
  function equivalent_order(from,to) {
    if (suggestions.has(from)) suggestions.set(to,suggestions.get(from));
  }
  return {entries,lattice,project,equivalent_order,quartic_suggestion:m=>suggestions.get(m)?.quartic,linear_suggestion};
})();
if (typeof module!=='undefined') module.exports=Examples;
