"use strict";
// Ordinary symmetry editor inputs. Each bond gives the two site indices,
// its current primitive translation and the independent editor coefficients.
// No example identifier is kept in the model or consulted by the solver.
const Examples=(()=>{
  const node=typeof module!=='undefined';
  const M=node?require('./model.js'):Model;
  const S=node?require('./symmetry.js'):Symmetry;
  const plan_for=node?require('./scattering.js').defaultPlan:defaultPlan;
  const zero=[0,0,0],up=[0,0,1],down=[0,0,-1];
  const coplanar=[[1,0,0],[-.5,Math.sqrt(3)/2,0],[-.5,-Math.sqrt(3)/2,0]];
  const gamma=['Γ',0,0,0];
  // Labels follow the *chemical* Brillouin zone. Waypoints are expressed
  // in the primitive reciprocal basis of each magnetic cell.
  const square=[gamma,['X',.5,-.5,0],['M',1,0,0],gamma];
  const hex=[gamma,['M',.5,0,0],['K',1/3,1/3,0],gamma];
  const pyrochlore=[gamma,['X',.5,0,.5],['L',.5,.5,.5],gamma];
  const neel={number:61,letters:'c',params:{a:Math.SQRT2},bonds:[[0,1,[-1,0,0],[1,0,0,0]]]};
  const titanate={dimension:3,number:227,letters:'d'};
  // In Cartesian spin coordinates g = g_perp I + (g_parallel - g_perp) z zᵀ.
  // The representative local z axis is [111]. The editor propagates g.
  const trigonal=(perp,parallel)=>[(2*perp+parallel)/3,(parallel-perp)/3];
  const u=.2157105662830532,v=.9523328741504669;
  const cant=Math.sqrt(1-.9**2);
  const entries=[
    {...titanate,id:'yb',name:'Yb₂Ti₂O₇',subtitle:'Splayed ferromagnet',
      cue:'Compare the six ⟨100⟩ domains and their neutron intensities.',
      notes:'16d, Fd−3m. Local (Jzz, J±, J±±, Jz±) = (0.026, 0.074, 0.048, −0.159) meV. g⊥ = 4.17, g∥ = 2.14.',
      reference:'Thompson et al.',url:'https://arxiv.org/abs/1703.04506',
      units:10.026,g:trigonal(4.17,2.14),order:[[u,u,v],[-u,u,v],[-u,-u,v],[u,-u,v]],
      bonds:[[0,1,zero,[-.12720885014873082,-.04895331880577406,-.19860442507436546,-.27190663761154815]]],
      plan:{path:pyrochlore,L:12,spin:.5,hi:1.25,nw:250,delta:.012}},
    {...titanate,id:'er',name:'Er₂Ti₂O₇',subtitle:'ψ₂ order',
      cue:'Look for the pseudo-Goldstone peak near 0.031 meV at (220).',
      notes:'16d, Fd−3m. Local exchanges in the same order are (−0.025, 0.065, 0.042, −0.0088) meV. g⊥ = 5.97, g∥ = 2.45. The much smaller feature near zero is sensitive to pinning.',
      reference:'Savary et al.',url:'https://arxiv.org/abs/1204.1320',
      units:10.0727,g:trigonal(5.97,2.45),order:[[-2,1,1],[-2,-1,-1],[2,-1,1],[2,1,-1]],
      bonds:[[0,1,zero,[.057937707245437155,.0028516402170389197,-.11353114637728148,-.09929671956592222]]],
      plan:{path:[['(22−1)',.5,.5,2],['(220)',1,1,2],['(221)',1.5,1.5,2]],L:16,spin:.5,hi:.25,nw:500,delta:.002,pinning:1e-5}},
    {...neel,id:'square_af',name:'Square Heisenberg',subtitle:'Néel order',
      cue:'Compare the transverse magnon with the longitudinal continuum.',
      notes:'Nearest-neighbour J = 1 meV. The two-site magnetic cell is rotated by 45°. X and M label the original square zone.',
      order:[up,down],plan:{path:square,L:48,spin:.5,hi:3.5,nw:280,delta:.035,pinning:.0001}},
    {...neel,id:'square_field',name:'Square in a field',subtitle:'Canted Néel order',
      cue:'At 90% of saturation, follow the broadened branch from M to Γ.',
      notes:'J = 1 meV, h = 7.2 meV, hₛ = 8JS. The spins have opposite x components and a common z component h/hₛ. Vertex uses its own non-self-consistent calculation.',
      reference:'Mourigal, Zhitomirsky & Chernyshev',url:'https://arxiv.org/abs/1006.4838',
      field:[0,0,7.2],order:[[cant,0,.9],[-cant,0,.9]],
      plan:{path:square,L:48,spin:1,hi:9,nw:300,delta:.06,pinning:.0001}},
    {id:'triangular_af',name:'Triangular Heisenberg',subtitle:'120° order',
      cue:'Follow the noncollinear spin waves and two-magnon continuum.',
      notes:'The √3 × √3 cell splits the nearest neighbours into two bond orbits. Keep both J values equal for the Heisenberg model. K and M refer to the original triangular zone.',
      reference:'Chernyshev & Zhitomirsky',url:'https://arxiv.org/abs/0901.4803',
      number:80,letters:'ab',params:{a:Math.sqrt(3)},order:coplanar,
      bonds:[[0,1,[-1,-1,0],[1,0,0],'J1a'],[1,2,[-1,0,0],[1,0,0],'J1b']],
      plan:{path:[gamma,['K',1,0,0],['M',1,-.5,0],gamma],L:30,spin:1,hi:4.4,nw:275,delta:.07,pinning:.0003}},
    {id:'kagome_dm',name:'Kagome with DM',subtitle:'q = 0 order',
      cue:'Out-of-plane DM selects a chirality and lifts the flat mode.',
      notes:'J₁ = 1 meV, |Dᶻ| = 0.06 meV and J₂ = 0.03 meV. The reference bond has negative Dᶻ for the displayed 120° order. Set J₂ to zero to remove the weak dispersion of the harmonic flat mode.',
      reference:'Chernyshev & Zhitomirsky',url:'https://arxiv.org/abs/1508.06632',
      number:80,letters:'d',params:{a:2},order:coplanar,
      bonds:[[0,1,[0,-1,0],[1,-.06,0,0]],[0,1,[-1,-1,0],[.03,0,0,0]]],
      plan:{path:hex,L:36,spin:2.5,hi:6,nw:300,delta:.045,pinning:.0001}},
    {id:'kitaev',name:'Honeycomb Kitaev',subtitle:'[111] polarized',
      cue:'Inspect three orthogonal Ising exchanges generated by one bond.',
      notes:'Antiferromagnetic K = 1 meV and h = 1.5 meV. The cubic [111] direction of the Kitaev spin axes is the layer normal z.',
      reference:'McClarty et al.',url:'https://arxiv.org/abs/1802.04283',
      number:71,letters:'b',params:{a:Math.sqrt(3)},order:[up,up],field:[0,0,1.5],
      bonds:[[0,1,[-1,0,0],[1/3,-1/6,1/6,1/Math.sqrt(18)]]],
      plan:{path:hex,L:36,spin:.5,hi:2.5,nw:250,delta:.025}},
    {id:'stripe',name:'Square J₁–J₂',subtitle:'Stripe order',
      cue:'Compare the ordering point X with the accidental soft mode at Y.',
      notes:'All three nearest-neighbour orbits have J₁ = 1 meV. The diagonal orbit has J₂ = 0.8 meV. Labels use the original square zone.',
      reference:'Rau, McClarty & Moessner',url:'https://arxiv.org/abs/1805.00947',
      number:37,letters:'ab',params:{a:2,b:1},order:[up,down],
      bonds:[[0,0,[0,-1,0],[1,0,0],'J1a'],[0,1,[-1,0,0],[1,0,0],'J1b'],
        [1,1,[0,-1,0],[1,0,0],'J1c'],[0,1,[-1,-1,0],[.8,0,0,0,0],'J2']],
      plan:{path:[gamma,['X',1,0,0],['M',1,.5,0],['Y',0,.5,0],gamma],L:40,spin:1,hi:7,nw:280,delta:.05,pinning:.0001}}
  ];
  function project(id) {
    const e=entries.find(item=>item.id===id);
    M.ensure(e,'Unknown example.');
    const m=S.create(e.dimension??2,e.number);
    m.name=e.name+' · '+e.subtitle;
    m.units=e.units??1;
    Object.assign(m.symmetry.params,e.params);
    m.symmetry.orbits=[...e.letters].map(letter=>({letter,xyz:[...zero],...(e.g?{g:[...e.g]}:{})}));
    S.rebuild(m);
    m.sites.forEach((site,i)=>{
      site.order=M.unit(e.order[i]);
      site.field=[...(e.field||zero)];
    });
    for (const [i,[a,b,shift,values,name]] of e.bonds.entries()) {
      const analysis=S.analyse({a,b,shift:[...shift]},S.context(m));
      S.addExchange(m,analysis,name||'J'+(i+1),[...values]);
    }
    const plan={...plan_for('square'),intensity:'log',...e.plan,path:e.plan.path.map(q=>[...q])};
    return {version:2,model:S.rebuild(m),plan};
  }
  return {entries,project};
})();
if (typeof module!=='undefined') module.exports=Examples;
