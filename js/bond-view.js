'use strict';

// Visual priorities only. Never change a link, its stored tensor or its weight.
const BondView=(()=>{
  const M=typeof module!=='undefined'?require('./model.js'):Model;

  // Largest singular value. One-sided Jacobi orthogonalises the rows without
  // losing precision at repeated singular values (e.g. pure DM exchange).
  function strength(J) {
    if (typeof J==='number') return Math.abs(J);
    const scale=Math.max(...J.flat().map(Math.abs));
    if (!scale) return 0;
    const rows=J.map(row=>row.map(t=>t/scale));
    for (let sweep=0;sweep<10;sweep++) {
      let changed=false;
      for (let i=0;i<2;i++) for (let j=i+1;j<3;j++) {
        const a=rows[i],b=rows[j],dot=M.dot(a,b);
        if (Math.abs(dot)<1e-15) continue;
        const angle=.5*Math.atan2(2*dot,M.dot(a,a)-M.dot(b,b));
        const c=Math.cos(angle),s=Math.sin(angle);
        for(let k=0;k<3;k++) [a[k],b[k]]=[c*a[k]+s*b[k],c*b[k]-s*a[k]];
        changed=true;
      }
      if (!changed) break;
    }
    return scale*Math.max(...rows.map(M.norm));
  }

  function priorities(model) {
    const active=[];
    model.groups.forEach((g,index)=>{
      let score=-1;
      for(const link of g.links) {
        if (M.cut_bond(model.cell,link)) continue;
        if (!model.symmetry) {score=strength(g.J);break;}
        score=Math.max(score,strength(link.J));
      }
      if (score>0) active.push({index,score});
    });
    active.sort((a,b)=>b.score-a.score);
    const [first,second,third]=active;
    if (!first?.score) return {indices:[],tied:0};
    // Never split a tied tier at the two-colour limit. Allow for roundoff
    // when symmetry rotates a tensor.
    const tied=(a,b)=>Math.abs(a.score-b.score)<=1e-8*a.score;
    if (third && tied(first,third)) {
      const leaders=active.filter(x=>tied(first,x)).map(x=>x.index);
      return {indices:[],tied:leaders.length,peers:new Set(leaders)};
    }
    const indices=[first.index];
    // Reversing a bond transposes its tensor. Allow for a few rounding
    // steps in the two norms at the inclusive quarter-strength boundary.
    const threshold=.25*(1-32*Number.EPSILON);
    if (second && (!third || (second.score/first.score>=threshold && !tied(second,third))))
      indices.push(second.index);
    return {indices,tied:0};
  }

  function layers(model,options,selection) {
    if (selection.draft||selection.preview||selection.first) return null;
    if (selection.bonds) return selection.bonds;
    if ((selection.bondMode??options.bonds)!=='strongest') return null;
    if (model.groups.length<2) return null;
    return priorities(model);
  }

  // Manual inspection is independent of the automatic ranking. Only sites
  // incident to the selected exchange make useful centres.
  function inspection(model,group,compare,centre,mode) {
    const indices=[group];
    if (model.groups[compare]&&compare!==group) indices.push(compare);
    let centres;
    for (const index of indices) {
      const sites=new Set();
      for (const link of model.groups[index].links)
        if (!M.cut_bond(model.cell,link)) {sites.add(link.a);sites.add(link.b);}
      centres=centres?new Set([...centres].filter(i=>sites.has(i))):sites;
    }
    if (!centres.size&&mode==='site') mode='network';
    if (!centres.has(centre)) centre=centres.values().next().value;
    return {indices,centres,centre,mode};
  }

  function isolate(scene,plan) {
    const local=plan.mode==='site'&&plan.centre!=null;
    const home=n=>n.central&&n.i===plan.centre;
    const endpoints=new Set();
    scene.rods=scene.rods.filter(({a,b,index})=>{
      if (!plan.indices.includes(index)||local&&!home(a)&&!home(b)) return false;
      endpoints.add(a);endpoints.add(b);
      return true;
    });
    scene.cuts=scene.cuts.filter(c=>!local&&plan.indices.includes(c.index));
    scene.nodes=scene.nodes.filter(n=>endpoints.has(n)||!local&&n.displayed);
    return scene;
  }

  // Each miniature uses actual incident displacements at the chosen centre.
  // If a class misses that site use its own first active endpoint instead.
  function glyphs(model,plan,colours) {
    const items=[];
    for (const svg of document.querySelectorAll('.orbit-glyph')) {
      const index=Number(svg.dataset.orbit);
      const links=model.groups[index].links.filter(l=>!M.cut_bond(model.cell,l));
      const centre=links.some(l=>l.a===plan?.centre||l.b===plan?.centre)?plan.centre:links[0]?.a;
      const vectors=[];
      let radius=0;
      for(const {a,b,shift} of links) if (centre===a||centre===b) {
        const v=M.cartesian(model.cell,M.sub(M.add(model.sites[b].position,shift),model.sites[a].position));
        radius=Math.max(radius,M.norm(v));
        if (centre===a) vectors.push(v);
        if (centre===b) vectors.push(M.mul(v,-1));
      }
      svg.style.color=colours[plan?.indices.indexOf(index)]||'#747c86';
      svg.innerHTML='<path fill="none" stroke="currentColor" stroke-width="1.8"/>'+
        '<path fill="none" stroke="currentColor" stroke-linecap="round" stroke-width="4.5"/>'+
        '<circle r="3" fill="#242729"/>';
      items.push({svg,vectors:radius?vectors.map(v=>M.mul(v,16/radius)):[]});
    }
    return project=>{
      for (const {svg,vectors} of items) {
        let lines='',tips='';
        for (const v of vectors) {
          const [x,y]=project(v),xy=x.toFixed(1)+' '+y.toFixed(1);
          lines+='M0 0L'+xy;tips+='M'+xy+'h0';
        }
        svg.children[0].setAttribute('d',lines);
        svg.children[1].setAttribute('d',tips);
      }
    };
  }

  function legend(el,model,plan,colours) {
    el.hidden=!plan||(!plan.indices.length&&!plan.tied);
    if (el.hidden) {el.replaceChildren();return;}
    if (plan.tied) {el.textContent=plan.tied+' tied exchanges';return;}
    el.innerHTML=plan.indices.map((index,i)=>
      '<span><i style="background:'+colours[i]+'"></i><span class="bond-name">'+
      math_name(model.groups[index].name)+'</span></span>').join('');
  }
  return {strength,priorities,layers,legend,inspection,isolate,glyphs};
})();
if(typeof module!=='undefined') module.exports=BondView;
