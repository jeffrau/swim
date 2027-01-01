"use strict";
// Group only for display. The CSV always uses the original per-site data.
function group_averages(sites,expectations) {
  const number=v=>Math.abs(v)<1e-12?'0':Math.abs(v)<1e-5?v.toExponential(2):v.toFixed(5);
  const groups=[],by_display=new Map();
  for (const [i,{density,one,pair}] of expectations.entries()) {
    const values=[density,...one,...pair],display=values.map(number),key=display.join(',');
    if (!by_display.has(key)) by_display.set(key,[]);
    const matches=by_display.get(key);
    // A comparison against just one representative can hide a 2× tolerance
    // difference between the other members of the same row.
    let group=matches.find(g=>values.every((v,k)=>v-g.min[k]<=1e-12 && g.max[k]-v<=1e-12));
    if (!group) {
      group={min:[...values],max:[...values],names:[],display};
      groups.push(group);matches.push(group);
    }
    values.forEach((v,k)=>{
      group.min[k]=Math.min(group.min[k],v);
      group.max[k]=Math.max(group.max[k],v);
    });
    group.names.push(sites[i].name);
  }
  return groups;
}
function site_results({model,expectations,plan,resolvent_only,backend}) {
  if (backend==='sunny'&&!plan.linear) return block('Harmonic modes at '+tex(bold('Q')),
    '<div id="pole-weights" class="averages"></div>'+
    '<p class="hint">The map includes the one-loop correction. The bands show the harmonic reference.</p>');
  if (backend==='sunny'||backend==='pyspinw') return block('Modes at '+tex(bold('Q')),'<div id="pole-weights" class="averages"></div>');
  if (resolvent_only) return '<p class="hint">Unregulated zero mode. The broadened linear spectrum is available at zero temperature. Site averages and continuum overlays require pinning.</p>';
  if (!expectations) return '<p class="hint">Reload with the current worker to see site averages.</p>';
  const groups=group_averages(model.sites,expectations);
  const complex=(r,i)=>tex(quantity(r))+(i==='0'?'':'<span class="imag">'+
    tex((i[0]==='-'?'-':'+')+quantity(i.replace(/^-/,''))+'\\,i')+'</span>');
  const rows=groups.map(({names,display:[density,x,y,u,v]})=>
    '<tr class="site-result"><th scope="row">'+names.map(esc).join(', ')+'</th><td>'+tex(quantity(density))+
    '</td><td>'+complex(x,y)+'</td><td>'+complex(u,v)+'</td></tr>').join('');
  const headings=['\\Delta S = \\langle a^\\dagger a \\rangle','\\langle a \\rangle','\\langle a a \\rangle'];
  return block(plan?.domains?'Site averages <small>· reference domain</small>':'Site averages',
    '<div class="averages"><table aria-label="Site averages"><thead><tr class="site-head"><th scope="col">Site</th>'+
    headings.map(t=>'<th scope="col">'+tex(t)+'</th>').join('')+'</tr></thead><tbody>'+rows+'</tbody></table></div>'+
    (groups.length<expectations.length?'<p class="hint">Values agree within '+tex('10^{-12}')+'. The CSV lists each site separately.</p>':'')+
    (expectations.some(e=>e.density>=model.spin)?'<p class="error">The reduction reaches or exceeds '+tex('S')+'. Check the assumed order and spin-wave approximation.</p>':''),
    btn('site_csv',icon('save')+'Site CSV','small','title="Export per-site spin and boson averages"'));
}
if (typeof module!=='undefined') module.exports={group_averages};

// A choice of eigenvectors in a degenerate subspace is arbitrary. Report
// its invariant total weight, grouping only numerically coincident poles.
function pole_table({modes,pole_weights},index) {
  const rows=[];
  for (let i=0;i<modes.length;i++) {
    const e=modes[i][index],last=rows.at(-1);
    if (last && Math.abs(e-last.e)<=1e-12*Math.max(1,Math.abs(e))) {
      last.end=i+1;
      if (pole_weights) last.weight+=pole_weights[i][index];
    } else rows.push({start:i+1,end:i+1,e,weight:pole_weights?.[i][index]});
  }
  const number=x=>tex(quantity(Number(x.toPrecision(6))));
  return '<table aria-label="Modes at the selected momentum"><thead><tr class="site-head">'+
    '<th scope="col">Band</th><th scope="col">Energy ('+Units.energy+')</th>'+
    (pole_weights?'<th scope="col">Weight ('+tex('\\mu_{\\mathrm B}^2')+')</th>':'')+'</tr></thead><tbody>'+
    rows.map(r=>'<tr class="site-result"><th scope="row">'+r.start+(r.start===r.end?'':'–'+r.end)+
      '</th><td>'+number(energy_value(r.e))+'</td>'+(pole_weights?'<td>'+number(r.weight)+'</td>':'')+'</tr>').join('')+'</tbody></table>';
}
