"use strict";
// Use the same face for canvas text and PNGs as for the surrounding controls.
const ui_family=getComputedStyle(document.documentElement).fontFamily;
const canvas_font=(size,weight=400)=>weight+' '+size+'px '+ui_family;

// Only application formulas, numbers and validated identifiers enter TeX.
// Editable values, arbitrary labels, accessible names and CSV stay plain text.
const tex=source=>katex.renderToString(source,{output:'mathml',strict:'error',trust:false});
const scalar=x=>({α:'\\alpha',β:'\\beta',γ:'\\gamma',δ:'\\delta',Γ:'\\Gamma',Δ:'\\Delta'}[x]||x);
const quantity=x=>String(x).replaceAll('−','-').replaceAll('√3','\\sqrt{3}').replace(/e([+-]?\d+)$/i,'\\times 10^{$1}');
const tuple=v=>'('+v.map(x=>quantity(Model.format(x))).join(',\\,')+')';
const bold=k=>'\\mathbf{'+scalar(k)+'}';
const vector_symbol=k=>k==='n'?'\\hat{'+bold(k)+'}':bold(k);
const component=name=>scalar(name[0])+(name.length>1?'_{'+name.slice(1)+'}':'');
const energy_value=x=>Units.scale(x,Units.e);
const q_value=x=>Units.scale(x,Units.q);
const length_value=x=>Units.scale(x,model.units*Units.l);
const length_label=()=>' <small>('+Units.length+')</small>';
const angle_label=x=>Units.angle==='°'?decimal(x)+'^\\circ':decimal(x*Units.a)+'\\,\\mathrm{rad}';
const inverse_unit=()=>Units.length==='nm'?'\\mathrm{nm}^{-1}':String.raw`\mathrm{\char"00C5}^{-1}`;
const reciprocal_unit=()=>'<span class="reciprocal-unit">'+tex(Units.length==='nm'?String.raw`\text{nm\char"207B\char"00B9}`:String.raw`\text{\char"00C5\char"207B\char"00B9}`)+'</span>';
const magnitude='\\lvert\\mathbf{Q}\\rvert';
function math_name(name) {
  if (/^\([0-9 +−-]+\)$/.test(name)) return tex(quantity(name).replaceAll(' ','\\,'));
  const m=/^([A-Za-zΓΔ])([0-9₀-₉]*)([′']*)$/u.exec(name);
  if (!m && /^[A-Za-z]\d+[a-z]$/.test(name)) return tex(component(name));
  if (!m) return esc(name);
  const index=m[2].replace(/[₀-₉]/g,c=>'₀₁₂₃₄₅₆₇₈₉'.indexOf(c));
  return tex(component(m[1]+index)+m[3].replaceAll('′',"'"));
}
// Example descriptions are authored with inline TeX. Keep titles editable
// and recognize only literal indices, directions, angles and simple symbols.
function example_text(text) {
  return text.split('$').map((s,i)=>i%2?tex(s):esc(s)).join('');
}
function math_title(name) {
  return name.split(/((?<![\p{L}\p{N}])[A-Zψ][₀-₉]+(?![\p{L}\p{N}])|\[\d{3}\]|\d+°|\b[a-z] = \d+\b)/u).map((s,i)=>{
    if (!(i%2)) return esc(s);
    if (s.endsWith('°')) return tex(s.slice(0,-1)+'^\\circ');
    if (/^[A-Zψ]/u.test(s)) return tex((s[0]==='ψ'?'\\psi':s[0])+'_{'+
      [...s.slice(1)].map(c=>'₀₁₂₃₄₅₆₇₈₉'.indexOf(c)).join('')+'}');
    return tex(s);
  }).join('');
}
function field_label(field) {
  return math_coord(Model.field_tesla(field).map(x=>Units.scale(x,Units.b)),Units.symbol)+' '+Units.field;
}
function math_coord(v,key) {
  return tex((key?vector_symbol(key)+' = ':'')+tuple(v));
}
// Static TeX outlines keep the same subscripts and accents when a canvas is
// rotated, scaled for high-DPI screens, or exported as an image.
function plot_key(key) {
  if (Units.length==='nm'&&['inverse','powder','Qx','Qy','Qz'].includes(key)) return key+':nm';
  if (Units.energy!=='meV'&&/^(first_moment|symmetrized|both_forms)_(spin|moment)$/.test(key)) return key+':'+Units.energy;
  return key;
}
// Compose the editable HKL expression on a common TeX baseline. Use the
// same outlines in the preview, on the canvas and in vector PDF figures.
function plot_symbol(key) {
  if (!key.startsWith('[')) return plot_tex.symbols[key];
  const paths=[];
  let width=0;
  for (const token of [...key,' ','unit']) {
    if (token===' ') {width+=175;continue;}
    const part=plot_tex.symbols['plane:'+token];
    for (const [id,sx,sy,x,y] of part.paths) paths.push([id,sx,sy,x+width,y]);
    width+=part.bounds[2];
  }
  return {paths,bounds:[0,-716,width,932]};
}
const draw_tex=(()=>{
  const cache=new Map();
  return function(ctx,key,x,y,size,colour='#292929',outline=false) {
    key=plot_key(key);
    const symbol=plot_symbol(key);
    if (!symbol) return false;
    let path=cache.get(key);
    if (!path) {
      path=new Path2D();
      for (const [id,sx,sy,tx,ty] of symbol.paths)
        path.addPath(new Path2D(plot_tex.glyphs[id]),new DOMMatrix([sx,0,0,sy,tx,ty]));
      if (!key.startsWith('[')) cache.set(key,path);
    }
    const [l,t,w,h]=symbol.bounds;
    ctx.save();ctx.translate(x,y);ctx.scale(size/1000,size/1000);ctx.translate(-l-w/2,-t-h/2);
    if (outline) {
      ctx.lineWidth=4000/size;ctx.strokeStyle='white';ctx.lineJoin='round';ctx.stroke(path);
    }
    ctx.fillStyle=colour;ctx.fill(path);ctx.restore();
    return true;
  };
})();
function draw_plane_axis(ctx,label,x,y,room) {
  if (label.startsWith('[')) return draw_tex(ctx,label,x,y,Math.min(16,room*1000/plot_symbol(label).bounds[2]));
  const key=label.split(' ')[0];
  if (key!=='Q') return draw_tex(ctx,key,x,y,16);
  // Oblique Cartesian slabs use a direction projected onto the plane.
  const text=label.slice('Q · '.length,-' (Å⁻¹)'.length);
  ctx.save();ctx.font=canvas_font(16);ctx.fillStyle='#292929';
  ctx.textBaseline='middle';ctx.textAlign='center';
  const width=ctx.measureText(text).width;
  draw_tex(ctx,'dot',x-width/2-18,y,16);
  ctx.fillText(text,x-6,y);
  draw_tex(ctx,'inverse',x+width/2+14,y,16);
  ctx.restore();
}
