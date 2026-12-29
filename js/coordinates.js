"use strict";
// Changes of editor coordinates. The model keeps its original spin basis,
// irrespective of which axes or operator basis is being inspected.
const Coordinates=(()=>{
  const M=typeof module!=='undefined'?require('./model.js'):Model;
  const S=typeof module!=='undefined'?require('./symmetry.js'):Symmetry;
  const {identity,transpose,dot,sub,mul,add}=M;
  const apply=(a,x)=>a.map(r=>dot(r,x));
  const product=(a,b)=>a.map(r=>apply(transpose(b),r));
  const transform=(left,x,right)=>product(product(left,x),transpose(right));
  const spin=(m,i)=>product(M.site_axes(m.sites[i]),m.spin_axes||identity);
  const moment=(m,i)=>transform(M.site_axes(m.sites[i]),m.sites[i].frame,spin(m,i));
  const matrix=v=>[v.slice(0,3),v.slice(3,6),v.slice(6,9)];
  // As in Vista, S^+ = S^x + i S^y. Row operators (+,-,z), columns
  // (-,+,z). These are signed Hamiltonian coefficients, including 1/2.
  function spherical([xx,xy,xz,yx,yy,yz,zx,zy,zz]) {
    const a=[(xx+yy)/4,(xy-yx)/4],b=[(xx-yy)/4,-(xy+yx)/4];
    const c=[xz/2,-yz/2],d=[zx/2,-zy/2],conj=([r,i])=>[r,-i];
    return [a,b,c,conj(b),conj(a),conj(c),conj(d),d,[zz,0]];
  }
  const order=[0,4,8,1,2,5,3,6,7];
  const pairs=['zz','+-','++','z+','+z'];
  function coordinates(v,form) {
    if (form!=='spherical') return order.map(i=>v[i]);
    const s=spherical(v);
    return [v[8],...s[0],...s[1],...s[7],...s[2]];
  }
  // Row reduction with the inverse change of parameters carried along.
  // Pivot entries are precisely the fields a user can edit independently.
  function basis(columns,values,form,letter) {
    const rows=columns.map((C,i)=>[...coordinates(C,form),...columns.map((_,j)=>Number(i===j))]);
    const pivots=[];
    for (let c=0;c<9&&pivots.length<rows.length;c++) {
      const n=pivots.length;
      let best=n;
      for (let j=n+1;j<rows.length;j++) if (Math.abs(rows[j][c])>Math.abs(rows[best][c])) best=j;
      if (Math.abs(rows[best][c])<1e-9) continue;
      [rows[n],rows[best]]=[rows[best],rows[n]];
      rows[n]=mul(rows[n],1/rows[n][c]);
      for (let j=0;j<rows.length;j++) if (j!==n) rows[j]=sub(rows[j],mul(rows[n],rows[j][c]));
      pivots.push(c);
    }
    M.ensure(pivots.length===values.length,'Cannot resolve the independent tensor components.');
    return pivots.map((c,i)=>{
      const k=order[c],pair=Math.ceil(c/2),imag=c>0&&c%2===0;
      const indices=form==='spherical'?pairs[pair]:'xyz'[Math.floor(k/3)]+'xyz'[k%3];
      const complex=form==='spherical'&&pair>0&&pivots.some(t=>t!==c&&Math.ceil(t/2)===pair);
      const part=imag&&form==='spherical'?'Im':complex?'Re':'';
      return {indices,letter,part,weights:rows[i].slice(9),
        value:dot(columns.map(v=>coordinates(v,form)[c]),values)};
    });
  }
  function update(values,item,value) {
    const result=add(values,mul(item.weights,value-item.value));
    M.ensure(result.every(Number.isFinite),'Choose a finite tensor component.');
    return result;
  }
  function g_controls(m,i) {
    const ref=m.sites.findIndex(s=>s.orbit===i),A=M.site_axes(m.sites[ref]);
    const terms=S.moment_basis(m,i);
    const values=m.symmetry.orbits[i].g??terms.map(t=>t.initial);
    return {values,items:basis(terms.map(t=>transform(A,t.tensor,A).flat()),values,'cartesian','g')};
  }
  function exchange(m,analysis,values,local,form,index=0) {
    function columns(j) {
      const {a,b}=analysis.members[j].link;
      return S.imageBasis(analysis,j).map(([,v])=>local?transform(spin(m,a),matrix(v),spin(m,b)).flat():v);
    }
    const ref=columns(0),target=index?columns(index):ref;
    const items=basis(ref,values,form,'J');
    const combine=v=>target.reduce((sum,t,k)=>add(sum,mul(t,v[k])),Array(9).fill(0));
    const convert=t=>form==='spherical'?spherical(t):t.map(x=>[x,0]);
    return {items,entries:convert(combine(values)),images:items.map(t=>convert(combine(t.weights)))};
  }
  function anisotropy(m,index,local) {
    const s=m.sites[index],A=local?spin(m,index):identity;
    const tensor=transform(A,s.anisotropy,A);
    if (!m.symmetry) return {tensor,A};
    const i=s.orbit,analysis=S.single_ion(m,i),values=m.symmetry.orbits[i].anisotropy;
    const parent=S.parent(m),layout=m.symmetry.supercells?.[0].layout;
    const ref=layout?layout.findIndex(t=>t.index===index%layout.length)%parent.sites.length:
      index%parent.sites.length;
    const j=analysis.members.findIndex(t=>t.link.a===ref);
    const columns=S.imageBasis(analysis,j).map(([,v])=>transform(A,matrix(v),A).flat());
    return {tensor,items:basis(columns,values,'cartesian','K'),values};
  }
  function set_anisotropy(m,index,local,indices,x) {
    const s=m.sites[index],{tensor,A,items,values}=anisotropy(m,index,local);
    if (items) {
      const item=items.find(t=>t.indices===indices);
      M.ensure(item,'This entry follows from site symmetry.');
      m.symmetry.orbits[s.orbit].anisotropy=update(values,item,x);
    } else {
      const [i,j]=[...indices].map(c=>'xyz'.indexOf(c));
      tensor[i][j]=tensor[j][i]=x;
      s.anisotropy=M.symmetric(transform(transpose(A),tensor,transpose(A)));
    }
  }
  return {anisotropy,set_anisotropy,spin,moment,apply,transform,spherical,update,g_controls,exchange,matrix};
})();
if (typeof module!=='undefined') module.exports=Coordinates;
