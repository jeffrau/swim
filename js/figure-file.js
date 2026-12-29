"use strict";
// A print drawing in points, with the origin at the top left. Keep each
// scientific image as an RGB raster. Curves, labels and marks stay vector.
const FigureFile=(()=>{
  const ink='#191a1c',measure=document.createElement('canvas').getContext('2d');
  function glyph(c) {
    const u=c.codePointAt(0);
    for (const font of figure_fonts) if (font.chars[u]) {
      const [id,width]=font.chars[u];
      return {u,font,id,width};
    }
  }
  function text_width(text,size) {
    let width=0;
    for (const c of text) {
      const g=glyph(c);
      if (!g) {
        measure.font=plot_font(100);
        return measure.measureText(text).width*size/100;
      }
      width+=g.width;
    }
    return width*size/1000;
  }
  class Page {
    constructor(width,height) {this.width=width;this.height=height;this.items=[];}
    path(points,colour=ink,weight=.55,dash=[],fill=false,phase=0,round=false) {
      if (points.length) this.items.push({kind:'path',points,colour,weight,dash,fill,phase,round});
    }
    shade(points,colour,alpha,outline) {
      this.items.push({kind:'path',points,colour,weight:0,dash:[],phase:0,fill:true,alpha});
      for (const edge of outline.edges) this.items.push({kind:'path',points:edge,colour,
        weight:outline.weight,dash:[],phase:0,fill:false,alpha:outline.alpha});
    }
    line(x,y,X,Y,...options) {this.path([[x,y],[X,Y]],...options);}
    box(x,y,X,Y) {this.path([[x,y],[X,y],[X,Y],[x,Y],[x,y]]);}
    clip(x,y,w,h) {this.items.push({kind:'clip',x,y,w,h});}
    end() {this.items.push({kind:'end'});}
    text(value,x,y,size=8,align=.5,rotate=false) {
      const text=String(value);
      if (!text) return;
      const width=text_width(text,size),offset=align*width;
      const item={kind:'text',text,size,rotate,width,
        x:rotate?x+.36*size:x-offset,y:rotate?y+offset:y+.36*size};
      this.items.push(item);
      return item;
    }
    math(key,x,y,size=9,rotate=false) {
      key=plot_key(key);
      this.items.push({kind:'math',key,x,y,size,rotate});
    }
    // [a,b] and [c,d] are the two edges from [x,y]. A plane can be oblique.
    image([x,y],[a,b],[c,d],render) {
      this.items.push({kind:'image',matrix:[a,b,c,d,x,y],render});
    }
  }
  function raster(item,scale) {
    const [a,b,c,d]=item.matrix;
    const w=Math.max(1,Math.round(Math.hypot(a,b)*scale));
    const h=Math.max(1,Math.round(Math.hypot(c,d)*scale));
    return item.render(w,h);
  }
  function paint(page,canvas,width,height) {
    canvas.width=width;canvas.height=height;
    const ctx=canvas.getContext('2d');
    if (!ctx||ctx.isContextLost?.()) throw Error('Choose a smaller canvas or lower resolution.');
    const scale=width/page.width;
    ctx.scale(scale,height/page.height);
    ctx.fillStyle='white';ctx.fillRect(0,0,page.width,page.height);
    ctx.lineJoin='round';ctx.fillStyle=ink;ctx.fontKerning='none';
    for(const item of page.items) {
      const {kind,x,y,size,rotate}=item;
      if (kind==='clip') {
        ctx.save();ctx.beginPath();ctx.rect(x,y,item.w,item.h);ctx.clip();
      } else if (kind==='end') ctx.restore();
      else if (kind==='image') {
        const {w,h,rgb}=raster(item,scale);
        const image=document.createElement('canvas');
        image.width=w;image.height=h;
        const context=image.getContext('2d'),pixels=context.createImageData(w,h);
        for (let i=0,j=0;i<rgb.length;i+=3,j+=4) {
          pixels.data[j]=rgb[i];pixels.data[j+1]=rgb[i+1];pixels.data[j+2]=rgb[i+2];pixels.data[j+3]=255;
        }
        context.putImageData(pixels,0,0);
        ctx.save();ctx.imageSmoothingEnabled=false;
        ctx.transform(...item.matrix);ctx.drawImage(image,0,0,1,1);ctx.restore();
        image.width=0;
      } else if (kind==='path') {
        ctx.strokeStyle=ctx.fillStyle=item.colour;
        ctx.lineWidth=item.weight;ctx.setLineDash(item.dash);ctx.lineDashOffset=item.phase;
        ctx.lineCap=item.round?'round':'butt';ctx.beginPath();
        for(const [px,py] of item.points) ctx.lineTo(px,py);
        ctx.globalAlpha=item.alpha??1;
        if (item.fill) ctx.fill();else ctx.stroke();
        ctx.globalAlpha=1;
      } else {
        ctx.save();ctx.translate(x,y);
        if (rotate) ctx.rotate(-Math.PI/2);
        if (kind==='math') draw_tex(ctx,item.key,0,0,size,ink);
        else {
          // Scale from a large nominal font to avoid tiny-size hinting.
          ctx.scale(size/100,size/100);ctx.font=plot_font(100);ctx.fillStyle=ink;
          ctx.fillText(item.text,0,0);
        }
        ctx.restore();
      }
    }
  }

  // Canvas writes a screen density. Supply the chosen physical print size
  // instead, with one pHYs chunk before the image data.
  async function png(page,dpi) {
    await plot_ready;
    const canvas=document.createElement('canvas');
    const w=Math.round(page.width*dpi/72),h=Math.round(page.height*dpi/72);
    paint(page,canvas,w,h);
    const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
    canvas.width=0;
    if (!blob) throw Error('PNG generation failed. Reduce the dimensions or resolution.');
    const bytes=new Uint8Array(await blob.arrayBuffer()),view=new DataView(bytes.buffer);
    const chunk=new Uint8Array(21),dv=new DataView(chunk.buffer);
    const code=0x70485973;
    dv.setUint32(0,9);dv.setUint32(4,code);
    for(const i of [8,12]) dv.setUint32(i,Math.round(dpi/.0254));
    chunk[16]=1;
    let crc=-1;
    for(const b of chunk.subarray(4,17)) {
      crc^=b;
      for(let j=0;j<8;j++) crc=(crc>>>1)^((crc&1)?0xedb88320:0);
    }
    dv.setUint32(17,(crc^-1)>>>0);
    const chunks=[bytes.subarray(0,33),chunk];
    for(let i=33;i<bytes.length;) {
      const end=i+view.getUint32(i)+12;
      if (view.getUint32(i+4)!==code) chunks.push(bytes.subarray(i,end));
      i=end;
    }
    return new Blob(chunks,{type:'image/png'});
  }

  // PDF operators only receive numbers, generated identifiers and hex data.
  // User-supplied strings never enter the PDF syntax directly.
  const num=x=>String(+x.toFixed(5));
  const numbers=row=>row.map(num).join(' ');
  const hex=(i,n=4)=>i.toString(16).padStart(n,'0');
  const colour=value=>numbers(value.slice(1).match(/../g).map(k=>parseInt(k,16)/255));
  const ascii=text=>new TextEncoder().encode(text);
  async function pack(bytes) {
    if (!globalThis.CompressionStream) return {bytes,filter:''};
    const stream=new Blob([bytes]).stream().pipeThrough(new CompressionStream('deflate'));
    return {bytes:new Uint8Array(await new Response(stream).arrayBuffer()),filter:'/Filter /FlateDecode'};
  }

  // The same TeX outlines used by draw_tex. tools/plot-tex.cjs emits
  // absolute move, line, cubic and close commands.
  const paths=new Map();
  function outline(id) {
    if (!paths.has(id)) {
      const commands=plot_tex.glyphs[id].match(/[A-Za-z][^A-Za-z]*/g);
      paths.set(id,commands.map(command=>{
        const op=command[0];
        const args=(command.slice(1).match(/-?[\d.]+/g)||[]).map(Number);
        if (op==='Z') return 'h';
        if (!'MLC'.includes(op)) throw Error('Unknown TeX path command.');
        return numbers(args)+' '+op.toLowerCase();
      }).join(' '));
    }
    return paths.get(id);
  }
  function math_ops({key,x,y,size,rotate}) {
    const {bounds:[l,t,w,h],paths}=plot_symbol(key),s=size/1000;
    const matrix=rotate?[0,-s,s,0,x,y]:[s,0,0,s,x,y];
    const ops=['q '+colour(ink)+' rg '+numbers(matrix)+' cm'];
    for(const [id,sx,sy,tx,ty] of paths)
      ops.push('q '+numbers([sx,0,0,sy,tx-l-w/2,ty-t-h/2])+' cm '+outline(id)+' f Q');
    return ops.join('\n')+'\nQ';
  }

  function pdf_objects() {
    const blocks=[],offset=[0];
    let count=0;
    function add(bytes) {
      if (typeof bytes==='string') bytes=ascii(bytes);
      blocks.push(bytes);count+=bytes.length;
    }
    add('%PDF-1.5\n%ÆÐÜÒ\n');
    function obj(head,stream) {
      const id=offset.length;offset.push(count);
      add(id+' 0 obj\n<< '+head+(stream?' /Length '+stream.length:'')+' >>\n');
      if(stream){add('stream\n');add(stream);add('\nendstream\n');}
      add('endobj\n');
      return id+' 0 R';
    }
    function finish(page,resources,contents) {
      const parent=(offset.length+1)+' 0 R';
      const sheet=obj('/Type /Page /Parent '+parent+' /MediaBox [0 0 '+numbers([page.width,page.height])+
        '] /Resources << '+resources+' >> /Contents '+contents);
      const pages=obj('/Type /Pages /Kids ['+sheet+'] /Count 1');
      const root=obj('/Type /Catalog /Pages '+pages);
      const start=count;
      add('xref\n0 '+offset.length+'\n0000000000 65535 f \n');
      for(const n of offset.slice(1)) add(String(n).padStart(10,'0')+' 00000 n \n');
      add('trailer\n<< /Size '+offset.length+' /Root '+root+' >>\nstartxref\n'+start+'\n%%EOF\n');
      return new Blob(blocks,{type:'application/pdf'});
    }
    return {obj,finish};
  }

  // Identity-H embeds STIX Two Math without depending on
  // system fonts. ToUnicode makes numbers and non-Latin labels selectable.
  function embed_font(obj,f) {
    const bytes=Uint8Array.from(atob(f.data),c=>c.charCodeAt(0));
    const file=obj('/Filter /FlateDecode /Length1 '+f.length,bytes);
    const name='/'+f.name;
    const desc=obj('/Type /FontDescriptor /FontName '+name+' /Flags 34 /FontBBox ['+f.box.join(' ')+
      '] /Ascent '+f.ascent+' /Descent '+f.descent+' /CapHeight '+f.cap+' /StemV 85 /ItalicAngle 0 /FontFile2 '+file);
    const system='/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >>';
    const ids=new Map(Object.entries(f.chars).map(([cp,[id,w]])=>[id,{cp:+cp,w}]));
    const entries=[...ids].sort(([a],[b])=>a-b);
    const widths=entries.map(([i,{w}])=>i+' ['+w+']').join(' ');
    const descendant=obj('/Type /Font /Subtype /CIDFontType2 /BaseFont '+name+' '+system+
      ' /FontDescriptor '+desc+' /CIDToGIDMap /Identity /W ['+widths+']');
    const mapping=['/CIDInit /ProcSet findresource begin 12 dict begin begincmap',system+' def',
      '/CMapName /STIX-UCS def /CMapType 2 def','1 begincodespacerange <0000> <FFFF> endcodespacerange'];
    for(let i=0;i<entries.length;i+=100) {
      const part=entries.slice(i,i+100);
      mapping.push(part.length+' beginbfchar',...part.map(([gid,{cp}])=>'<'+hex(gid)+'> <'+hex(cp)+'>'),'endbfchar');
    }
    mapping.push('endcmap CMapName currentdict /CMap defineresource pop end end');
    const map=obj('',ascii(mapping.join('\n')));
    return obj('/Type /Font /Subtype /Type0 /BaseFont '+name+' /Encoding /Identity-H /DescendantFonts ['+
      descendant+'] /ToUnicode '+map);
  }
  async function pdf(page) {
    await plot_ready;
    const opacity=new Map();
    const {obj,finish}=pdf_objects(),fonts=new Map(),images=[],ops=['1 0 0 -1 0 '+num(page.height)+' cm 1 j'];
    async function image(dict,bytes,w,h,matrix) {
      const data=await pack(bytes);
      const ref=obj('/Type /XObject /Subtype /Image /Width '+w+' /Height '+h+
        ' /BitsPerComponent 8 /Interpolate false /ColorSpace '+dict+' '+data.filter,data.bytes);
      const name='/Im'+images.length;
      images.push(name+' '+ref);
      ops.push('q '+numbers(matrix)+' cm '+name+' Do Q');
    }
    for(const item of page.items) {
      const {kind,x,y,rotate,size}=item;
      if (kind==='clip') ops.push('q '+numbers([x,y,item.w,item.h])+' re W n');
      else if (kind==='end') ops.push('Q');
      else if (kind==='image') {
        const [a,b,c,d,x0,y0]=item.matrix;
        const {rgb,w,h}=raster(item,600/72);
        await image('/DeviceRGB',rgb,w,h,[a,b,-c,-d,x0+c,y0+d]);
      } else if (kind==='path') {
        if (item.alpha) {
          if (!opacity.has(item.alpha)) opacity.set(item.alpha,'/GS'+opacity.size);
          ops.push('q '+opacity.get(item.alpha)+' gs');
        }
        const op=item.fill?'rg':'RG';
        ops.push(colour(item.colour)+' '+op+' '+num(item.weight)+' w '+(item.round?1:0)+' J ['+numbers(item.dash)+'] '+num(item.phase)+' d');
        ops.push(item.points.map((p,i)=>numbers(p)+(i?' l':' m')).join(' ')+(item.fill?' f':' S'));
        if (item.alpha) ops.push('Q');
      } else if (kind==='math') ops.push(math_ops(item));
      else {
        const chars=Array.from(item.text,glyph);
        if (chars.some(c=>!c)) {
          // User waypoint strings can contain characters beyond STIX.
          // Preserve the browser fallback for that label alone.
          const c=document.createElement('canvas'),s=600/72;
          c.width=Math.ceil((item.width+size)*s);c.height=Math.ceil(2*size*s);
          const ctx=c.getContext('2d');
          ctx.fillStyle='white';ctx.fillRect(0,0,c.width,c.height);
          ctx.font=plot_font(size*s);ctx.fillStyle=ink;ctx.fillText(item.text,.5*size*s,1.4*size*s);
          const data=ctx.getImageData(0,0,c.width,c.height).data;
          const gray=Uint8Array.from({length:c.width*c.height},(_,i)=>data[4*i]);
          const w=c.width/s,h=c.height/s;
          await image('/DeviceGray',gray,c.width,c.height,rotate?[0,-w,-h,0,x+h-1.4*size,y+.5*size]:
            [w,0,0,-h,x-.5*size,y+h-1.4*size]);
          continue;
        }
        ops.push(colour(ink)+' rg BT '+(rotate?'0 -1 -1 0 ':'1 0 0 -1 ')+numbers([x,y])+' Tm');
        let prev=null,run='';
        for(const {font,id} of chars) {
          if (font!==prev) {
            if (run) ops.push('<'+run+'> Tj');
            if (!fonts.has(font)) fonts.set(font,'/F'+fonts.size);
            ops.push(fonts.get(font)+' '+num(size)+' Tf');prev=font;run='';
          }
          run+=hex(id);
        }
        ops.push('<'+run+'> Tj ET');
      }
    }
    const content=await pack(ascii(ops.join('\n')));
    const contents=obj(content.filter,content.bytes);
    const face=[...fonts].map(([font,key])=>key+' '+embed_font(obj,font)).join(' ');
    const states=[...opacity].map(([a,key])=>key+' << /Type /ExtGState /ca '+num(a)+' /CA '+num(a)+' >>').join(' ');
    return finish(page,'/Font << '+face+' >> /XObject << '+images.join(' ')+' >> /ExtGState << '+states+' >>',contents);
  }
  return {Page,text_width,paint,png,pdf};
})();
