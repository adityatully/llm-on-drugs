import {neurons, heads, position, smooth} from './model.js'

// The geometry pass runs only at setup. Capture the positions in a GPU
// buffer so even the camera flight only needs a projection per point.
const setup = `#version 300 es
uniform int strideN;
uniform int layers;
uniform ivec2 source;
out vec4 place;
void main(){
  int count = ${neurons}/strideN;
  int layer = gl_VertexID/(count+${heads});
  int j = gl_VertexID%(count+${heads});
  bool head = j >= count;
  int slot = head ? j-count : j*strideN;
  if(!head && layer==source.x) slot=(slot+${neurons}-source.y)%${neurons};
  int k = layer*${neurons}+slot+1;
  float a = (float(slot)+(head ? .11 : 0.))*6.28318530718/(head ? ${heads}. : ${neurons}.);
  float t = float(layer)/float(layers-1);
  float u = float((k*2377)%8191)/8191.-.5;
  float v = float((k*3251)%7919)/7919.-.5;
  float fuzz = head || slot%96==0 ? 0. : .024+.245*pow(abs(2.*u),7.);
  float r = .81+.126*cos(6.28*t+.45)+.105*sin(a*2.+t*7.)+fuzz*v;
  float x = r*sin(a)+.112*sin(t*6.28-.6);
  float z = r*cos(a);
  float y = (.5-t)*1.59+.21*z+.075*sin(2.*a-5.*t)+.042*sin(3.*a+7.*t)+fuzz*u*.53;
  place = vec4(x-.135*y,y+.135*x,z, float(layer)+(head ? .5 : 0.));
  gl_Position = vec4(0.,0.,0.,1.);
}`

const shared = `#version 300 es
uniform vec2 size;
uniform vec4 origin; // center, radius, depth of source
uniform vec4 camera; // horizontal and vertical scale, baseline, horizontal offset
uniform vec4 stage;  // camera transition, layer, time, hold
uniform float dpi, phone, detail;
out vec3 tint;
out float shape;
float random1(uint x){
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return float(x)/4294967296.;
}
vec3 palette(float t){
  return mix(mix(vec3(.68,.39,1.),vec3(.29,.53,1.),smoothstep(.0,.54,t)),
    vec3(.20,1.,.83),smoothstep(.40,1.,t));
}
vec2 project(vec4 p){
  vec2 start = origin.xy+p.xy*origin.z/(1.-.115*p.z);
  vec2 end = vec2(.5*size.x+(p.x-camera.w)*camera.x,
    camera.z+(stage.y-p.w+(p.z-origin.w)*.72)*camera.y);
  return mix(start,end,stage.x);
}
void emitPoint(vec2 p, float diameter){
  gl_Position = vec4((p/size*2.-1.)*vec2(1.,-1.),0.,1.);
  gl_PointSize = max(1.,diameter*dpi);
}`

const dust = shared + `
layout(location=0) in vec4 place;
uniform float layersF;
void main(){
  float layer=floor(place.w);
  bool head = place.w>layer;
  vec2 p=project(vec4(place.xyz,layer));
  float r=random1(uint(gl_VertexID));
  float depth=smoothstep(-.9,.9,place.z);
  float lum=(.19+.81*depth)*(.105+.99*pow(r,4.));
  float reveal=mix(1.,.17,stage.x)*mix(1.,.33,detail);
  float d = head ? mix(2.84,1.52,phone) : 1.08+1.25*r*r;
  float boost = mix(1.,1.22,phone);
  tint=palette(layer/(layersF-1.))*(head ? .36*depth : lum)*reveal*boost;
  shape=head ? 1. : 0.;
  emitPoint(p,d+stage.x*(head ? 1.6 : .45));
}`

const grain = `#version 300 es
precision highp float;
in vec3 tint;
in float shape;
out vec4 color;
void main(){
  vec2 q=abs(gl_PointCoord*2.-1.);
  float d=dot(q,q);
  float a=exp(-3.8*d);
  if(shape==1.) a=1.-smoothstep(.18,.36,length(max(q-.63,0.)));
  if(shape==2.) a=exp(-4.6*d)*.065;
  color=vec4(tint*a,1.);
}`

const flow = shared + `
layout(location=0) in vec4 start;
layout(location=1) in vec4 finish;
layout(location=2) in vec2 arrival;
uniform vec4 endpoints;
uniform float now;
void main(){
  uint id=uint(gl_VertexID)*5u;
  float r=random1(id), s=random1(id+1u), f=random1(id+2u);
  bool focus=detail>.5;
  vec2 a=focus ? endpoints.xy : project(start);
  vec2 b=focus ? endpoints.zw : project(finish);
  float lengthPx=max(1.,distance(a,b));
  // Fixed transit time per particle, independent of camera motion.
  float speed=(.45+r)*(focus ? .21 : .37);
  float t=fract(s+speed*now);
  float h=t*t*(3.-2.*t);
  float slope=6.*t*(1.-t);
  if(!focus && arrival.y-arrival.x>3.){
    h=t*t*t*t*(5.-4.*t);
    slope=20.*t*t*t*(1.-t);
  }
  vec2 path=mix(a,b,focus ? vec2(t,h) : vec2(h,t));
  float bend=sin(t*3.14159);
  float thread=floor(f*7.);
  float strand=sin(1.75*thread+t*4.)*.62+(random1(id+3u)-.5)*.60;
  float width=(focus ? mix(14.,7.,phone) : mix(5.,2.5,phone))*(.22+bend);
  vec2 dir=normalize((b-a)*(focus ? vec2(1.,slope) : vec2(slope,1.))+vec2(.001));
  path+=vec2(dir.y,-dir.x)*strand*width;
  float layer=mix(arrival.x,arrival.y,t);
  float on=focus ? 1. : smoothstep(layer-.24,layer,stage.y);
  on*=1.-smoothstep(0.,.34,stage.w*1.34-(layer-11.)/21.);
  if(on<=0.){
    gl_Position=vec4(2.,2.,0.,1.);
    gl_PointSize=1.;
    tint=vec3(0.);
    shape=0.;
    return;
  }
  float beam=random1(id+4u);
  float power=(.13+1.12*pow(beam,4.))*on*mix(1.,1.55,phone);
  power*=mix(1.,.38,(1.-smoothstep(20.,210.,lengthPx)));
  vec3 hue=palette(layer/35.);
  tint=mix(hue,vec3(1.),.25*pow(beam,4.))*power;
  bool halo=f<.11;
  shape=halo ? 2. : 0.;
  emitPoint(path,halo ? width*2.6+9. : 1.22+2.45*beam*beam);
}`

function program(gl, vertex, fragment, capture=false) {
  const p = gl.createProgram()
  for (const [kind, code] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
    const shader = gl.createShader(kind)
    gl.shaderSource(shader,code)
    gl.compileShader(shader)
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader))
    gl.attachShader(p,shader)
    gl.deleteShader(shader)
  }
  if (capture) gl.transformFeedbackVaryings(p,['place'],gl.INTERLEAVED_ATTRIBS)
  gl.linkProgram(p)
  if (!gl.getProgramParameter(p,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p))
  const uniforms = {}
  for (let i=0; i<gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS); i++) {
    const {name} = gl.getActiveUniform(p,i)
    uniforms[name] = gl.getUniformLocation(p,name)
  }
  return {p,...uniforms}
}

export function renderer(canvas,graph) {
  const gl=canvas.getContext('webgl2',{alpha:false,antialias:false,depth:false})
  if (!gl) return fallback(canvas,graph)
  const build=program(gl,setup,`#version 300 es
    precision highp float;
    out vec4 color;
    void main(){color=vec4(0.);}`,true)
  const city=program(gl,dust,grain), light=program(gl,flow,grain)
  const points=gl.createBuffer(), streams=gl.createBuffer()
  const dots=gl.createVertexArray(), beams=gl.createVertexArray()
  gl.enable(gl.BLEND)
  gl.blendFunc(gl.ONE,gl.ONE)
  gl.clearColor(7/255,9/255,15/255,1)
  const links=graph.edges.filter(e=>e.tested)
  let small, count, total
  function init(phone) {
    small=phone
    const stride=phone ? 8 : 1
    count=graph.layers*(neurons/stride+heads)
    gl.useProgram(build.p)
    gl.uniform1i(build.layers,graph.layers)
    gl.uniform2i(build.source,graph.sourceNode.layer,graph.sourceNode.index)
    gl.uniform1i(build.strideN,stride)
    gl.bindVertexArray(null)
    gl.bindBuffer(gl.ARRAY_BUFFER,null)
    gl.bindBuffer(gl.TRANSFORM_FEEDBACK_BUFFER,points)
    gl.bufferData(gl.TRANSFORM_FEEDBACK_BUFFER,count*16,gl.STATIC_COPY)
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER,0,points)
    gl.enable(gl.RASTERIZER_DISCARD)
    gl.beginTransformFeedback(gl.POINTS)
    gl.drawArrays(gl.POINTS,0,count)
    gl.endTransformFeedback()
    gl.disable(gl.RASTERIZER_DISCARD)
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER,0,null)
    gl.bindVertexArray(dots)
    gl.bindBuffer(gl.ARRAY_BUFFER,points)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0,4,gl.FLOAT,false,0,0)
    const perUnit = phone ? Math.floor(12000/links.reduce((s,e)=>s+e.weight,0)) : 2800
    total=0
    for (const edge of links) {
      edge.offset=total
      edge.count=Math.floor(edge.weight*perUnit)
      total+=edge.count
    }
    const data=new Float32Array(total*10)
    for (const {a,b,offset,count} of links) {
      const pair=[...a.xyz,a.layer,...b.xyz,b.layer,a.when,b.when]
      for (let i=offset; i<offset+count; i++) data.set(pair,i*10)
    }
    gl.bindVertexArray(beams)
    gl.bindBuffer(gl.ARRAY_BUFFER,streams)
    gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW)
    for (let i=0;i<3;i++) {
      gl.enableVertexAttribArray(i)
      gl.vertexAttribPointer(i,i===2?2:4,gl.FLOAT,false,40,i*16)
    }
  }
  function draw({w,h,dpi,phone,cam,now,time,hold,branches}) {
    if (phone!==small) init(phone)
    gl.viewport(0,0,canvas.width,canvas.height)
    gl.clear(gl.COLOR_BUFFER_BIT)
    function use(u,vao) {
      gl.useProgram(u.p)
      gl.bindVertexArray(vao)
      gl.uniform2f(u.size,w,h)
      gl.uniform4f(u.origin,cam.cx,cam.cy,cam.size,graph.sourceNode.xyz[2])
      gl.uniform4f(u.camera,cam.scale*cam.zoom,cam.dy*cam.zoom,cam.base,cam.shift)
      gl.uniform4f(u.stage,cam.fly,cam.front,time,hold)
      gl.uniform1f(u.dpi,dpi)
      gl.uniform1f(u.phone,+phone)
      gl.uniform1f(u.detail,branches?1:0)
    }
    use(city,dots)
    gl.uniform1f(city.layersF,graph.layers)
    gl.drawArrays(gl.POINTS,0,count)
    if (time<2.55 || hold===1) return
    use(light,beams)
    gl.uniform1f(light.now,now)
    if (!branches) gl.drawArrays(gl.POINTS,0,total)
    else for (const {edge,xy} of branches) {
      if (!edge.tested) continue
      gl.uniform4fv(light.endpoints,xy)
      gl.drawArrays(gl.POINTS,edge.offset,edge.count)
    }
  }
  return {draw,animated:true}
}

// Static Canvas 2D projection for browsers without WebGL 2.
export function fallback(canvas,graph) {
  const ctx=canvas.getContext('2d')
  function draw({w,h,dpi,phone,cam,time,hold,branches}) {
    ctx.setTransform(dpi,0,0,dpi,0,0)
    ctx.clearRect(0,0,w,h)
    ctx.globalCompositeOperation='lighter'
    let seed=7
    const rand=()=> (seed=seed*16807%2147483647)/2147483647
    for (let l=0;l<graph.layers;l++) {
      ctx.fillStyle=layerColor(l,graph.layers)
      for (const head of [false,true]) {
        for (let i=0;i<(head?heads:neurons);i+=phone&&!head?8:1) {
          const p=position(l,i,head,graph.layers,graph.sourceNode)
          const [x,y]=cam.project(p,l)
          const r=rand(), d=head ? (phone?1.5:2.6) : .5+.72*r*r
          const strength=(.12+.88*smooth(-.9,.9,p[2]))*(head?.32:.1+.85*r**4)
          ctx.globalAlpha=strength*(branches ? .045 : time ? .14 : 1)
          ctx.fillRect(x-d/2,y-d/2,d,d)
        }
      }
    }
    if (!time || hold) {ctx.globalAlpha=1;return}
    for (const {edge,xy} of branches || graph.edges.map(edge=>({edge,xy:[
      ...cam.project(edge.a.xyz,edge.a.layer),...cam.project(edge.b.xyz,edge.b.layer)]}))) {
      if (!edge.tested) continue
      const [x,y,X,Y]=xy
      const across=!!branches
      const width=branches?(phone?8:14):4
      for (let i=0;i<edge.weight*(phone?380:2800);i++) {
        const t=rand(), s=!across && edge.b.when-edge.a.when>3 ? t**4*(5-4*t) : smooth(0,1,t)
        const spread=width*(rand()-rand())*(.25+Math.sin(Math.PI*t))
        const d=rand()**3*2+.7
        ctx.globalAlpha=.12+.65*rand()**3
        ctx.fillStyle=layerColor(Math.round(edge.a.layer+(edge.b.layer-edge.a.layer)*t),graph.layers)
        ctx.fillRect(x+(X-x)*(across?t:s)+(across?0:spread),y+(Y-y)*(across?s:t)+(across?spread:0),d,d)
      }
    }
    ctx.globalAlpha=1
  }
  return {draw,animated:false}
}

export function layerColor(layer,layers) {
  const t=layer/(layers-1)
  const u=smooth(0,.54,t), v=smooth(.4,1,t)
  const color=(a,b,c)=>Math.round(255*((a+(b-a)*u)*(1-v)+c*v))
  return 'rgb('+[color(.68,.29,.2),color(.39,.53,1),color(1,1,.83)].join(',')+')'
}
