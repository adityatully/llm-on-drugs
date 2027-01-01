import {samples, mix, smooth, source, first} from './scene.js'

const vertex = `#version 300 es
precision highp float;
layout(location=0) in vec4 motion;
layout(location=1) in vec4 style;
layout(location=2) in vec2 ends;
uniform highp sampler2D paths;
uniform vec2 viewport;
uniform float clockTime, ratio, front, closing, focus;
uniform bool phone;
out mediump vec4 tint;
void main() {
  int kind=int(style.y);
  bool related=focus==ends.x || focus==ends.y;
  float gain=focus==0. ? 1. : related ? 1.35 : .046;
  float t=fract(motion.x+motion.y*clockTime);
  float sampleAt=t*${samples}.;
  ivec2 ij=ivec2(int(sampleAt),int(style.x));
  vec4 p=mix(texelFetch(paths,ij,0),texelFetch(paths,ij+ivec2(1,0),0),fract(sampleAt));
  float u=p.z;
  float wake=smoothstep(-.075,.045,front-u);
  float shut=smoothstep(-.06,.07,closing-u);
  float crest=1.-smoothstep(.0,.08,abs(front-u));
  float glow=style.z>10. ? 1. : 0.;
  vec2 jitter=motion.zw;
  if (motion.y>0.) {
    jitter.y+=sin(t*19.+motion.x*93.+clockTime*.7)*1.6;
    gain*=.84+.16*cos(t*30.+motion.x*600.+clockTime*1.4);
  }
  vec3 ice=mix(vec3(.54,.39,1.), vec3(.18,.48,1.), smoothstep(.0,.64,u));
  ice=mix(ice,vec3(.11,.96,1.),smoothstep(.48,.97,u));
  vec3 fire=mix(vec3(1.,.12,.5),vec3(1.,.29,.12),smoothstep(.35,.68,u));
  fire=mix(fire,vec3(1.,.74,.21),smoothstep(.64,1.,u));
  vec3 color=ice;
  if (kind==6) {
    float burst=smoothstep(.17,.54,front);
    jitter*=1.-pow(1.-burst,3.);
    color=mix(vec3(1.,.68,.88),fire,burst);
    gain*=smoothstep(.0,.08,burst)*(1.-burst);
  } else if (kind==0) {
    float diverted=smoothstep(${source-.03},${source+.04},u)*wake*(1.-shut);
    gain*=mix(1.,.047,diverted)*(1.-smoothstep(.968,1.,u));
    gain*=1.+1.9*smoothstep(.12,.24,closing)*(1.-smoothstep(0.,.07,abs(closing-u)));
  } else if (kind==2) {
    color=vec3(.38,.45,.66);
  } else if (kind==3) {
    color=vec3(.84,.8,.94);
    gain*=smoothstep(.26,.38,front);
  } else {
    color=fire;
    if(kind==1) {
      // The warm bed represents the recorded answer, distinct from
      // the individual tested streams suspended above it.
      gain*=(.18+1.3*smoothstep(.52,.85,u)) * smoothstep(.345,.415,u)*(1.-smoothstep(.97,1.,u));
    }
    if(kind==5) {color=vec3(.42,.42,.5); gain*=.16;}
    gain*=wake*(1.-shut)*(1.+crest*3.);
    jitter.y*=1.+crest*.7;
    jitter.y*=smoothstep(-.015,.12,u-closing);
  }
  if(kind!=2 && kind!=3 && kind!=5) {
    color=mix(color,vec3(1.),(1.-glow)*.36*style.w);
  }
  vec2 pos=p.xy+(phone ? jitter.yx : jitter)*p.w;
  if (kind==1 || kind==4) {
    float lock=1.-smoothstep(.0,.105,abs(closing-u));
    // Pinch the warm channel down to the moving gate.
    float bank=.5-.136*sin((u-.08)*6.7)+.032*sin(13.*u)+.05*smoothstep(.3,.51,u);
    float center=mix(bank,phone ? .32 : .285,smoothstep(.49,.98,u));
    if(phone) pos.x=mix(pos.x,viewport.x*center,lock);
    else pos.y=mix(pos.y,viewport.y*center,lock);
  }
  gl_Position=vec4((pos/viewport*2.-1.)*vec2(1.,-1.),0.,1.);
  gl_PointSize=style.z*ratio;
  tint=vec4(color,gain*style.w);
  if(tint.a<.001) gl_Position.x=3.;
}`

const fragment = `#version 300 es
precision mediump float;
in mediump vec4 tint;
out vec4 outColor;
void main() {
  vec2 d=gl_PointCoord*2.-1.;
  float r2=dot(d,d);
  float light=.72*exp(-9.*r2)+.28*exp(-3.5*r2);
  outColor=vec4(tint.rgb,tint.a*light);
}`

function program(gl) {
  const result = gl.createProgram()
  for (const [type,source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
    const shader = gl.createShader(type)
    gl.shaderSource(shader,source)
    gl.compileShader(shader)
    if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader))
    gl.attachShader(result,shader)
    gl.deleteShader(shader)
  }
  gl.linkProgram(result)
  if (!gl.getProgramParameter(result,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(result))
  return result
}

export function renderer(canvas) {
  const gl = canvas.getContext('webgl2',{antialias:false,alpha:false,depth:false})
  if (!gl) return still(canvas)
  const shader = program(gl)
  gl.useProgram(shader)
  gl.clearColor(9/255,11/255,18/255,1)
  gl.enable(gl.BLEND)
  gl.blendFunc(gl.SRC_ALPHA,gl.ONE)
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer())
  for (const [index,count,offset] of [[0,4,0],[1,4,16],[2,2,32]]) {
    gl.enableVertexAttribArray(index)
    gl.vertexAttribPointer(index,count,gl.FLOAT,false,40,offset)
  }
  gl.bindTexture(gl.TEXTURE_2D,gl.createTexture())
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST)
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST)
  const uniforms = {}
  for (const name of ['viewport','ratio','phone','clockTime','front','closing','focus']) {
    uniforms[name] = gl.getUniformLocation(shader,name)
  }
  let count
  return {
    animated:true,
    set(scene) {
      const {width,height,paths,points,phone} = scene
      const ratio = Math.min(2,devicePixelRatio)
      canvas.width = Math.round(width*ratio)
      canvas.height = Math.round(height*ratio)
      gl.viewport(0,0,canvas.width,canvas.height)
      gl.uniform2f(uniforms.viewport,width,height)
      gl.uniform1f(uniforms.ratio,ratio)
      gl.uniform1i(uniforms.phone,phone)
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,samples+1,paths.length/(samples+1)/4,
        0,gl.RGBA,gl.FLOAT,paths)
      gl.bufferData(gl.ARRAY_BUFFER,points,gl.STATIC_DRAW)
      count = points.length/10
    },
    draw(time, front, closing, focus) {
      gl.clear(gl.COLOR_BUFFER_BIT)
      gl.uniform1f(uniforms.clockTime,time)
      gl.uniform1f(uniforms.front,front)
      gl.uniform1f(uniforms.closing,closing)
      gl.uniform1f(uniforms.focus,focus)
      gl.drawArrays(gl.POINTS,0,count)
    }
  }
}

// A still uses the same paths, densities, masks and point samples.
function still(canvas) {
  const ctx = canvas.getContext('2d')
  const sprites = new Map()
  function sprite(color) {
    if (sprites.has(color)) return sprites.get(color)
    const tile = document.createElement('canvas')
    tile.width = tile.height = 32
    const c = tile.getContext('2d')
    const g = c.createRadialGradient(16,16,0,16,16,16)
    for (const [r,a] of [[0,1],[.28,.57],[.6,.1],[1,0]]) g.addColorStop(r,`rgba(${color},${a})`)
    c.fillStyle = g
    c.fillRect(0,0,32,32)
    sprites.set(color,tile)
    return tile
  }
  let scene
  return {
    animated:false,
    set(s) {
      scene = s
      const ratio = Math.min(2,devicePixelRatio)
      canvas.width=s.width*ratio
      canvas.height=s.height*ratio
      ctx.scale(ratio,ratio)
      ctx.globalCompositeOperation='lighter'
    },
    draw(time,front,closing,focus) {
      const {width,height,phone,paths,points} = scene
      ctx.clearRect(0,0,width,height)
      for (let i=0;i<points.length;i+=10) {
        const t=points[i]*samples, kind=points[i+5], size=points[i+6]
        if (kind===6) continue
        const k=(points[i+4]*(samples+1)+Math.floor(t))*4
        const read = j=>mix(paths[k+j],paths[k+j+4],t%1)
        const u=read(2), warm=front>1 && closing<1
        const related=points[i+8]===focus || points[i+9]===focus
        let gain=focus && !related ? .045 : 1
        const q=Math.round(u*24)/24
        let color=[145-85*q,105+140*q*q,255]
        if (kind===0) {
          if (warm) gain*=1-.95*smooth(source-.03,source+.04,u)
        } else if (kind===2) color=[98,115,167]
        else if (kind===3) {
          if (front<1) continue
          color=[214,204,240]
        } else {
          if (!warm) continue
          color=[255,50+145*q*q,140-80*q]
          if (kind===1) gain*=(.18+1.3*smooth(.52,.85,u))*smooth(first,.415,u)
          if (kind===5) {color=[106,106,125]; gain*=.16}
        }
        const x=read(0)+points[i+(phone?3:2)]*read(3)
        const y=read(1)+points[i+(phone?2:3)]*read(3)
        ctx.globalAlpha=Math.min(1,points[i+7]*gain)
        ctx.drawImage(sprite(color.map(Math.round).join(',')),x-size/2,y-size/2,size,size)
      }
    }
  }
}
