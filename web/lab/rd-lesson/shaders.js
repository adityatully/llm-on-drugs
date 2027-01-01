// Coordinates are fractions of the stage, with y increasing downwards.
export const vertex = `
precision highp float;
attribute vec4 seed;     // phase, random, bell-shaped offset, random
attribute vec4 field;    // layer position, depth, fraction allocated to type
attribute vec4 words;
attribute vec4 test;
attribute vec4 edge;     // endpoints of one measured link
uniform vec2 view;
uniform float dpr, time, stage, held, narrow, halo;
uniform vec2 share;
uniform float midLayer;
varying mediump vec3 light;

float ramp(float t) { return smoothstep(0., 1., t); }
vec3 cold(float x) {
  return mix(vec3(.36,.21,1.),vec3(.17,.87,1.),x)
       + vec3(.05,.04,.28)*sin(x*3.14159);
}
vec3 warm(float x) {
  return mix(vec3(1.,.16,.42),vec3(1.,.68,.19),x);
}
void main() {
  float phase = seed.x;
  float r = seed.y;
  float z = seed.z;
  float q = seed.w;
  float toField = clamp(stage,0.,1.);
  float pull = clamp(stage-1.,0.,1.);
  float release = clamp(stage-2.,0.,1.);
  float route = clamp(1.-abs(stage-4.),0.,1.);
  float trial = clamp(stage-4.,0.,1.);
  float intro = clamp(1.+stage,0.,1.);
  float heat = clamp(release - trial * held,0.,1.);
  float wave = 1.-toField+release;
  // The expanding crest tracks the switch from the original to the new reply.
  float surge = sin(3.14159 * release);
  float radius = length((field.xy-.5)*vec2(1.,.68));
  float front = 1.-smoothstep(0.,.11,abs(radius-.6*release));
  float x = fract(phase+time*(.018+.035*q));
  float strand = floor(r*14.)/13.;
  float silk = mix(r,strand,.92);
  float arc = sin(x*6.65-1.2+sin(time*.24)*.32);
  float wavelet = sin(11.*x-6.*silk+time*.29);
  float sheet = .074*sin(5.85*x+silk*4.3+time*.17) + .018*wavelet;
  float core = .017*sin(11.*x+time*.38)+.014*wavelet;
  float y = .517+.066*arc + mix(core,sheet,step(.55,r))
          + z*(.0015+.012*q*q+.053*step(.91,q));
  y = mix(y,.516+(y-.517)*.71,narrow);
  y = mix(y,.507+(y-.517)*.42,trial);
  vec2 stream = vec2(x,y);
  // Each horizontal band is a sample from one layer. Pinch the bands
  // toward the selected neuron, without turning the field into active links.
  vec2 delta = field.xy-.5;
  float pinch = exp(-6.*length(delta*vec2(1.,.53)));
  vec2 points = field.xy - delta*pinch*.92*pull;
  points.y -= pull*.102*(1.-pinch);
  vec2 pos = mix(points,stream,wave);
  pos += surge*front*(field.xy-.5)*.18;
  float tint = mix(field.z,x,wave);
  vec3 color = mix(cold(tint),warm(tint),heat);
  float sparkle = pow(fract(23.*r),12.);
  float size = 1.63 + 1.32*q + 1.95*sparkle;
  float power = (.18+.45*fract(r*17.)+.78*sparkle)*(.83+.17*sin(time*1.5+q*50.));
  power *= 1.-.68*step(.91,q);
  float glow = wave;
  power = mix((.19+.43*q)*(.85+.15*field.z),power,wave);
  size = mix(1.4+1.34*q,size,wave);
  power *= 1.+2.3*surge*front;
  size *= 1.+.6*surge*front;

  // Two equal-length mirrored arcs. Rejected samples are dark, never
  // redistributed onto the weaker link.
  float second = step(.5,phase);
  float u = fract(phase*2.+time*(.07+.105*r));
  float v = u*u*(3.-2.*u);
  vec2 path = mix(edge.xy,edge.zw,mix(vec2(u,v),vec2(v,u),narrow));
  float crossOffset = sin(u*3.14159)*(.052*(floor(r*52.)/13.-.5)+z*(.002+.012*q*q));
  path += mix(vec2(0.,crossOffset),vec2(crossOffset*1.65,0.),narrow);
  float keep = step(fract(q*9.),mix(share.x,share.y,second)) * step(r,.27);
  float depth = mix(mix(0.,midLayer,u),mix(midLayer,1.,u),second);
  pos = mix(pos,path,route);
  power = mix(power,keep*(.12+.48*fract(r*17.)),route);
  size = mix(size,1.92+2.*fract(q*19.),route);
  color = mix(color,vec3(1.,.392+.4*depth,.627-.212*depth),route);

  if (field.w > .5) {
    float change = ramp((release-.19*words.x-.055*q)/.75);
    vec2 letters = mix(words.xy,words.zw,change);
    float testMix = ramp((held-.19*test.x-.055*q)/.75);
    if (stage >= 4.) letters = mix(test.xy,test.zw,testMix);
    float burst = sin(change*3.14159);
    if (stage >= 4.) burst = sin(testMix*3.14159);
    float gather = ramp((intro-.25*words.x)/.75);
    float ink = (1.-toField)*gather + pull;
    ink *= 1.-route;
    // Lift from the English baseline, roll over a moving crest, then fall
    // into the French glyphs. Every point keeps its own destination.
    float angle = r*6.28318+change*3.2;
    letters += burst*vec2(.105*cos(angle)+z*.041,-.16+.1*sin(angle)+z*.054);
    float spray = step(.87,q);
    letters += vec2(cos(time*.6+r*27.),sin(time*.7+r*27.))*
               (1.+spray*(6.+16.*abs(z)))/view;
    pos = mix(pos,letters,ink);
    float lang = stage >= 4. ? 1.-testMix : change;
    vec3 pigment = mix(cold(letters.x),warm(letters.x),lang);
    color = mix(color,mix(pigment,vec3(1.),.32*(1.-burst)),ink);
    power = mix(power,(.29+.6*r)*(1.-.47*spray)*(1.-.33*burst),ink);
    size = mix(size,1.45+q*1.55,ink);
    glow = mix(glow,.26+.74*burst,ink);
  }
  // CPU submits a fixed subset for a wider, low-intensity skirt.
  size *= mix(1.,1.16,narrow);
  if (halo > .5) {
    power *= .119*glow;
    size *= 9.;
  }
  light = color*power;
  if (power < .001) pos = vec2(-1.);
  gl_Position = vec4(pos*vec2(2.,-2.)+vec2(-1.,1.),0.,1.);
  gl_PointSize = size*dpr;
}
`
export const fragment = `
precision mediump float;
varying mediump vec3 light;
void main() {
  vec2 d = 2.*gl_PointCoord-1.;
  float rr = dot(d,d);
  float falloff = max(0.,exp(-4.5*rr)-.0111);
  gl_FragColor = vec4(light*falloff,1.);
}
`

export function renderer(canvas) {
  const gl = canvas.getContext('webgl', {alpha:false, antialias:false, depth:false})
  if (!gl) return null
  function shader(type, code) {
    const s = gl.createShader(type)
    gl.shaderSource(s, code)
    gl.compileShader(s)
    if (!gl.getShaderParameter(s,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s))
    return s
  }
  const program = gl.createProgram()
  gl.attachShader(program,shader(gl.VERTEX_SHADER,vertex))
  gl.attachShader(program,shader(gl.FRAGMENT_SHADER,fragment))
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program))
  gl.useProgram(program)
  gl.clearColor(9/255,10/255,17/255,1)
  gl.enable(gl.BLEND)
  gl.blendFunc(gl.ONE,gl.ONE)
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer())
  const names = ['seed','field','words','test','edge']
  names.forEach((name,i) => {
    const loc = gl.getAttribLocation(program,name)
    gl.enableVertexAttribArray(loc)
    gl.vertexAttribPointer(loc,4,gl.FLOAT,false,80,i*16)
  })
  const uniforms = {}
  for (const key of ['view','dpr','time','stage','held','narrow','halo','share','midLayer']) {
    uniforms[key] = gl.getUniformLocation(program,key)
  }
  let count
  return {
    build({width,height,dpr,vertices,narrow,shares,midLayer}) {
      count = vertices.length/20
      gl.viewport(0,0,canvas.width,canvas.height)
      gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.STATIC_DRAW)
      gl.uniform2f(uniforms.view,width,height)
      gl.uniform2fv(uniforms.share,shares)
      gl.uniform1f(uniforms.midLayer,midLayer)
      gl.uniform1f(uniforms.dpr,dpr)
      gl.uniform1f(uniforms.narrow,+narrow)
    },
    draw(time,stage,held) {
      gl.clear(gl.COLOR_BUFFER_BIT)
      gl.uniform1f(uniforms.time,time)
      gl.uniform1f(uniforms.stage,stage)
      gl.uniform1f(uniforms.held,held)
      gl.uniform1f(uniforms.halo,1)
      gl.drawArrays(gl.POINTS,0,Math.floor(count/6))
      gl.uniform1f(uniforms.halo,0)
      gl.drawArrays(gl.POINTS,0,count)
    }
  }
}
