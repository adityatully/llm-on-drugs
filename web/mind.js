// The model as a brain of light. The shape is a drawing. The brightness is data:
// 36 slices = 36 layers, 32 places around a slice = attention heads, the core = the MLP.
// Each drug also bends space, light and time. That part is art, and the page says so.

const LAYERS = 36, PARTS = 33;
const TAU = Math.PI * 2;
export const ORDER = ["stimulant", "hallucinogen", "deliriant", "euphoric", "placebo"];

// ---- shape ----

const lobes = [ // center, radii
  [-0.3, 0.12, 0, 0.5, 0.66, 0.98], [0.3, 0.12, 0, 0.5, 0.66, 0.98], // hemispheres
  [-0.5, -0.27, 0.2, 0.29, 0.25, 0.54], [0.5, -0.27, 0.2, 0.29, 0.25, 0.54], // temporal lobes
  [0, -0.47, -0.6, 0.48, 0.25, 0.35], // cerebellum
  [0, -0.8, -0.3, 0.13, 0.6, 0.15], // stem
];
const inside = (x, y, z) => lobes.some(([a, b, c, p, q, r]) =>
  ((x - a) / p) ** 2 + ((y - b) / q) ** 2 + ((z - c) / r) ** 2 < 1);

// Winding valleys on the surface, so that it reads as a brain.
function fold(x, y, z) {
  const a = 9.5 * x + 1.9 * Math.sin(7.4 * z + 3.1 * y);
  const b = 9.8 * z + 2.1 * Math.sin(6.6 * y + 3.0 * x);
  const c = 8.8 * y + 1.7 * Math.sin(7.7 * x + 3.6 * z);
  const n = Math.abs(Math.sin(a) * Math.cos(b) + Math.sin(b) * Math.cos(c) + Math.sin(c) * Math.cos(a));
  const t = Math.min(1, n / 0.7);
  return t * t * (3 - 2 * t);
}

function seeded(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function buildPoints(density) {
  const rnd = seeded(7);
  const points = []; // x y z | layer part angle base | four random numbers | 1 for the one point that stands for its part in the chart
  const add = (x, y, z, layer, part, angle, base) =>
    points.push([x, y, z, layer, part, angle, base, rnd(), rnd(), rnd(), rnd(), 0]);
  for (let layer = 0; layer < LAYERS; layer++) {
    const y = -1.02 + 1.78 * layer / (LAYERS - 1);
    const low = Math.min(1, Math.max(0, (-0.2 - y) / 0.5));
    const zc = -0.3 * low;
    const radius = (angle, height = y) => {
      const dx = Math.sin(angle), dz = Math.cos(angle);
      for (let r = 1.35; r > 0.04; r -= 0.012) {
        if (inside(dx * r, height, zc + dz * r)) return r;
      }
      return 0;
    };
    // Some directions miss the shape, such as the gap between the two halves.
    // The 32 heads share the directions that hit it, so every head has a place.
    const hits = Array.from({ length: 720 }, (_, i) => i / 720).filter(turn => radius(turn * TAU) > 0.1);
    const direction = u => hits[Math.min(hits.length - 1, Math.floor(u * hits.length))] + (u * hits.length % 1) / 720;
    for (let part = 0; part < 32; part++) {
      const middle = radius(direction((part + 0.5) / 32) * TAU);
      const n = Math.round(density * (0.22 + middle));
      for (let i = 0; i < n; i++) {
        const turn = direction((part + (i + rnd()) / n) / 32);
        const line = i % 5 < 2; // two of five points draw the slice, the others the skin between slices
        const here = y + (rnd() - 0.5) * (line ? 0.008 : 0.05);
        const r = radius(turn * TAU, here) || radius(turn * TAU);
        if (r < 0.1) continue;
        const x = Math.sin(turn * TAU) * r, z = zc + Math.cos(turn * TAU) * r;
        const f = fold(x, here, z);
        const s = 0.9 + 0.1 * f;
        add(x * s, here, zc + (z - zc) * s, layer, part, turn, (0.05 + 0.95 * f) * (line ? 1 : 0.6));
      }
    }
    const core = Math.round(density * 1.6);
    for (let i = 0; i < core; i++) {
      const turn = rnd(), r = radius(turn * TAU) * 0.62 * Math.sqrt(rnd());
      add(Math.sin(turn * TAU) * r, y + (rnd() - 0.5) * 0.03, zc + Math.cos(turn * TAU) * r, layer, 32, turn, 0.22);
    }
  }
  for (let i = 0; i < density * 24; i++) { // dust in the room
    add((rnd() - 0.5) * 7, (rnd() - 0.5) * 3.4, (rnd() - 0.5) * 4, -1, 0, rnd(), rnd() * rnd());
  }
  for (let i = points.length - 1; i > 0; i--) { // mixed, so that a slow device can draw only the first part
    const j = Math.floor(rnd() * (i + 1));
    [points[i], points[j]] = [points[j], points[i]];
  }
  const seen = new Map(), first = [], rest = []; // three points of every part come first, so none can go missing
  for (const point of points) {
    const id = point[3] * 33 + point[4], count = seen.get(id) ?? 0;
    seen.set(id, count + 1);
    if (point[3] >= 0 && !count) point[11] = 1;
    (point[3] >= 0 && count < 3 ? first : rest).push(point);
  }
  points.splice(0, points.length);
  for (const point of first) points.push(point);
  for (const point of rest) points.push(point);
  return new Float32Array(points.flat());
}

// ---- shaders ----

const HEAD = `#version 300 es
precision highp float;
uniform float uTime, uDose, uWave;
uniform float uW[5]; // how much of each drug is in the room, already times the dose
uniform vec3 uColA, uColB;
uniform vec2 uCenter; uniform float uAspect;
#define STIM uW[0]
#define HALL uW[1]
#define DELI uW[2]
#define EUPH uW[3]
#define PLAC uW[4]
`;

const POINTS_VS = HEAD + `
layout(location=0) in vec3 aPos;
layout(location=1) in vec4 aCell; // layer, part, angle, base light
layout(location=2) in vec4 aRnd;
layout(location=3) in float aOne;
uniform float uFlat, uCell; uniform vec4 uBox; // the chart: 0 = brain, 1 = chart; size of a dot; left, bottom, width, height
uniform sampler2D uMap;
uniform float uScale, uTurn, uTilt, uPixel, uGain, uCalm;
out vec3 vCol; out float vDisc;
vec2 spin(vec2 v, float a) { float c = cos(a), s = sin(a); return vec2(c*v.x - s*v.y, s*v.x + c*v.y); }
vec3 rainbow(float t) { return .5 + .5*cos(6.2832*(t + vec3(0., .33, .67))); }
void main() {
  vec3 p = aPos;
  bool dust = aCell.x < 0.;
  float layer = max(aCell.x, 0.) / 35.;
  float v = dust ? 0. : texelFetch(uMap, ivec2(int(aCell.y), int(aCell.x)), 0).r;
  float t = uTime;
  vec3 r = aRnd.xyz * 6.2832;

  // Sober: one slow breath every eleven seconds.
  p *= 1. + uCalm * .014 * sin(t * .571);
  if (dust) p += .16 * sin(t * .07 + r);
  p.xz *= 1. + v * .13 * aRnd.x;

  // Stimulant: everything trembles and runs.
  p += STIM * .013 * sin(t * vec3(31., 37., 29.) + r * 3.) * (.35 + v);
  // Hallucinogen: slices twist against each other and the walls breathe.
  p.xz = spin(p.xz, HALL * 1.5 * sin(p.y * 1.9 + t * .42));
  p.xz *= 1. + HALL * .2 * sin(p.y * 7.5 - t * 1.25 + aCell.z * 12.566);
  p.y += HALL * .07 * sin(aCell.z * 18.85 + t * .9);
  // Deliriant: pieces come loose and wander off.
  vec3 loose = vec3(sin(t*.31 + r.x) + sin(t*.17 + r.y), sin(t*.23 + r.z) - .5, cos(t*.27 + r.y));
  p += DELI * .42 * pow(aRnd.w, 4.) * loose;
  p.x += DELI * .1 * sin(floor(aCell.x / 5.) * 2.4 + t * .33);
  // Euphoric: it swells, and light rises from it.
  float up = fract(t * .07 + aRnd.w);
  float riser = step(.72, aRnd.z) * EUPH;
  p *= 1. + EUPH * .07;
  p.y += riser * up * 1.5; p.xz *= 1. + riser * up * .55;
  // Placebo: every slice is pushed the same distance, in a random direction.
  float a = fract(sin(aCell.x * 78.233 + 3.1) * 43758.5) * 6.2832;
  if (!dust) p.xz += PLAC * .15 * vec2(cos(a), sin(a));

  p.xz = spin(p.xz, uTurn);
  p.yz = spin(p.yz, uTilt);
  float depth = 3.6 / (3.6 - p.z);
  vec2 q = p.xy * depth * uScale;
  gl_Position = vec4(uCenter + vec2(q.x / uAspect, q.y), 0., 1.);

  float wave = exp(-pow((layer - uWave) * 7., 2.));
  float front = dust ? .5 : smoothstep(-1.1, .9, p.z);
  float run = .5 + .5 * sin((aCell.z * 5. - t * 1.9 + layer * 4.) * 6.2832);
  float light = aCell.w * mix(.05, .62, front * front);
  light *= mix(1., .55, uDose);
  light += v * v * (.3 + .7 * aCell.w) * mix(.3, 1.5, front) * (1. + STIM * (run * 1.5 - .5));
  light += wave * .95 * aCell.w;
  light *= 1. - riser * up;
  if (dust) light = aCell.w * .55 * (.6 + .4 * sin(t * .5 + r.x));

  vec3 cold = vec3(.80, .86, 1.);
  float heat = clamp(v * 1.25 + wave * .8 + aRnd.y * .15, 0., 1.);
  vec3 drug = mix(uColA, uColB, heat * heat);
  vec3 trip = rainbow(aCell.z * .5 + p.y * .28 + t * .045) * vec3(1.15, .75, 1.2);
  drug = mix(drug, mix(trip, uColB, heat * .35), min(HALL * 1.3, .92));
  float tint = clamp(uDose * 1.5 + wave, 0., 1.) * (dust ? .8 : 1.);
  vCol = mix(cold, drug, tint) * light * uGain;
  float size = dust ? 1. + 1.6 * aRnd.x : 1.5 + 1.5 * aRnd.x * aRnd.x * aRnd.x + 2.0 * v + wave;
  gl_PointSize = clamp(size * uPixel * depth, 1., 14. * uPixel);

  // The brain unfolds into a chart: one column per layer, one row per head, the MLP at the bottom.
  // One point per part stays, and its light depends on the measured value only.
  float f = clamp(uFlat * 1.7 - aRnd.x * .7, 0., 1.);
  f = f * f * (3. - 2. * f);
  vDisc = f * aOne;
  if (dust) vCol *= 1. - .8 * f;
  else {
    vec2 cell = uBox.xy + uBox.zw * vec2((aCell.x + .5) / 36., 1. - (aCell.y + .5 + (aCell.y > 31.5 ? .8 : 0.)) / 33.8);
    gl_Position.xy = mix(gl_Position.xy, cell, f);
    vec3 part = mix(vec3(.055, .06, .078), mix(uColA, uColB, v * v) * (.2 + 1.5 * v * v), smoothstep(0., .2, v));
    vCol = mix(vCol, part * aOne, f);
    gl_PointSize = mix(gl_PointSize, uCell * (.42 + 1.7 * v * v), f) /* the size shows the change too */;
  }
}`;

const POINTS_FS = `#version 300 es
precision mediump float;
in vec3 vCol; in float vDisc; out vec4 o;
void main() {
  vec2 d = gl_PointCoord * 2. - 1.;
  float a = mix(exp(-dot(d, d) * 2.6) - .07, smoothstep(1., .72, length(d)), vDisc);
  if (a <= 0.) discard;
  o = vec4(vCol * a, 1.);
}`;

const QUAD_VS = `#version 300 es
out vec2 uv;
void main() { uv = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.; gl_Position = vec4(uv * 2. - 1., 0., 1.); }`;

// Memory of the last frame, pulled in the direction of the drug.
const TRAIL_FS = HEAD + `
in vec2 uv; out vec4 o;
uniform sampler2D uNow, uLast; uniform float uStep;
void main() {
  vec2 c = uCenter * .5 + .5, d = uv - c;
  d.x *= uAspect;
  float zoom = STIM * .016 + HALL * .011 + EUPH * .003, turn = HALL * .009;
  float s = sin(turn * uStep), k = cos(turn * uStep);
  d = mat2(k, -s, s, k) * d * (1. - zoom * uStep);
  d.x /= uAspect;
  vec2 from = c + d;
  from.y -= EUPH * .0035 * uStep;
  from += DELI * .0022 * uStep * vec2(sin(uv.y * 11. + uTime * .5), cos(uv.x * 9. - uTime * .4) + .5);
  float keep = STIM * .68 + HALL * .955 + DELI * .90 + EUPH * .93 + PLAC * .5;
  keep = pow(min(keep, .96), uStep);
  vec3 last = texture(uLast, from).rgb * keep - .0012 * uStep;
  o = vec4(max(texture(uNow, uv).rgb, last), 1.);
}`;

const SCREEN_FS = HEAD + `
in vec2 uv; out vec4 o;
uniform sampler2D uImage;
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f*f*(3. - 2.*f);
  return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y);
}
float cloud(vec2 p) { return .55*noise(p) + .3*noise(p*2.1+7.) + .15*noise(p*4.3+3.); }
vec3 rainbow(float t) { return .5 + .5*cos(6.2832*(t + vec3(0., .33, .67))); }
vec3 glow(vec2 p) {
  return textureLod(uImage, p, 2.).rgb * .34 + textureLod(uImage, p, 3.5).rgb * .34 + textureLod(uImage, p, 5.).rgb * .42;
}
void main() {
  vec2 c = uCenter * .5 + .5;
  vec2 d = (uv - c) * vec2(uAspect, 1.);
  float r = length(d), ang = atan(d.y, d.x), t = uTime;
  vec2 p = uv;
  p += HALL * .010 * vec2(sin(uv.y * 13. + t * .8), cos(uv.x * 11. - t * .65));
  p += DELI * .004 * vec2(sin(uv.y * 31. + t * .9), 0.);

  // Red and blue separate.
  vec2 split = (uv - c) * (STIM * .010 + HALL * .015) + vec2(DELI * .006, 0.);
  vec3 img = vec3(texture(uImage, p - split).r, texture(uImage, p).g, texture(uImage, p + split).b);
  // Deliriant: double vision.
  vec2 two = DELI * .035 * vec2(cos(t * .37), .45 * sin(t * .29));
  img = mix(img, .72 * (img + texture(uImage, p + two).rgb), min(DELI * 1.4, 1.));
  // Stimulant: tunnel vision, light smears toward the edge.
  if (STIM > .01) {
    vec3 smear = vec3(0.);
    for (int i = 1; i <= 6; i++) smear += texture(uImage, c + (uv - c) * (1. - float(i) * .028 * STIM)).rgb;
    img += smear * .085 * STIM;
  }
  img += glow(p) * (.75 + EUPH * .8 + HALL * .35);

  // The air around the brain.
  vec3 air = vec3(.016, .017, .024) + vec3(.020, .024, .036) * exp(-r * 1.9);
  air += uColA * uDose * .20 * exp(-r * 1.5);
  float rings = sin(9. * log(r + .06) - t * .75 + 3. * sin(ang * 3. + t * .16));
  float rays = sin(ang * 8. + 2.2 * log(r + .06) + t * .22);
  air += HALL * rainbow(log(r + .1) * .42 - t * .035 + ang * .159) * .42 * smoothstep(-.35, 1.2, rings * .65 + rays * .55) * smoothstep(.25, 1.1, r);
  float streak = pow(noise(vec2(ang * 34., r * 2.2 - t * 2.4)), 5.);
  air += STIM * uColA * .42 * streak * smoothstep(.3, 1.1, r);
  air += DELI * vec3(.085, .078, .032) * cloud(uv * vec2(uAspect, 1.) * 2.1 + vec2(t * .045, -t * .02)) * 1.5;
  air += EUPH * (vec3(.42, .15, .035) * pow(max(0., 1. - uv.y), 2.2) * .85 + vec3(.13, .07, .03) * exp(-r * 1.2));
  air += PLAC * .012 * noise(uv * 340.);

  vec3 col = air + img;
  // Deliriant: shadows cross the view.
  col *= 1. - DELI * .78 * smoothstep(.5, .74, cloud(uv * vec2(uAspect, 1.) * 1.25 - vec2(t * .06, t * .025)));
  col *= 1. - STIM * .5 * smoothstep(.65, 1.5, r);
  col = 1. - exp(-col * 1.45);
  col += (hash(gl_FragCoord.xy + fract(t) * 61.) - .5) / 180.;
  o = vec4(col, 1.);
}`;

// ---- engine ----

export function createMind(canvas, { still = false } = {}) {
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, powerPreference: "high-performance" });
  const silent = { ok: false, take() {}, sober() {}, dose() {}, light() {}, place() {}, point() {}, preview() {}, front() {}, chart() {} };
  if (!gl) return silent;

  function program(vs, fs) {
    const p = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, source);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(p));
    const at = {};
    for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
      const name = gl.getActiveUniform(p, i).name;
      at[name.replace("[0]", "")] = gl.getUniformLocation(p, name);
    }
    return { p, at };
  }

  const small = Math.min(innerWidth, innerHeight) < 600;
  const data = buildPoints(small ? 34 : 86);
  const total = data.length / 12;
  let points, trail, final, pointsVao, emptyVao, mapTexture, now, memory = [], format;

  function setup() {
    points = program(POINTS_VS, POINTS_FS);
    trail = program(QUAD_VS, TRAIL_FS);
    final = program(QUAD_VS, SCREEN_FS);
    emptyVao = gl.createVertexArray();
    pointsVao = gl.createVertexArray();
    gl.bindVertexArray(pointsVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    [[0, 3, 0], [1, 4, 3], [2, 4, 7], [3, 1, 11]].forEach(([slot, size, from]) => {
      gl.enableVertexAttribArray(slot);
      gl.vertexAttribPointer(slot, size, gl.FLOAT, false, 48, from * 4);
    });
    mapTexture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, mapTexture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R8, PARTS, LAYERS);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    format = gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float") ? gl.RGBA16F : gl.RGBA8;
    now = null; memory = [];
  }

  function target(w, h, mips) {
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, mips ? Math.floor(Math.log2(Math.max(w, h))) + 1 : 1, format, w, h);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mips ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE);
    const frame = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    return { texture, frame, w, h };
  }

  const state = {
    time: 0, dose: 0, doseTo: 0, wave: 2, waving: false, turn: 0, tilt: 0,
    weights: new Float32Array(5), weightsTo: new Float32Array(5),
    a: [0.8, 0.86, 1], b: [1, 1, 1], aTo: [0.8, 0.86, 1], bTo: [1, 1, 1],
    x: 0, y: 0, s: 0.6, xTo: 0, yTo: 0, sTo: 0.6, placed: false, flat: 0, flatTo: 0, box: [0, 0, 1, 1], cell: 8, px: 0, py: 0, pxTo: 0, pyTo: 0,
    map: new Float32Array(LAYERS * PARTS), mapTo: new Float32Array(LAYERS * PARTS),
  };
  const bytes = new Uint8Array(LAYERS * PARTS);
  let quality = small ? 0.8 : 1, share = 1, slow = 0, trial = null, useless = 0, last = 0, queued = false, lost = false;

  function resize() {
    const ratio = Math.min(devicePixelRatio || 1, 2) * quality, W = canvas.clientWidth || innerWidth, H = canvas.clientHeight || innerHeight;
    const limit = Math.min(1, Math.sqrt(3.2e6 / (W * H * ratio * ratio)));
    const w = Math.max(2, Math.round(W * ratio * limit)), h = Math.max(2, Math.round(H * ratio * limit));
    if (now && canvas.width === w && canvas.height === h) return;
    canvas.width = w;
    canvas.height = h;
    const past = [now, ...memory], last = memory[0];
    now = target(w, h, false);
    memory = [target(w, h, true), target(w, h, true)];
    if (last) { // carry the light trails over, so a new size does not flash
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, last.frame);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, memory[0].frame);
      gl.blitFramebuffer(0, 0, last.w, last.h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.LINEAR);
    }
    for (const old of past) if (old) { gl.deleteTexture(old.texture); gl.deleteFramebuffer(old.frame); }
  }

  function shared({ p, at }) {
    gl.useProgram(p);
    gl.uniform1f(at.uTime, state.time);
    gl.uniform1f(at.uDose, state.dose);
    gl.uniform1f(at.uWave, state.wave);
    gl.uniform1fv(at.uW, state.weights.map(w => w * state.dose * (1 - state.flat)));
    gl.uniform3fv(at.uColA, state.a);
    gl.uniform3fv(at.uColB, state.b);
    gl.uniform2f(at.uCenter, state.x, state.y);
    gl.uniform1f(at.uAspect, canvas.width / canvas.height);
  }

  function bind(unit, texture, location) {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.uniform1i(location, unit);
  }

  function draw(dt) {
    const ease = rate => still ? 1 : 1 - Math.exp(-dt * rate);
    const toward = (key, rate) => { state[key] += (state[key + "To"] - state[key]) * ease(rate); };
    toward("flat", state.flatTo ? 2.6 : 3.4);
    if (Math.abs(state.flatTo - state.flat) < 0.004) state.flat = state.flatTo;
    toward("dose", state.doseTo > state.dose ? 2.2 : 0.75); // comes on fast, fades slowly
    for (const k of ["x", "y", "s"]) toward(k, 2.6);
    for (const k of ["px", "py"]) toward(k, 3);
    for (let i = 0; i < 5; i++) state.weights[i] += (state.weightsTo[i] - state.weights[i]) * ease(2.4);
    for (let i = 0; i < 3; i++) {
      state.a[i] += (state.aTo[i] - state.a[i]) * ease(3);
      state.b[i] += (state.bTo[i] - state.b[i]) * ease(3);
    }
    for (let i = 0; i < bytes.length; i++) {
      state.map[i] += (state.mapTo[i] - state.map[i]) * ease(state.mapTo[i] > state.map[i] ? 16 : 5);
      bytes[i] = Math.round(state.map[i] * 255);
    }
    if (state.waving) {
      state.wave += dt * 0.72;
      if (state.wave > 1.6 || still) { state.waving = false; state.wave = 2; }
    }
    state.time += still ? 0 : dt;
    const w = canvas.width, h = canvas.height, t = state.time;

    gl.bindTexture(gl.TEXTURE_2D, mapTexture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, PARTS, LAYERS, gl.RED, gl.UNSIGNED_BYTE, bytes);
    gl.viewport(0, 0, w, h);

    gl.bindFramebuffer(gl.FRAMEBUFFER, now.frame);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    shared(points);
    bind(0, mapTexture, points.at.uMap);
    gl.uniform1f(points.at.uScale, state.s);
    gl.uniform1f(points.at.uTurn, 1.12 + 0.42 * Math.sin(t * 0.13) + state.px * 0.5);
    gl.uniform1f(points.at.uTilt, 0.24 + 0.05 * Math.sin(t * 0.17) + state.py * 0.18);
    gl.uniform1f(points.at.uPixel, h / 800 * (0.75 + state.s * 0.5));
    gl.uniform1f(points.at.uGain, (small ? 1.5 : 1) / share);
    gl.uniform1f(points.at.uCalm, still ? 0 : 1);
    gl.uniform1f(points.at.uFlat, state.flat);
    gl.uniform4fv(points.at.uBox, state.box);
    gl.uniform1f(points.at.uCell, state.cell * h / (canvas.clientHeight || innerHeight));
    gl.bindVertexArray(pointsVao);
    gl.drawArrays(gl.POINTS, 0, Math.floor(total * share));
    gl.disable(gl.BLEND);

    gl.bindVertexArray(emptyVao);
    const [before, after] = memory;
    gl.bindFramebuffer(gl.FRAMEBUFFER, after.frame);
    shared(trail);
    gl.uniform1f(trail.at.uStep, still ? 99 : Math.min(3, dt * 60));
    bind(0, now.texture, trail.at.uNow);
    bind(1, before.texture, trail.at.uLast);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    memory.reverse();

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    shared(final);
    bind(0, after.texture, final.at.uImage);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // A slow device gets fewer pixels first, then fewer points. Browsers that save battery stop at 30 frames per second,
  // whatever we draw. So every step is a trial: if it does not make the page faster, it is taken back.
  function adapt(dt) {
    if (dt > 0.2 || ++seen < 90) return; // the first frames are slow because the page is still loading
    if (trial) {
      trial.times.push(dt);
      if (trial.times.length < 40) return;
      const typical = trial.times.slice(10).sort((a, b) => a - b)[15];
      if (typical > trial.before * 0.85) { ({ quality, share } = trial); useless++; }
      trial = null;
      return resize();
    }
    slow = dt > 0.024 ? slow + 1 : Math.max(0, slow - 1);
    recent = [...recent.slice(-23), dt];
    if (slow < 24 || useless > 1) return;
    slow = 0;
    const next = { quality: Math.max(0.35, quality * 0.6), share: Math.max(0.3, share * 0.55) }, pixels = useless === 0 && next.quality < quality;
    if (!pixels && next.share >= share) return;
    trial = { quality, share, times: [], before: [...recent].sort((a, b) => a - b)[12] };
    if (pixels) quality = next.quality; else share = next.share;
    resize();
  }

  let recent = [], seen = 0;
  function frame(at) {
    queued = false;
    if (lost) return;
    const dt = Math.min(0.1, last ? (at - last) / 1000 : 0.016);
    if (last) adapt((at - last) / 1000);
    last = at;
    resize();
    draw(dt);
    if (!still) request();
  }
  function request() {
    if (!queued && !lost) { queued = true; requestAnimationFrame(frame); }
  }
  const changed = () => { if (still) request(); };

  canvas.addEventListener("webglcontextlost", event => { event.preventDefault(); lost = true; });
  canvas.addEventListener("webglcontextrestored", () => { lost = false; last = 0; setup(); request(); });
  document.addEventListener("visibilitychange", () => { last = 0; slow = 0; seen = 60; trial = trial && Object.assign(trial, { times: [] }); });
  addEventListener("resize", changed);

  try { setup(); } catch (error) { console.error(error); return silent; }
  request();

  const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255);
  const choose = ({ id, a, b }) => {
    state.weightsTo.fill(0);
    state.weightsTo[ORDER.indexOf(id)] = 1;
    state.aTo = rgb(a);
    state.bTo = rgb(b);
  };
  return {
    ok: true,
    get speed() { return { quality, share, points: Math.floor(total * share), time: state.time }; },
    take(drug) { choose(drug); state.wave = -0.3; state.waving = true; changed(); },
    preview(drug, dose) { if (drug) choose(drug); state.doseTo = dose; changed(); },
    sober() { state.doseTo = 0; state.mapTo.fill(0); changed(); },
    dose(value) { state.doseTo = value; changed(); },
    light(values) { values ? state.mapTo.set(values) : state.mapTo.fill(0); changed(); },
    place(x, y, s) {
      Object.assign(state, { xTo: x, yTo: y, sTo: s }, state.placed ? {} : { x, y, s, placed: true });
      changed();
    },
    point(x, y) { state.pxTo = x; state.pyTo = y; },
    front(layer) { state.waving = false; state.wave = layer === null ? 2 : layer / (LAYERS - 1); changed(); }, // the layer that is being computed
    chart(rect) { // a rectangle on the page, or null for the brain
      state.flatTo = rect ? 1 : 0;
      if (rect) {
        const view = canvas.getBoundingClientRect(), W = view.width, H = view.height; // on a phone the canvas is taller than the window
        state.box = [(rect.left - view.left) / W * 2 - 1, 1 - (rect.bottom - view.top) / H * 2, rect.width / W * 2, rect.height / H * 2];
        state.cell = Math.min(rect.width / 36 * 1.05, rect.height / 33.8 * 1.15);
      }
      changed();
    },
  };
}
