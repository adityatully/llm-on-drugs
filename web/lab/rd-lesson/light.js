import {renderer} from './shaders.js'

const clamp = x => Math.max(0, Math.min(1, x))
const ease = t => t*t*(3-2*t)

// Split the long English replies at the most balanced space on phones.
function linesOf(text, narrow, ctx) {
  if (!narrow || text.length < 23) return [text]
  return [...text.matchAll(/ /g)].map(m => [text.slice(0,m.index),text.slice(m.index+1)])
    .sort((a,b) => widest(a,ctx)-widest(b,ctx))[0]
}
const widest = (lines,ctx) => Math.max(...lines.map(s => ctx.measureText(s).width))

function sample(el, text, i, {width,height,narrow}) {
  const mask = document.createElement('canvas')
  const ctx = mask.getContext('2d',{willReadFrequently:true})
  const font = getComputedStyle(el).fontFamily
  function type(size) {
    ctx.font = '600 ' + size + 'px ' + font
    ctx.letterSpacing = (-.043*size) + 'px'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
  }
  type(100)
  const lines = linesOf(text,narrow,ctx)
  const size = Math.floor(Math.min((narrow ? .89 : .83)*width*100/widest(lines,ctx),
    height*(i === 1 ? .12 : .09),width*(i === 1 ? .16 : .103)))
  const cy = [narrow ? .69 : .705,.713,.632,.632][i]
  el.textContent = lines.join('\n')
  el.style.fontSize = size + 'px'
  el.style.top = cy*100 + '%'
  el.style.transform = 'translate(-50%,-50%)'
  const h = Math.ceil(size*1.08*lines.length+10)
  mask.width = width
  mask.height = h
  type(size)
  const metrics = ctx.measureText('Hg')
  // Match the line-box baseline (canvas middle uses the em square).
  const yOffset = ((metrics.fontBoundingBoxAscent || 0)-(metrics.fontBoundingBoxDescent || 0))/2
  lines.forEach((line,j) => ctx.fillText(line,width/2,h/2 + (j-(lines.length-1)/2)*size*1.08+yOffset))
  const alpha = ctx.getImageData(0,0,width,h).data
  const pixels = []
  for (let k=3;k<alpha.length;k+=4) if (alpha[k]>96) pixels.push(k>>2)
  return (r,jitter) => {
    const p = pixels[Math.floor(r*pixels.length)]
    return [(p%width+jitter)/width, cy+(Math.floor(p/width)+.5-h/2)/height]
  }
}

export function geometry(width,height,dpr,layers,route,ink,answers) {
  const narrow = width <= 760
  const phone = narrow || (height <= 640 && matchMedia('(pointer: coarse)').matches)
  const count = phone ? 12000 : 78000
  const vertices = new Float32Array(count*20)
  const anchors = narrow ? [[.24,.36],[.76,.55],[.24,.74]] : [[.15,.59],[.5,.425],[.85,.59]]
  const [a,b,c] = route.parts
  const midLayer = (b.layer-a.layer)/(c.layer-a.layer)
  const samples = ink.map((el,i) => sample(el,answers[i],i,{width,height,narrow}))
  // Fixed seed keeps the same particles when the font swaps or the stage resizes.
  let state = 0x8eed
  function rand() {
    state = (Math.imul(1664525,state)+1013904223)>>>0
    return state/4294967296
  }
  for (let k=0;k<count;k++) {
    const i = k*20
    const phase = rand(), r = rand(), z = (rand()+rand()+rand()-1.5)*2, q = rand()
    const depth = (k%layers)/(layers-1)
    const x = rand()
    const y = .39 + .415*depth + Math.pow(x-.5,2)*(.43-.89*depth) +
      .022*Math.sin(7*x+3*depth) + z*(.001+.0015*depth)
    const inkPoint = rand() < 1/3
    vertices.set([phase,r,z,q,x,y,depth,+inkPoint],i)
    if (inkPoint) samples.forEach((get,j) => vertices.set(get(rand(),rand()),i+8+j*2))
    const segment = phase < .5 ? 0 : 1
    vertices.set(anchors[segment],i+16)
    vertices.set(anchors[segment+1],i+18)
  }
  return {width,height,dpr,vertices,narrow,shares:route.shares,anchors,midLayer}
}

// A still exposure of the same geometry for machines without WebGL.
function still(ctx, scene, stage, held) {
  const {width:w,height:h,dpr,vertices:v,narrow,shares,midLayer} = scene
  const field = stage === 1 || stage === 2
  const path = stage === 4
  const warm = stage === 3 || stage === 5 && !held
  ctx.setTransform(dpr,0,0,dpr,0,0)
  ctx.clearRect(0,0,w,h)
  ctx.globalCompositeOperation = 'lighter'
  const sprites = Array.from({length:32},(_,i) => {
    const t = i/31
    const rgb = path ? [255,100+102*t,160-54*t] : warm ? [255,42+130*t,110-55*t] :
      [92-50*t,54+165*t,255]
    const spot = document.createElement('canvas')
    spot.width = spot.height = 48
    const g = spot.getContext('2d')
    const gradient = g.createRadialGradient(24,24,0,24,24,24)
    for (const [at,alpha] of [[0,1],[.24,.78],[.55,.23],[1,0]]) {
      gradient.addColorStop(at,'rgba('+rgb.join(',')+','+alpha+')')
    }
    g.fillStyle = gradient
    g.fillRect(0,0,48,48)
    return spot
  })
  for (let i=0;i<v.length;i+=20) {
    const u = v[i], r = v[i+1], z = v[i+2], q = v[i+3]
    let x=u, y, t=u, size=1.63+q*1.32+1.95*((23*r)%1)**12, alpha=.18+.45*((r*17)%1)+.78*((23*r)%1)**12
    const silk = r*.08+.92*Math.floor(r*14)/13
    const ink = v[i+7] && stage !== 1 && !path
    if (ink) {
      const j = i+8+(stage===5 ? (held ? 6 : 4) : stage===3 ? 2 : 0)
      x=v[j]; y=v[j+1]; t=x
      if (q>.91) { x+=z*11/w; y+=(r-.5)*35/h }
      alpha=.52
    } else if (field) {
      x=v[i+4]; y=v[i+5]; t=v[i+6]
      if (stage===2) {
        const p=.92*Math.exp(-6*Math.hypot(x-.5,(y-.5)*.53))
        x-=(x-.5)*p
        y-=(y-.5)*p+.102*(1-p/.92)
      }
      size=1.4+1.34*q
      alpha=(.19+.43*q)*(.85+.15*t)
    } else if (path) {
      const second = +(u>=.5)
      if ((q*9)%1>shares[second] || r>.27) continue
      const f = (2*u)%1
      const spread = Math.sin(f*Math.PI)*(.052*(Math.floor(r*52)/13-.5)+z*(.002+.012*q*q))
      x=v[i+16]+(v[i+18]-v[i+16])*(narrow?ease(f):f)+(narrow?spread*1.65:0)
      y=v[i+17]+(v[i+19]-v[i+17])*(narrow?f:ease(f))+(narrow?0:spread)
      t=second ? midLayer+(1-midLayer)*f : midLayer*f
      size=1.92+2*((q*19)%1)
      alpha=.12+.48*((r*17)%1)
    } else {
      const wavelet=Math.sin(11*u-6*silk)
      const sheet=.074*Math.sin(5.85*u+silk*4.3)+.018*wavelet
      const core=.017*Math.sin(11*u)+.014*wavelet
      y=.517+.066*Math.sin(u*6.65-1.2)+(r<.55?core:sheet)+z*(.0015+.012*q*q+(q>=.91 ? .053 : 0))
      if (narrow) y=.516+(y-.517)*.71
      if (stage===5) y=.507+(y-.517)*.42
      if (q>=.91) alpha*=.32
    }
    if (narrow) size*=1.16
    const spot=sprites[Math.round(clamp(t)*31)]
    ctx.globalAlpha=Math.min(1,alpha)
    ctx.drawImage(spot,x*w-size/2,y*h-size/2,size,size)
    if (!field && !ink && i%140===0) {
      ctx.globalAlpha=alpha*.101
      ctx.drawImage(spot,x*w-size*4.5,y*h-size*4.5,size*9,size*9)
    }
  }
}

export function picture(canvas,container,answers,route,targets,layers) {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)')
  let gl
  try { gl = renderer(canvas) }
  catch (err) {
    console.error(err)
    const replacement = canvas.cloneNode()
    canvas.replaceWith(replacement)
    canvas = replacement
  }
  const ctx = !gl && canvas.getContext('2d')
  const ink = answers.map((_,i) => {
    const el = document.createElement('div')
    el.lang = i === 1 || i === 2 ? 'fr' : 'en'
    container.append(el)
    return el
  })
  const orb = document.querySelector('#orb')
  const words = document.querySelector('#words')
  const sourceBox = document.querySelector('#source')
  const outcome = document.querySelector('#outcome')
  let scene, time=0, last, frame, stage=-1, from=-1, page=0, start=0, duration=1.65
  let held=0, switchFrom=0, choice=0, switched=0
  let lastStage, lastHold
  function build() {
    const w = canvas.clientWidth, h = canvas.clientHeight
    const dpr = Math.min(2,devicePixelRatio)
    canvas.width = Math.round(w*dpr)
    canvas.height = Math.round(h*dpr)
    scene = geometry(w,h,dpr,layers,route,ink,answers)
    scene.anchors.forEach(([x,y],i) => {
      targets[i].style.left = x*100+'%'
      targets[i].style.top = y*100+'%'
    })
    gl?.build(scene)
    request()
  }
  function request() {
    if (!frame && !document.hidden) frame=requestAnimationFrame(draw)
  }
  function draw(now) {
    frame=0
    time+=last == null ? 0 : Math.min(.08,(now-last)/1000)
    last=now
    const stillFrame = !gl || reduce.matches
    stage=stillFrame ? page : from+(page-from)*ease(clamp((time-start)/duration))
    held=stillFrame ? choice : switchFrom+(choice-switchFrom)*ease(clamp((time-switched)/1.6))
    if (gl) gl.draw(stillFrame ? 0 : time,stage,held)
    else still(ctx,scene,page,held)
    if (!stillFrame) request()
    if (lastStage === stage && lastHold === held) return
    lastStage=stage
    lastHold=held
    const source = clamp(1-Math.abs(stage-2))
    const routeReveal = clamp(1-Math.abs(stage-4))
    orb.style.transform='scale('+source**2+')'
    words.style.transform='scale('+source+')'
    sourceBox.style.opacity=source
    words.style.opacity=source**3
    for (const target of targets) target.style.opacity=routeReveal**2
    const opacity = [
      clamp(1+stage*3)*clamp(1-stage*4)+clamp(1-Math.abs(stage-2)*3),
      clamp(1-Math.abs(stage-3)*4),
      clamp(1-held*4)*clamp(1-Math.abs(stage-5)*4),
      clamp(1-(1-held)*4)*clamp(1-Math.abs(stage-5)*4)
    ]
    ink.forEach((el,i) => el.style.opacity=.72*opacity[i])
    outcome.style.setProperty('--visibility',clamp(1-Math.abs(choice-held)*3))
  }
  build()
  new ResizeObserver(() => {
    if (scene.width !== canvas.clientWidth || scene.height !== canvas.clientHeight) build()
  }).observe(canvas)
  if (document.fonts.status === 'loading') document.fonts.ready.then(build)
  reduce.addEventListener('change', () => {
    from=page
    switchFrom=choice
    request()
  })
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      cancelAnimationFrame(frame)
      frame=0
      last=null
    } else request()
  })
  return {
    animated: () => !!gl && !reduce.matches,
    move(i,value) {
      if (page!==i) {
        start=time
        from=stage
        duration=(i===3 && page===2 ? 2.65 : 1.28)*Math.min(1.65,Math.sqrt(Math.abs(i-from))+.01)
        page=i
      }
      if (choice!==+value) {
        switchFrom=held
        switched=time
        choice=+value
      }
      request()
    }
  }
}
