// Paths are sampled once per layout. Time advances in the vertex shader.
// u runs downstream, v across the current. On phones the river runs down.
export const samples = 128
export const mix = (a, b, t) => a + (b - a) * t
const clamp = t => Math.min(1, Math.max(0, t))
export function smooth(a, b, x) {
  const t = clamp((x - a) / (b - a))
  return t * t * (3 - 2 * t)
}
const {sin, cos, PI} = Math
export const source = .234
export const first = .345

// Cross-stream positions in the order of the recording within each layer.
// The busiest first reaction sits in the middle of the fan.
const banks = [
  [0], [.85, -.43, -.86, .43, 0], [-.56,-.22,.14,-.92,.51,.88],
  [.71,-.81], [-.45], [.83,.13], [-.29,-.89],
  [-.48,.02,.52,1], [-.82,-.31,.14,.59,1.04],
  [-.55,.87,.36,-.1], [-.84,-.28,.98,.57,-.57,.01,.29,-1.13],
  [.29,-.54,.92], [-.19,.54], [.09,.87], [.49],
  [-.83], [-.26,.87], [-.69,.65,.04], [-.52,.38], [.52,0,-.52]
]

export function build(graph, width, height, mouths, phone) {
  const length = phone ? height : width
  const breadth = phone ? width : height
  const start = mouths[0][0]
  const span = length * (phone ? .84 : .768) - start
  const scale = Math.min(1.4, span / (phone ? 303 : 850), breadth / (phone ? 390 : 470))
  const xy = (u, v) => phone ? [v, u] : [u, v]
  const along = u => start + span * u
  const end = phone ? [.68, .32] : [.62, .285]
  function bed(u, french) {
    const bend = sin((u - .08) * 6.7)
    const base = .5 - .136 * bend + .032 * sin(13 * u)
    const branch = french ? .05 * smooth(.3, .51, u) : 0
    return breadth * mix(base + branch, end[+french], smooth(.49, .98, u))
  }
  const radius = u => breadth * (phone ? .212 : .228) * (1 - .56 * smooth(.68,1,u))
  const rows = graph.rows
  const parts = []
  rows.forEach((row, i) => {
    const u = i ? mix(first, .949, (i - 1) / (rows.length - 2)) : source
    row.forEach((node,j) => {
      const edges = graph.links.filter(l => l.from === node.id || l.to === node.id)
      const weight = Math.max(0, ...edges.map(e => e.strength))
      const size = (i === 0 ? 30 : 9 + 14 * weight) * scale * (phone ? .57 : .93)
      // Stagger tight neighbouring columns across the current on small screens.
      const center = bed(u,true)
      let offset = radius(u) * banks[i][j]
      if (phone) {
        for (let k=0; k<120; k++) {
          const candidate = offset + Math.ceil(k/2)*(k%2 ? 1 : -1)
          const v = center + candidate
          if (v>16 && v<width-16 && parts.every(n =>
            Math.hypot(n.x-v,n.y-along(u)) > (n.size+size)/2+4)) {
            offset=candidate
            break
          }
        }
      }
      const [x,y] = xy(along(u), center+offset)
      parts.push({...node, x,y,u,offset,weight,size, key: parts.length + 1})
    })
  })
  const byId = new Map(parts.map(n => [n.id,n]))
  let seed = 9349
  const rand = () => (seed = Math.imul(16807,seed) >>> 0) / 4294967296
  const bell = () => rand() + rand() + rand() - 1.5
  const paths = [], points = []
  function path(fn) {
    const row = paths.length / ((samples+1)*4)
    for (let j=0; j<=samples; j++) paths.push(...fn(j / samples))
    return row
  }
  function point(row, kind, t, speed, drift, spread, size, alpha, a=0, b=0) {
    points.push(t,speed,drift,spread, row,kind,size,alpha, a,b)
  }

  // Strands of the language ribbon. Related strands share a crest but
  // converge at different rates, leaving dark seams between the folds.
  function ribbon(french, count) {
    const lanes = mouths.length * 8
    for (let i=0; i<lanes; i++) {
      const [inlet, v] = mouths[Math.floor(i / 8)]
      const bank = (i + .5) / lanes * 2 - 1
      const core = i%4 === 0
      const phase = rand() * 6.28
      const drift = bell()
      const row = path(t => {
        const u = french ? mix(first,1,t) : t
        const gather = smooth(0,.32,u)
        const wave = sin(10*u + 4*bank + .45) + .28 * cos(18*u - 5*bank)
        const fold = bank * (.66 + .21*sin(11*u + bank)) + wave * .32
        const detail = .068 * sin(17*u + phase) + drift*.065
        const width = breadth * (phone ? .22 : .245) * (.74 + .26*sin(12*u+1))
        const taper = 1 - .87*smooth(.71,1,u)
        const spine = .18*sin(12*u) + .16*bank + detail*.65
        const center = bed(u,french) + width*taper*(core ? spine : fold + detail)
        return [...xy(mix(inlet,start,gather) + span*u,
          mix(v,center,gather)), u, mix(.24,taper,gather)]
      })
      for (let j=0; j<count/lanes; j++) {
        const r = rand()
        const halo = r < (phone ? .08 : .052)
        const spray = r > .77
        const width = spray ? (phone ? 25 : 58) : core ? 4 : 8
        const size = halo ? 17 + 39*rand() : 1.45 + 3.8*rand()**3 + (rand()>.985 ? 4 : 0)
        const alpha = halo ? .035 + rand()*.058 : (.17 + rand()**2*.76)*(spray ? .57 : 1)
        point(row, +french, rand(), (.045 + rand()*.058)/(french ? .66 : 1),
          bell() * (spray ? 11 : 2), bell()*width*scale, size * (phone ? 1.24 : 1.06), alpha * (phone ? 1.46 : 1))
      }
    }
  }
  ribbon(false, phone ? 4920 : 49500)
  ribbon(true, phone ? 2000 : 17600)

  // Clouds of resting layer neurons, with a quiet gap at the waterline.
  const layerU = new Map(parts.map(n=>[n.layer,n.u]))
  for (let layer=0; layer<graph.layers; layer++) {
    let u=layerU.get(layer)
    if (layer<parts[0].layer) u=source*layer/parts[0].layer
    if (u===undefined) {
      const left=rows.findLast(row=>row[0].layer<layer)[0].layer
      const right=rows.find(row=>row[0].layer>layer)[0].layer
      u=mix(layerU.get(left),layerU.get(right),(layer-left)/(right-left))
    }
    const row = path(t => {
      const d = 2*t-1
      return [...xy(along(u) + span*.033*d*d, bed(u,false)+d*breadth*.61), u,1]
    })
    for (let j=0; j<(phone ? 31 : 290); j++) {
      const t = rand()
      const fade = sin(PI*t) * smooth(.045,.21,Math.abs(t-.5))
      point(row, 2, t, 0, bell()*7*scale, 0, 1.2+rand()*1.6, fade*(.09+rand()*.22))
    }
  }

  // A single radial pulse marks the intervention itself. It never
  // travels along the untested fan. Budget it before allocating links.
  const pulse = path(t=>[parts[0].x,parts[0].y,source,1])
  for (let i=0; i<(phone ? 240 : 2600); i++) {
    const angle = rand()*2*PI
    const distance = (phone ? 52 : 119) * scale * rand()**.7
    point(pulse,6,rand(),0,cos(angle)*distance,sin(angle)*distance,
      rand()<.05 ? 22 : 1.5+3*rand(),.28+.68*rand(),parts[0].key,0)
  }

  // Keep the five untested connections motionless and separate from
  // the tested paths. A measured cut sets particles per unit length.
  const lengths = graph.links.map(link=>{
    const a = byId.get(link.from), b = byId.get(link.to)
    return Math.hypot(a.x-b.x, a.y-b.y)
  })
  const total = graph.links.reduce((sum,l,i)=>sum+lengths[i]*l.strength,0)
  const dots = graph.links.reduce((sum,l,i)=>sum+(l.tested ? 0 : Math.ceil(lengths[i]/6)),0)
  const density = phone ? (12000-points.length/10-dots-graph.links.length)/total : 4.15
  for (const [index,link] of graph.links.entries()) {
    const a = byId.get(link.from), b = byId.get(link.to)
    const distance = lengths[index]
    const row = path(t => {
      const u = mix(a.u,b.u,t)
      const bend = a.u === b.u ? sin(t*PI)*span*.021 : 0
      const offset = mix(a.offset,b.offset,smooth(0,1,t))
      return [...xy(along(u)+bend, bed(u,true)+offset),u,.32+.68*sin(PI*t)]
    })
    if (!link.tested) {
      const count = Math.ceil(distance / (phone ? 6 : 9))
      for (let i=1;i<count;i++) point(row,3,i/count,0,0,0,phone ? 3 : 4,.88,a.key,b.key)
      continue
    }
    const count = Math.ceil(distance * link.strength * density)
    for (let i=0; i<count; i++) {
      const halo = rand()<.06
      point(row, link.active ? 4 : 5,rand(), link.active ? (42 + rand()*42)*scale/Math.max(35,distance) : 0,
        bell()*2, bell()*9*scale, halo ? 19 : 1.6+rand()**2*3,
        halo ? .05 : .37+rand()*.56, a.key,b.key)
    }
  }
  return {width,height,phone,parts,paths:new Float32Array(paths),points:new Float32Array(points),
    answer: end.map(v=>xy(along(1)+length*.007,breadth*v)),
    label:phone ? [width*.82,along(source)-7] : [along((source+first)/2),bed(first,true)+radius(first)*1.15]}
}
