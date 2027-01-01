export const neurons = 12288, heads = 32
const clamp = x => Math.max(0, Math.min(1, x))
export function smooth(a, b, x) {
  const t = clamp((x - a) / (b - a))
  return t*t*(3 - 2*t)
}

export function model(data) {
  const {nodes, layers, tests} = data
  const byId = new Map(nodes.map(n => [n.id, n]))
  const source = nodes.find(n => n.role === 'source')
  const first = nodes.filter(n => n.role === 'trunk')
  const later = nodes.length - first.length - 1
  const edges = []
  // Layers run in order, with heads before neurons inside a layer.
  // Observed reactions seed the trace independently of the five untested links.
  for (const n of nodes) {
    n.out = []
    n.when = n.layer + (n.kind === 'head' ? 0 : .32)
    n.reached = n.role !== 'later'
    n.weight = 0
  }
  for (const link of data.links.slice().sort((a,b) => byId.get(a.to).when - byId.get(b.to).when)) {
    const a = byId.get(link.from), b = byId.get(link.to)
    if (!a.reached || b.unusable) continue
    const weight = link.tested ? clamp(link.needed) : 0
    if (link.tested) b.reached = true
    a.weight = Math.max(a.weight, weight)
    b.weight = Math.max(b.weight, weight)
    const edge = {a, b, weight, tested:link.tested, needed:link.needed}
    a.out.push(edge)
    edges.push(edge)
  }
  source.weight = tests.neuron.french / 100
  for (const n of nodes) {
    n.out.sort((x,y) => x.tested ? y.needed - x.needed : y.b.out.length - x.b.out.length)
    const words = n.words.map(w => w.trim()).filter(w => /\p{L}/u.test(w) && !w.startsWith('<|'))
    const word = words.find(w => /[a-z]{2}/i.test(w)) || words[0]
    n.name = n.kind === 'head' ? 'Head ' + n.index : word || (n.words.length ? 'Punctuation' : 'Neuron ' + n.index)
    n.other = [...new Set(words)].filter(w => w.toLowerCase() !== word.toLowerCase()).slice(0,2)
    n.label = (n.kind === 'head' ? 'Attention head ' : 'Neuron ') + n.index + ' in layer ' + (n.layer+1)
  }
  // Order each ring with the traced parts facing the viewer. The source
  // retains its own index. Other traced neurons get nearby slots in their
  // respective layers. The angle around a ring has no measured meaning.
  const active = nodes.filter(n => n.reached)
  for (let layer=0; layer<layers; layer++) {
    const row = active.filter(n => n.layer === layer)
    const squares = row.filter(n => n.kind === 'head')
    const dots = row.filter(n => n.kind === 'neuron')
    if (row.some(n => n.role === 'trunk')) {
      const hub = dots.reduce((a,b) => a.out.length>b.out.length ? a : b)
      dots.splice(dots.indexOf(hub),1)
      dots.splice(1,0,hub)
    }
    const start = Math.round(-row.length/2 + .65 + .85*Math.sin(layer*1.7))
    squares.forEach((n,i) => n.slot = (start+i+heads)%heads)
    dots.forEach((n,i) => {
      const pos = n === source ? n.index : (start+squares.length+i)*neurons/heads + 96
      n.slot = (pos+neurons)%neurons
    })
    for (const n of row) n.xyz = position(layer, n.slot, n.kind === 'head', layers, source)
  }
  const last = Math.max(...active.map(n => n.when))
  return {...data, active, sourceNode:source, first, later, edges, last}
}

// Same position formula as the WebGL setup pass. Every 96th point is
// exactly on the band spine, including every labelled neuron.
export function position(layer, slot, head, layers, source) {
  if (!head && layer === source.layer) slot = (slot+neurons-source.index)%neurons
  const t = layer/(layers-1), a = (slot+(head ? .11 : 0))*Math.PI*2/(head ? heads : neurons)
  const k = layer*neurons+slot+1
  const noise = head || slot%96 === 0 ? 0 : 1
  const u = (k*2377%8191)/8191 - .5
  const v = (k*3251%7919)/7919 - .5
  const fuzz = noise * (.024+.245*Math.pow(Math.abs(2*u),7))
  const r = .81 + .126*Math.cos(6.28*t+.45) + .105*Math.sin(a*2+t*7) + fuzz*v
  const x = r*Math.sin(a) + .112*Math.sin(t*6.28-.6)
  const z = r*Math.cos(a)
  const y = (.5-t)*1.59 + .21*z + .075*Math.sin(2*a-5*t) + .042*Math.sin(3*a+7*t) + fuzz*u*.53
  return [x - .135*y, y + .135*x, z]
}

export function camera(w,h,phone,graph,time) {
  const fly = smooth(0, 1.94, time)
  const rise = smooth(2.55, 7.6, time)
  const zoom = Math.exp(2.12*(fly - smooth(2.18, 3.53, time)*.79 - smooth(3.8,7.5,time)*.21))
  const ignition = smooth(1.74, 2.22, time)
  const front = graph.sourceNode.when + (graph.last-graph.sourceNode.when)*rise
  const size = phone ? Math.min(.429*w,.213*h) : Math.min(.27*w,.378*h)
  const cx = w*(phone ? .5 : .698), cy = h*(phone ? .657 : .458)
  const scale = Math.min(w*(phone ? .69 : .49),h*.95)
  const dy = h*.50/(graph.last - graph.sourceNode.when)
  const base = h*(.505 - .20*smooth(2.48,7.5,time))
  const shift = graph.sourceNode.xyz[0]*(1-smooth(2.5,4.9,time))
  const project = (p,layer) => {
    const perspective = size/(1-.115*p[2])
    const X = cx+p[0]*perspective, Y = cy+p[1]*perspective
    const x = .5*w + (p[0]-shift)*scale*zoom
    const y = base + (front-layer)*dy*zoom + (p[2]-graph.sourceNode.xyz[2])*dy*zoom*.72
    return [X+(x-X)*fly,Y+(y-Y)*fly]
  }
  return {cx,cy,size,scale,dy,base,shift,fly,rise,zoom,front,ignition,project}
}
