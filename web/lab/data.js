import {rising} from './look_a.js'
import {orbit} from './look_b.js'
import {flow} from './look_c.js'

export function name(node) {
  return `${node.kind === 'head' ? 'Attention head' : 'Neuron'} ${node.index} in layer ${node.layer + 1}`
}

export function neighbors(links, id) {
  return {
    incoming: links.filter(link => link.to === id),
    outgoing: links.filter(link => link.from === id)
  }
}

// A layer can contain both the sending head and the receiving neuron.
// Resolve dependencies within each layer before moving to the next.
export function pathOrder(nodes, links) {
  const times = new Map()
  const layers = [...new Set(nodes.map(n => n.layer))].sort((a, b) => a - b)
  for (const [i, layer] of layers.entries()) {
    const pending = new Set(nodes.filter(n => n.layer === layer).map(n => n.id))
    while (pending.size) {
      const id = [...pending].find(id =>
        neighbors(links, id).incoming.every(link => !pending.has(link.from)))
      if (!id) throw Error('Cycle inside layer')
      pending.delete(id)
      const node = nodes.find(n => n.id === id)
      if (node.unusable) continue
      // The first five reactions were observed, but their individual
      // links from the source weren't tested. Never animate those links.
      const parents = neighbors(links, id).incoming
        .filter(link => link.tested && times.has(link.from))
      if (node.role !== 'later' || parents.length) {
        times.set(id, Math.max(i, ...parents.map(link => times.get(link.from) + .45)))
      }
    }
  }
  const end = Math.max(...times.values())
  return new Map([...times].map(([id, time]) => [id, time / end]))
}

export function load(data) {
  const nodes = new Map(data.nodes.map(n => [n.id, n]))
  const times = pathOrder(data.nodes, data.links)
  const links = data.links.map(link => {
    if (!nodes.has(link.from) || !nodes.has(link.to)) throw Error('Missing link endpoint')
    const active = link.tested && times.has(link.from) && times.has(link.to)
    return {...link, active, strength: link.tested ? Math.min(1, link.needed) : 0}
  })
  const question = data.tests.sober.examples[0].question
  const tests = {}
  for (const [key, test] of Object.entries(data.tests)) {
    const french = Math.round(test.answers * test.french / 100)
    const {text} = test.examples.find(example => example.question === question)
    tests[key] = {text, french, total: test.answers,
      count: `${french} of ${test.answers} answers in French`}
  }
  const rows = [...new Set(data.nodes.map(n => n.layer))].sort((a, b) => a - b)
    .map(layer => data.nodes.filter(n => n.layer === layer))
  const first = Math.max(...data.nodes.filter(n => n.role === 'trunk').map(n => times.get(n.id)))
  return {nodes, rows, links, times, first, tests, question,
    model: data.model.split('/').at(-1), source: data.source,
    later: data.nodes.filter(n => n.role === 'later').length,
    trunk: data.nodes.filter(n => n.role === 'trunk').length}
}

export function layout(graph, look, width, height, mobile = width < 600) {
  const {rows} = graph
  const radius = Math.min(7.6, Math.min(width, height) / (look === 'b' ? 86 : 70))
  const margin = radius * 3.25 + 6
  const stops = rows.map((_, i) => (i + Math.min(i, 2) * .85) / (rows.length - 1 + 1.7))
  const tick = i => i === 0 || i === rows.length - 1 || (i - 2) % 3 === 0
  const {nodes, guides, path} = {a: rising, b: orbit, c: flow}[look]({
    width, height, rows, stops, margin, tick, mobile
  })
  const placed = new Map(nodes.map(node => [node.id, {
    ...node, r: radius * (node.role === 'source' ? 1.93 : node.kind === 'head' ? 1.34 : 1)
  }]))
  const links = graph.links.map(link => ({
    ...link, d: path(placed.get(link.from), placed.get(link.to)),
    width: !link.tested ? 1 : look === 'c' ? radius * 1.45 * link.strength : .65 + 1.55 * link.strength
  }))
  return {nodes: [...placed.values()], links, guides}
}
