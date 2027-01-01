// Adapted from the lab loader. Follow tested links starting at the five
// observed reactions. The links to them from the source remain untested.
export function name(node) {
  const kind = node.kind === 'head' ? 'Attention head' : 'Neuron'
  return `${kind} ${node.index} in layer ${node.layer + 1}`
}

export function load(data) {
  const nodes = new Map(data.nodes.map(n => [n.id,n]))
  const reachable = new Set(data.nodes.filter(n => n.role !== 'later').map(n => n.id))
  // Set iteration includes newly reached recipients, even within a layer.
  for (const id of reachable) {
    for (const link of data.links) {
      if (link.tested && link.from === id && !nodes.get(link.to).unusable) reachable.add(link.to)
    }
  }
  const links = data.links.map(link => ({
    ...link,
    active: link.tested && reachable.has(link.from) && reachable.has(link.to),
    strength: link.tested ? Math.min(1, link.needed) : 0
  }))
  const question = data.tests.sober.examples[0].question
  const tests = {}
  for (const [key, test] of Object.entries(data.tests)) {
    const french = Math.round(test.answers * test.french / 100)
    const {text} = test.examples.find(example => example.question === question)
    tests[key] = {text, count: `${french} of ${test.answers} answers in French`}
  }
  const rows = [...new Set(data.nodes.map(n => n.layer))].sort((a,b) => a-b)
    .map(layer => data.nodes.filter(n => n.layer === layer))
  return {nodes, rows, links, reachable, tests, question, layers: data.layers,
    lens: data.lens.replace(';', ','), english: data.english,
    model: data.model.split('/').at(-1), source: data.source,
    later: data.nodes.filter(n => n.role === 'later').length,
    trunk: data.nodes.filter(n => n.role === 'trunk').length}
}
