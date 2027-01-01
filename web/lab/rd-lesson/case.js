// Compare like-length routes with the same kinds of parts. This is a ranking,
// not a measurement of the combined effect of cutting a whole route.
export function strongest(data) {
  const nodes = new Map(data.nodes.map(n => [n.id, n]))
  const links = data.links.filter(e => e.tested && e.needed > 0 &&
    !nodes.get(e.from).unusable && !nodes.get(e.to).unusable)
  const choices = []
  for (const a of links) {
    const start = nodes.get(a.from)
    const middle = nodes.get(a.to)
    if (start.role !== 'trunk' || start.kind !== 'neuron' || middle.kind !== 'head') continue
    for (const b of links) {
      const end = nodes.get(b.to)
      if (b.from !== middle.id || end.kind !== 'neuron') continue
      const shares = [a, b].map(e => Math.min(1, e.needed))
      choices.push({parts: [start, middle, end], links: [a, b], shares, score: shares[0] * shares[1]})
    }
  }
  return choices.sort((a,b) => b.score - a.score)[0]
}

export function read(data) {
  const {tests, nodes} = data
  const question = tests.sober.examples[0].question
  const count = key => {
    const test = tests[key]
    return Math.round(test.answers * test.french / 100) + ' of ' + test.answers
  }
  const answers = ['sober', 'neuron', 'held_random', 'held'].map(key =>
    tests[key].examples.find(e => e.question === question).text.replaceAll('**', '').match(/^.*?[.!?]/u)[0])
  return {
    answers, count, question, route: strongest(data),
    source: nodes.find(n => n.role === 'source'),
    first: nodes.filter(n => n.role === 'trunk').length,
    later: nodes.filter(n => n.role === 'later').length
  }
}

export const name = n => (n.kind === 'head' ? 'Attention head ' : 'Neuron ') + n.index
export const layer = n => 'Layer ' + (n.layer + 1)
export const label = n => n.words.find(w => /[a-z]{2}/i.test(w))?.trim() || name(n)
