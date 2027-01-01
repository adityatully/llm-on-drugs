import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {test} from 'node:test'
import {layout, load, name, neighbors, pathOrder} from './data.js'

const raw = JSON.parse(await readFile(new URL('french.json', import.meta.url), 'utf8'))
const graph = load(raw)

for (const look of 'abc') {
  // Check the requested viewports as well as the smaller plot that
  // remains after reserving space for the controls and answer.
  for (const [w, h, phone] of [
    [360, 740, true], [1440, 900, false],
    [328, 310, true], [778, 480, false], [425, 370, false]
  ]) {
    test(`${look} at ${w} × ${h} fits every part and connects the right endpoints`, () => {
      const {nodes, links, guides} = layout(graph, look, w, h, phone)
      const placed = new Map(nodes.map(n => [n.id, n]))
      assert.deepEqual(new Set(placed.keys()), new Set(raw.nodes.map(n => n.id)))
      assert.equal(nodes.length, raw.nodes.length)
      for (const [i, a] of nodes.entries()) {
        assert.ok(a.r > 0 && a.x >= a.r && a.x <= w - a.r &&
          a.y >= a.r && a.y <= h - a.r, a.id)
        for (const b of nodes.slice(i + 1)) {
          assert.ok(Math.hypot(a.x - b.x, a.y - b.y) >= a.r + b.r, a.id + ' and ' + b.id)
        }
      }
      assert.equal(links.length, raw.links.length)
      for (const [i, link] of links.entries()) {
        const a = placed.get(raw.links[i].from)
        const b = placed.get(raw.links[i].to)
        assert.ok(a && b)
        assert.doesNotMatch(link.d, /NaN|undefined|Infinity/)
        const coords = link.d.replace(/[MCQS]/g, ' ').trim().split(/\s+/).map(Number)
        assert.ok(coords.every(Number.isFinite))
        assert.ok(Math.hypot(coords[0] - a.x, coords[1] - a.y) < 1e-6)
        assert.ok(Math.hypot(coords.at(-2) - b.x, coords.at(-1) - b.y) < 1e-6)
        assert.ok(link.width > 0)
        if (link.tested) {
          assert.equal(link.strength, Math.min(1, raw.links[i].needed))
          assert.equal(link.needed, raw.links[i].needed)
        }
        if (a.layer === b.layer) continue
        if (look === 'a') assert.ok(a.y > b.y)
        if (look === 'b') assert.ok(a.distance < b.distance)
        if (look === 'c') assert.ok(phone ? a.y < b.y : a.x < b.x)
      }
      const measured = links.filter(link => link.tested).sort((a,b) => a.needed - b.needed)
      for (const [i, link] of measured.entries()) {
        if (i) assert.ok(link.width >= measured[i-1].width)
        if (link.needed >= 1) assert.equal(link.width, measured.at(-1).width)
      }
      for (const {label} of guides) {
        if (label) assert.ok(nodes.some(node => node.layer + 1 === label))
      }
    })
  }
}

test('the source and first reactions seed only reachable, tested paths', () => {
  const {times, links, nodes} = graph
  assert.equal(Math.max(...times.values()), 1)
  assert.deepEqual(pathOrder([...raw.nodes].reverse(), raw.links), times)
  for (const node of nodes.values()) {
    const {incoming, outgoing} = neighbors(links, node.id)
    assert.ok(outgoing.every(link => link.from === node.id))
    assert.ok(incoming.every(link => link.to === node.id))
    assert.ok(name(node).endsWith('in layer ' + (node.layer + 1)))
    if (node.role === 'source') assert.equal(times.get(node.id), 0)
    else if (node.role === 'trunk') {
      assert.ok(times.get(node.id) > 0)
      assert.ok(incoming.some(link => nodes.get(link.from).role === 'source'))
    } else {
      const reachable = !node.unusable && incoming.some(l => l.tested && times.has(l.from))
      assert.equal(times.has(node.id), reachable, node.id)
    }
  }
  for (const link of links) {
    assert.equal(link.active, link.tested && times.has(link.from) && times.has(link.to))
    if (link.active) assert.ok(times.get(link.from) < times.get(link.to), link.to)
  }
})

test('the question, excerpts, intervention sizes and counts come from the experiment', () => {
  assert.equal(graph.question, raw.tests.sober.examples[0].question)
  for (const [key, original] of Object.entries(raw.tests)) {
    const shown = graph.tests[key]
    assert.equal(shown.text, original.examples.find(e => e.question === graph.question).text)
    assert.equal(shown.french, Math.round(original.french / 100 * original.answers))
    assert.equal(shown.count, `${shown.french} of ${original.answers} answers in French`)
  }
  assert.equal(graph.later, raw.nodes.filter(n => n.role === 'later').length)
  assert.equal(graph.trunk, raw.nodes.filter(n => n.role === 'trunk').length)
  const changed = structuredClone(raw)
  changed.tests.held.answers = 7
  changed.tests.held.french = 42.9
  assert.equal(load(changed).tests.held.count, '3 of 7 answers in French')
})

test('held: the first parts stay lit, none of the held parts does', () => {
  for (const node of raw.nodes) {
    const lit = graph.times.get(node.id) <= graph.first
    assert.equal(lit, node.role !== 'later', node.id)
  }
})
