import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {test} from 'node:test'
import {layout, load, name, neighbors, pathOrder} from './data.js'
import {hub, navigate, sentence, share, startTrail, trailLayout, trailView, words} from './trail.js'

const raw = JSON.parse(await readFile(new URL('french.json', import.meta.url), 'utf8'))
const graph = load(raw)

for (const look of 'ac') {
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


const start = startTrail(graph)
const view = trail => trailView(graph, trail, 'neuron')
const go = (trail, action) => navigate(graph, trail, action)
const hubTrail = go(start, hub(graph).id)

test('turning up the source reveals the observed reactions and marks the busiest tested sender', () => {
  const sober = trailView(graph, start, 'sober')
  assert.equal(sober.lit, false)
  assert.equal(sober.branches.length, 0)
  const turned = view(start)
  assert.ok(turned.lit)
  assert.equal(turned.branches.length, graph.trunk)
  assert.ok(turned.branches.every(b => b.lit && !b.active && b.share === 'not tested'))
  assert.deepEqual(turned.branches.filter(b => b.hint).map(b => b.node.id), ['b11 n7347'])
  const changed = {...graph, links: graph.links.map(l =>
    l.from === 'b11 n7347' ? {...l, tested: false} : l)}
  assert.equal(hub(changed).id, 'b11 n3821')
})

function* pages(id, direction) {
  let trail = [{id, direction, offset: 0}]
  for (let offset = 0; offset <= graph.links.length; offset += 4) {
    const page = view(trail)
    assert.equal(page.offset, offset)
    yield page
    if (!page.more) return
    trail = go(trail, 'more')
  }
  assert.fail('pagination did not terminate')
}

test('every tested link appears once, strongest first, four at a time in either direction', () => {
  for (const node of graph.nodes.values()) {
    for (const direction of ['outgoing', 'incoming']) {
      if (node.role === 'source' && direction === 'outgoing') continue
      const expected = neighbors(graph.links, node.id)[direction].filter(l => l.tested)
        .sort((a, b) => b.needed - a.needed)
      const seen = []
      for (const page of pages(node.id, direction)) {
        assert.ok(page.branches.length <= 4)
        seen.push(...page.branches.map(b => b.link))
        assert.equal(page.more, expected.length - seen.length)
        for (const b of page.branches) {
          assert.equal(b.node.id, direction === 'incoming' ? b.link.from : b.link.to)
          assert.equal(b.active, b.link.active)
        }
        if (!page.branches.length) {
          assert.ok(page.next)
          assert.ok(view(go([{id: node.id, direction, offset: 0}], page.next)).branches.length)
        }
      }
      assert.deepEqual(seen, expected)
    }
  }
})

test('the trail restores the chosen page, direction and earlier stops', () => {
  const pageTwo = go(hubTrail, 'more')
  const child = go(pageTwo, view(pageTwo).branches[0].node.id)
  const reversed = go(child, 'incoming')
  assert.equal(view(reversed).offset, 0)
  assert.ok(view(reversed).branches.every(b => b.link.to === child.at(-1).id))
  assert.deepEqual(go(reversed, 'back'), pageTwo)
  const previous = go(reversed, view(reversed).branches[0].node.id)
  assert.deepEqual(go(previous, 'back'), reversed)
  assert.deepEqual(go(previous, 0), start)
  assert.deepEqual(go(go(pageTwo, 'incoming'), 'outgoing'), hubTrail)
  assert.deepEqual(go(start, 'back'), start)
})

test('endpoints offer a way back or a switch to the first reactions', () => {
  const end = go(hubTrail, 'b12 n11038')
  assert.equal(view(end).next, 'back')
  assert.deepEqual(go(end, view(end).next), hubTrail)
  const reverse = go(start, 'incoming')
  assert.deepEqual(go(reverse, view(reverse).next), start)
})

test('shares use plain words, respect direction and cap only the displayed value', () => {
  const link = graph.links.find(l => l.from === 'b11 n7347' && l.to === 'b24 head 27')
  assert.equal(share({tested: true, needed: .145}, false), 'needs 15% of its signal from here')
  assert.equal(share(link, false), 'needs 65% of its signal from here')
  assert.equal(share(link, true), 'needed for 65% of the signal')
  assert.equal(share({tested: true, needed: 1}, false), 'needs 100% of its signal from here')
  assert.equal(share(view(hubTrail).branches[0].link, false), 'needs all of it from here')
  assert.ok(view(hubTrail).branches[0].link.needed > 1)
})

test('sentences reflect zero, one, mixed and more than four outgoing links', () => {
  assert.equal(sentence(graph, 'b12 n11038'), 'In this trace nothing we measured goes further from here.')
  assert.equal(sentence(graph, 'b11 n10376'), 'Neuron 10376 in layer 12 feeds 1 neuron.')
  assert.equal(sentence(graph, 'b19 head 4'),
    'Attention head 4 in layer 20 gets all of its signal from neuron 7347 in layer 12 and passes it on to 4 neurons and 2 attention heads.')
  assert.equal(sentence(graph, 'b24 head 27'),
    'Attention head 27 in layer 25 gets most of its signal from neuron 7347 in layer 12 and passes it on to 5 neurons.')
})

test('held parts and untested links stay dark, random holding leaves the trail unchanged', () => {
  for (const trail of [start, hubTrail, go(hubTrail, 'b19 head 5')]) {
    assert.deepEqual(trailView(graph, trail, 'held_random'), view(trail))
    const held = trailView(graph, trail, 'held')
    assert.equal(held.lit, held.current.role !== 'later')
    for (const item of [...held.branches, ...held.history]) {
      assert.equal(item.lit, item.node.role !== 'later')
      assert.ok(!item.active)
    }
  }
})

// Estimate wrapped text using ems, allowing a full em for CJK characters.
function lines(text, width, size) {
  if (!text) return 0
  let rows = 1, used = 0
  for (const token of text.split(' ')) {
    const length = [...token].reduce((n, c) => n + size * (c.charCodeAt(0) > 255 ? 1 : .55), 0)
    assert.ok(length <= width, token)
    if (used + length > width) { rows++; used = 0 }
    used += length + size * .28
  }
  return rows
}

for (const [viewport, height, width] of [[360, 740, 328], [1440, 900, 777]]) {
  test(`trail label and touch boxes at ${viewport} × ${height}, every part and both directions`, () => {
    for (const node of graph.nodes.values()) {
      for (const direction of ['incoming', 'outgoing']) {
        for (const page of pages(node.id, direction)) {
          const history = Array(7).fill({node})
          const scene = trailLayout({...page, history}, width)
          const {compact, current, controls, choices, crumbs} = scene
          const boxes = [current, controls, ...choices, ...crumbs]
          for (const [i, a] of boxes.entries()) {
            assert.ok(a.w >= 44 && a.h >= 44 && a.x >= 0 && a.y >= 0)
            assert.ok(a.x + a.w <= width + .01 && a.y + a.h <= scene.height)
            for (const b of boxes.slice(i + 1)) {
              assert.ok(a.x + a.w <= b.x + .01 || b.x + b.w <= a.x + .01 ||
                a.y + a.h <= b.y || b.y + b.h <= a.y, node.id)
            }
          }
          const caption = n => name(n).replace(' in layer', ', layer')
          const available = current.w - (compact ? 70 : 0)
          const title = lines(caption(node), available, compact ? 17 : 19)
          const hints = lines(words(node), available, compact ? 13 : 15)
          assert.ok(title * 23 + hints * 20 + 3 <= current.h - (compact ? 0 : 63), node.id)
          for (const [i, b] of page.branches.entries()) {
            const box = choices[i]
            const w = box.w - (compact ? 48 : 0)
            const label = lines(caption(b.node), w, 15) * 19 + lines(words(b.node), w, 13) * 17 + 3
            const share = lines(b.share, w - 4, 13) * 17
            const hint = b.hint ? lines('Start here: this part feeds the most others.', w, compact ? 14 : 13) * 17 : 0
            if (compact) assert.ok(label + share + hint <= box.h, b.node.id)
            else {
              assert.ok(label <= 78, b.node.id)
              assert.ok(share + hint + 5 <= box.h - 120, b.node.id)
            }
            assert.ok(page.incoming ? box.y >= current.y + current.h : box.y + box.h <= current.y)
          }
        }
      }
    }
  })
}
