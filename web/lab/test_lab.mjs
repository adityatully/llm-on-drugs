import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {test} from 'node:test'
import {layout, load, name, neighbors, pathOrder} from './data.js'
import {caption, headNote, mapLabels, measure, readout, translation, hub, navigate, sentence, share, startTrail, trailLayout, trailView, words} from './trail.js'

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
  assert.equal(share({tested: true, needed: .145}, false), 'loses 15% of its signal without the current part')
  assert.equal(share(link, false), 'loses 65% of its signal without the current part')
  assert.equal(share(link, true), 'without this part, the current one loses 65% of its signal')
  assert.equal(share({tested: true, needed: 1}, false), 'loses 100% of its signal without the current part')
  assert.equal(share(view(hubTrail).branches[0].link, false), 'loses all of its signal without the current part')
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

test('J-lens uses measured metadata and retains all tokens in their original order in details', () => {
  assert.equal(graph.lens, raw.lens)
  assert.equal(graph.layers, 36)
  assert.deepEqual(graph.english, raw.english)
  for (const node of raw.nodes) {
    const {list, display} = readout(node)
    assert.deepEqual(list, node.words)
    assert.ok(display.length <= 3)
    assert.equal(new Set(display.map(s => s.toLowerCase().replace(/\s/g, ''))).size, display.length)
    for (const word of display) assert.ok(node.words.some(w => w.trim() === word))
  }
  assert.equal(translation(graph.english, ' 法国'), ' (France)')
  assert.equal(translation(graph.english, '朐'), '')
  assert.equal(translation(graph.english, 'France'), '')
  assert.equal(translation(graph.english, 'constructor'), '')
  assert.equal(headNote, 'moves information between words, no J-lens readout in this trace')
})

test('large readouts prefer two Latin letters, merge case and space variants and ignore special tokens', () => {
  const hubWords = readout(hub(graph))
  assert.deepEqual(hubWords.hints, ['French', 'France', 'french'])
  assert.deepEqual(hubWords.display, ['French', 'France', '法国'])
  assert.equal(readout(graph.nodes.get('b10 n400')).display[0], 'French')
  assert.deepEqual(readout(graph.nodes.get('b26 n3381')).display, ['una', 'la', 'eine'])
  assert.deepEqual(readout(graph.nodes.get('b30 n12111')).display, ['et', 'à', 'pour'])
  assert.deepEqual(readout({words: ['!', ' 和', 'à', '的']}).display, ['和', 'à', '的'])
  const tokens = ['<|endoftext|>', ' し', ' Á', ' Ç a', 'ça', 'ÇA', 'été']
  assert.deepEqual(readout({words: tokens}).display, ['Ç a', 'し', 'Á'])
  assert.deepEqual(readout({words: tokens}).list, tokens)
})

test('missing, punctuation-only and withheld readouts have distinct fallbacks', () => {
  for (const id of ['b13 n124', 'b13 n2874', 'b25 n10411']) {
    const data = readout(graph.nodes.get(id))
    assert.equal(data.status, 'mostly punctuation')
    assert.deepEqual(data.display, [])
    assert.ok(data.list.length)
  }
  assert.equal(readout({words: []}).status, 'no J-lens readout')
  const hidden = graph.nodes.get('b35 n8136')
  assert.equal(readout(hidden).status, 'adult words, left out')
  assert.deepEqual(readout({...hidden, words: ['never show']}), readout(hidden))
})

function separate(boxes, width, height) {
  for (const [i, a] of boxes.entries()) {
    assert.ok(a.x >= 0 && a.y >= 0 && a.x + a.w <= width + .01 && a.y + a.h <= height + .01)
    for (const b of boxes.slice(i + 1)) {
      assert.ok(a.x + a.w <= b.x + .01 || b.x + b.w <= a.x + .01 ||
        a.y + a.h <= b.y + .01 || b.y + b.h <= a.y + .01)
    }
  }
}

for (const [width, height] of [[360, 740], [390, 800], [1440, 900], [1920, 1080]]) {
  const phone = width < 800
  // Header, two-line answer, question and proof row. Phones may scroll vertically.
  const available = height - (phone ? 98 + 128 + 100 + 62 : 62 + 120 + 80 + 62)
  test(`stage at ${width} × ${height} fits all stops, directions, pages and long histories`, () => {
    for (const node of graph.nodes.values()) {
      for (const direction of ['incoming', 'outgoing']) {
        for (const page of pages(node.id, direction)) {
          for (const count of [0, 1, 7]) {
            const history = Array(count).fill({node})
            const scene = trailLayout({...page, history}, width, count, available)
            const {current, summary, controls, choices, crumbs, end} = scene
            if (!phone) assert.equal(scene.height, available)
            const buttons = [current, controls, ...choices, ...crumbs]
            for (const b of buttons) assert.ok(b.w >= 44 && b.h >= 44)
            separate([...buttons, summary, ...(end ? [end] : [])], width, scene.height)
            assert.ok(lines(page.summary, summary.w - 20, phone ? 14 : 16) * (phone ? 20 : 22) <= summary.h, node.id)
            const {display} = readout(node)
            if (display.length) {
              const tokenWidth = (word, size) => measure(word, size) + measure(translation(graph.english, word), 14) + 4
              assert.ok(tokenWidth(display[0], phone ? 45 : 78) <= current.w, node.id)
              const secondary = display.slice(1).reduce((w, word, i) =>
                w + tokenWidth(word, phone ? 22 - i * 3 : 32 - i * 5), phone ? 12 : 22)
              assert.ok(secondary <= current.w, node.id)
              assert.ok(64 + (phone ? 45 + 22 : 78 + 32) <= current.h)
            } else if (node.kind === 'head') {
              assert.ok(lines(caption(node), current.w, phone ? 22 : 38) === 1)
              assert.ok(lines(headNote, current.w, phone ? 14 : 16) <= 2)
            }
            const controlsWidth = [node.kind === 'neuron' && 'J-lens readout:', 'Details',
              page.more && '+ 27 more', page.offset && 'First 4', page.next && 'What it feeds']
              .filter(Boolean).reduce((w, s) => w + Math.max(44, s.length * (phone ? 7 : 9)) + (phone ? 8 : 22), 0)
            assert.ok(controlsWidth <= controls.w, node.id)
            for (const [i, {node: choice}] of page.branches.entries()) {
              const box = choices[i]
              const room = box.w - (phone ? 158 : 8)
              const {display: [word], status} = readout(choice)
              const title = choice.kind === 'head' ? 'Layer ' + (choice.layer + 1) : caption(choice)
              const titleHeight = lines(title, room, phone ? 12 : 14) * (phone ? 16 : 20)
              const labelHeight = word ? phone ? 24 : 30 :
                lines(choice.kind === 'head' ? 'Attention head ' + choice.index : status, room,
                  choice.kind === 'head' ? phone ? 16 : 20 : 15) * (phone ? 22 : 30)
              assert.ok(titleHeight + labelHeight + 3 <= (phone ? box.h : 53), choice.id)
              if (word) {
                const space = room - measure(translation(graph.english, word), 14)
                assert.ok(space / measure(word, 1) >= (phone ? 23 : 30), choice.id)
              }
              assert.ok((phone ? 104 : box.w / 2 - 18) >= 80)
            }
          }
        }
      }
    }
  })
  for (const look of 'ac') {
    test(`${look} trail words at ${width} × ${height} avoid parts, scale and each other`, () => {
      const w = phone ? width - 20 : width * .94
      const h = Math.max(370, available)
      const {nodes, guides} = layout(graph, look, w, h, phone)
      for (const node of nodes) {
        const ids = [...new Set(['b10 n400', 'b11 n7347', 'b24 head 27', 'b26 n3381', node.id])]
        const labels = mapLabels(nodes, guides, ids, w, h, graph.english)
        assert.equal(labels.length, ids.filter(id => words(graph.nodes.get(id))).length)
        separate(labels.map(l => ({...l, x: l.x - l.w / 2, y: l.y - l.h / 2})), w, h)
        for (const l of labels) {
          assert.equal(l.word, readout(l.node).display[0])
          for (const n of nodes) assert.ok(Math.abs(l.x - n.x) >= l.w / 2 + n.r || Math.abs(l.y - n.y) >= l.h / 2 + n.r)
          for (const g of guides) assert.ok(Math.abs(l.x - g.x) >= l.w / 2 + 11 || Math.abs(l.y - g.y) >= l.h / 2 + 8)
        }
      }
    })
  }
}
