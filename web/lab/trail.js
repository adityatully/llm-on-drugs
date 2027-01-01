import {name, neighbors} from './data.js'

const pageSize = 4
const percent = new Intl.NumberFormat('en', {style: 'percent'}).format
const strongest = (a, b) => b.needed - a.needed

export function startTrail(graph) {
  const source = [...graph.nodes.values()].find(node => node.role === 'source')
  return [{id: source.id, direction: 'outgoing', offset: 0}]
}

export function hub(graph) {
  const count = node => neighbors(graph.links, node.id).outgoing.filter(link => link.tested).length
  return [...graph.nodes.values()].filter(node => node.role === 'trunk')
    .sort((a, b) => count(b) - count(a))[0]
}

export function share(link, incoming) {
  if (!link.tested) return 'not tested'
  // Exactly what was measured: the sender's write was taken away, and this much of the receiver's reaction went with it.
  const lost = (link.needed > 1 ? 'all' : percent(link.needed)) + ' of its signal'
  return incoming ? 'without this part, the current one loses ' + lost : 'loses ' + lost + ' without the current part'
}

function recipients(graph, links) {
  const heads = links.filter(link => graph.nodes.get(link.to).kind === 'head').length
  const neurons = links.length - heads
  const count = (n, kind) => n && n + ' ' + kind + (n === 1 ? '' : 's')
  return [count(neurons, 'neuron'), count(heads, 'attention head')].filter(Boolean).join(' and ')
}

export function sentence(graph, id, incoming) {
  const node = graph.nodes.get(id)
  const links = neighbors(graph.links, id)
  const parents = links.incoming.filter(l => l.tested).sort(strongest)
  const children = links.outgoing.filter(l => l.tested)
  if (incoming && !parents.length) return 'In this trace we measured no inputs to this part.'
  if (!incoming && !children.length) return 'In this trace nothing we measured goes further from here.'
  let text = name(node)
  if (parents.length) {
    const {from, needed} = parents[0]
    const source = graph.nodes.get(from)
    const amount = needed >= 1 ? 'all' : needed > .5 ? 'most' : percent(needed)
    text += ' gets ' + amount + ' of its signal from ' + name(source).toLowerCase()
  }
  if (children.length) {
    text += (parents.length ? ' and passes it on to ' : ' feeds ') + recipients(graph, children)
  }
  return text + '.'
}

// Store the page and direction with each stop so any breadcrumb restores it exactly.
export function trailView(graph, trail, mode) {
  const {id, direction, offset} = trail.at(-1)
  const current = graph.nodes.get(id)
  const incoming = direction === 'incoming'
  const initial = current.role === 'source' && !incoming
  const sober = mode === 'sober'
  const lit = node => !sober && graph.times.has(node.id) && (mode !== 'held' || node.role !== 'later')
  const links = neighbors(graph.links, id)[direction]
    .filter(link => link.tested || initial && graph.nodes.get(link.to).role === 'trunk')
  if (!initial) links.sort(strongest)
  const page = sober ? [] : initial ? links : links.slice(offset, offset + pageSize)
  const first = initial && hub(graph)
  if (first && page.length) {
    // Center the starting suggestion on the dashed fan.
    const index = page.findIndex(link => link.to === first.id)
    if (index >= 0) {
      const [suggestion] = page.splice(index, 1)
      page.splice(Math.floor(page.length / 2), 0, suggestion)
    }
  }
  const branches = page.map(link => {
    const node = graph.nodes.get(incoming ? link.from : link.to)
    return {node, link, lit: lit(node), active: link.active && lit(node) && lit(current),
      hint: first === node, share: share(link, incoming)}
  })
  return {
    current, lit: lit(current), incoming, branches, offset, sober,
    history: trail.slice(0, -1).map(({id}) => ({node: graph.nodes.get(id), lit: lit(graph.nodes.get(id))})),
    more: sober ? 0 : links.length - offset - branches.length,
    summary: sober ? '' : initial ? 'These ' + branches.length + ' parts reacted first.' : sentence(graph, id, incoming),
    next: sober || branches.length ? null : current.role === 'source' ? 'outgoing' : 'back'
  }
}

export function navigate(graph, trail, action) {
  const stop = trail.at(-1)
  const replace = patch => [...trail.slice(0, -1), {...stop, ...patch}]
  if (action === 'back') return trail.length > 1 ? trail.slice(0, -1) : startTrail(graph)
  if (typeof action === 'number') return trail.slice(0, action + 1)
  if (action === 'incoming' || action === 'outgoing') return replace({direction: action, offset: 0})
  if (action === 'first') return replace({offset: 0})
  const {branches, more} = trailView(graph, trail, 'neuron')
  if (action === 'more' && more) return replace({offset: stop.offset + pageSize})
  if (branches.some(({node}) => node.id === action)) return [...trail, {...stop, id: action, offset: 0}]
  return trail
}

// The detailed readout preserves the original token order and whitespace.
// Special tokens are not words, even when their names contain letters.
export function readout(node) {
  if (node.words_hidden) return {list: [], display: [], status: 'adult words, left out'}
  const list = node.words
  const hints = [...new Set(list.map(s => s.trim()).filter(s => /\p{L}/u.test(s) && !s.startsWith('<|')))]
  const primary = hints.find(s => [...s].filter(c => /\p{Script=Latin}/u.test(c) && /\p{L}/u.test(c)).length >= 2)
  const unique = new Map()
  for (const word of primary ? [primary, ...hints] : hints) {
    const key = word.replace(/\s/g, '').toLowerCase()
    if (!unique.has(key)) unique.set(key, word)
  }
  return {list, display: [...unique.values()].slice(0, 3), hints: hints.slice(0, 3),
    status: !list.length ? 'no J-lens readout' : !hints.length ? 'mostly punctuation' : ''}
}

export function words(node) {
  return readout(node).display.join(' · ')
}

export const caption = node => name(node).replace(' in layer', ', layer')
export const headNote = 'moves information between words, no J-lens readout in this trace'
export const translation = (english, word) => Object.hasOwn(english, word.trim()) ? ' (' + english[word.trim()] + ')' : ''

// Estimate ink width with generous room for system serif fallbacks.
export function measure(word, size) {
  return [...word].reduce((w, c) => w + size * (/[^\u0000-\u024f]/.test(c) ? 1.05 :
    /[MWmw]/.test(c) ? .97 : /[A-Z]/.test(c) ? .8 : /[il., ']/.test(c) ? .36 : .6), 0)
}

export function trailLayout(view, width, historyEnd = view.history.length, available = 0) {
  const {branches, incoming, history} = view
  const compact = width < 1160
  const mid = width / 2
  const box = (x, y, w, h, cx = w / 2, cy = h / 2) => ({x, y, w, h, cx: x + cx, cy: y + cy})
  const pad = compact ? 26 : 66
  const span = width - pad * 2
  const row = compact ? 76 : 166
  const hintSpace = compact && branches.some(b => b.hint) ? 20 : 0
  const fan = !branches.length ? 0 : compact ? row * branches.length + hintSpace : row
  const past = history.length ? 88 : 0
  const hero = compact ? 154 : 182
  const tools = compact ? 76 : 44
  const prose = compact ? 24 * Math.ceil(view.summary.length * 8.8 / (span - 24)) + 14 : 34
  const center = hero + tools + prose
  const minimum = fan + (fan ? compact ? 34 : 44 : 0) + center + past
  const height = Math.max(minimum, available)
  const slack = height - minimum
  const inset = fan ? Math.round(slack * .15) : slack / 2
  const top = incoming ? inset + past : height - inset - past - center
  const current = box(pad, top + (incoming ? tools + prose : 0), span, hero, span / 2,
    incoming ? hero - 32 : 32)
  const controls = box(pad, incoming ? top + prose : top + hero, span, tools)
  const summary = box(pad, incoming ? top : top + hero + tools, span, prose)
  const column = Math.min(width * .265, span / Math.max(1, branches.length))
  const y = incoming ? height - inset - fan : inset
  const hintIndex = branches.findIndex(b => b.hint)
  const choices = branches.map(({hint}, i) => compact ?
    box(34, y + row * i + (i > hintIndex ? hintSpace : 0), width - 42, row + (hint ? hintSpace : 0), 24) :
    box(mid + (i - branches.length / 2) * column + 3, y, column - 6, row, column / 2 - 3, incoming ? 47 : row - 47))

  // A miniature of the current part terminates the path, including at a dead end.
  const limit = compact ? Math.max(1, Math.min(5, Math.floor((span - 100) / 100))) : 5
  const start = Math.max(0, historyEnd - limit)
  const earlier = history.length > limit || historyEnd < history.length
  const last = historyEnd === history.length && !!history.length
  const n = historyEnd - start
  const step = Math.min(300, (span - (earlier ? 44 : 0) - (last ? 56 : 0)) / Math.max(1, n))
  const base = mid - (n * step + (earlier ? 44 : 0) + (last ? 56 : 0)) / 2
  const bar = incoming ? inset : height - past - inset
  const crumbs = Array.from({length: n}, (_, i) =>
    box(base + (earlier ? 44 : 0) + step * i, bar, step, past, step / 2, 24))
  if (earlier) crumbs.unshift(box(base, bar, 44, past))
  const end = last ? box(crumbs.at(-1).x + step, bar, 56, past, 28, 24) : null
  return {height, minimum, compact, current, controls, summary, choices, crumbs, end, start, earlier}
}

function make(parent, tag, cls, text) {
  const el = document.createElement(tag)
  el.className = cls
  if (text) el.textContent = text
  parent.append(el)
  return el
}
function place(el, {x, y, w, h}) {
  Object.assign(el.style, {left: x + 'px', top: y + 'px', width: w + 'px', height: h + 'px'})
}

export function mountTrail(root, graph, {svg, glyph, showDetails, showLens, markLayer, motion}) {
  const stage = root.querySelector('#stage')
  const direction = document.querySelector('#switch')
  const summary = root.querySelector('#summary')
  let trail = startTrail(graph)
  let mode = 'sober'
  let historyEnd, lastSize

  function go(action, origin) {
    if (action === 'back' && (!historyEnd || historyEnd === trail.length - 1)) {
      origin = [...stage.querySelectorAll('.crumb')].at(-1)
    }
    const next = navigate(graph, trail, action)
    const moving = origin && !motion.matches && next.length !== trail.length
    const before = moving && {
      picked: snapshot(origin), old: snapshot(stage.querySelector('.here')),
      forward: next.length > trail.length, previous: trail.at(-1).id,
      wire: origin.wire?.classList.contains('live') && origin.wire.cloneNode()
    }
    trail = next
    historyEnd = undefined
    render(before, true)
  }
  function snapshot(part) {
    const rect = selector => part.querySelector(selector)?.getBoundingClientRect()
    return {symbol: rect('svg'), word: rect('.primary')}
  }
  function travel(before, here) {
    const timing = {duration: 510, easing: 'cubic-bezier(.18,.78,.22,1)'}
    function move(part, from) {
      if (!part) return
      for (const [selector, old] of [['svg', from.symbol], ['.primary', from.word]]) {
        const el = part.querySelector(selector)
        if (!old || !el) continue
        const end = el.getBoundingClientRect()
        const dx = old.left - end.left + (old.width - end.width) / 2
        const dy = old.top - end.top + (old.height - end.height) / 2
        if (!end.height) continue
        const transform = 'translate(' + dx + 'px,' + dy + 'px) scale(' + old.height / end.height + ')'
        el.animate([{transform}, {transform: 'none'}], timing)
      }
    }
    move(here, before.picked)
    const old = before.forward ? [...stage.querySelectorAll('.crumb')].at(-1) :
      [...stage.querySelectorAll('.choice')].find(el => el.dataset.node === before.previous)
    move(old, before.old)
    for (const el of stage.querySelectorAll('.wires,.choice,.here .rest,.controls,.crumb')) {
      if (el !== old) el.animate([{transform: 'translateY(-22px)', opacity: 0}, {transform: 'none', opacity: 1}], timing)
    }
    if (before.wire) {
      const overlay = svg(stage, 'svg', {class: 'wires pulse', 'aria-hidden': true})
      const path = before.wire
      overlay.append(path)
      path.setAttribute('pathLength', '1')
      path.setAttribute('stroke-dasharray', '.23 1')
      path.animate([{strokeDashoffset: '.23', opacity: 1}, {strokeDashoffset: '-1', opacity: 0}], 390)
        .onfinish = () => overlay.remove()
    }
  }

  function lens(parent, text = 'J-lens readout') {
    const label = make(parent, 'button', 'explain', text)
    label.setAttribute('aria-haspopup', 'dialog')
    label.onclick = showLens
    return label
  }

  function token(parent, word, cls, size) {
    const el = make(parent, 'span', cls, word)
    el.style.fontSize = size + 'px'
    const meaning = translation(graph.english, word)
    if (meaning) make(parent, 'small', '', meaning)
  }

  for (const button of direction.children) button.onclick = () => go(button.value)

  function render(before, focus = false, darken = false) {
    const width = root.clientWidth
    if (!width || root.hidden || mode === 'sober') return
    const view = trailView(graph, trail, mode)
    const {incoming, current, branches, history, next} = view
    markLayer(current)
    root.style.minHeight = trailLayout(view, width, historyEnd).minimum + 'px'
    const layout = trailLayout(view, width, historyEnd, root.clientHeight)
    const {compact, choices, crumbs, start, height, end, earlier} = layout
    lastSize = [width, height].join()
    for (const button of direction.children) button.setAttribute('aria-pressed', button.value === trail.at(-1).direction)
    summary.textContent = view.summary
    place(summary, layout.summary)
    const hadFocus = stage.contains(document.activeElement)
    root.querySelector('.afterglow')?.remove()
    if (darken && !motion.matches && stage.childElementCount) {
      const old = make(root, 'div', 'afterglow')
      old.inert = true
      old.className += compact ? ' compact' : ''
      old.classList.toggle('reverse', incoming)
      old.append(...stage.childNodes)
      for (const el of old.children) {
        const delay = Math.round(280 * (el.offsetTop || 0) / height)
        el.animate([{opacity: 1}, {opacity: 0}], {duration: 150, delay, fill: 'forwards'})
      }
      setTimeout(() => old.remove(), 450)
    }
    stage.replaceChildren()
    stage.classList.toggle('compact', compact)
    stage.classList.toggle('reverse', incoming)
    const wires = svg(stage, 'svg', {class: 'wires', width, height, 'aria-hidden': true})
    const stops = []
    function wire(d, link, live) {
      const attrs = {d, 'stroke-width': link?.tested ? 1 + link.strength * 2 : 1.4}
      if (live) svg(wires, 'path', {...attrs, class: 'live', opacity: .1, 'stroke-width': attrs['stroke-width'] + 6})
      const line = svg(wires, 'path', {...attrs, class: live ? 'live' : ''})
      if (!link?.tested) line.setAttribute('stroke-dasharray', '4 6')
      return line
    }
    function part(item, slot, cls, action) {
      const {node, lit} = item
      const wrap = make(stage, 'div', 'part-wrap ' + cls + (lit && mode !== 'held' ? ' bright' : ''))
      wrap.dataset.node = node.id
      place(wrap, slot)
      const button = make(wrap, 'button', 'stop')
      const symbol = svg(button, 'svg', {class: lit ? 'lit' : 'quiet', 'aria-hidden': true})
      const head = node.kind === 'head'
      const size = cls === 'here' ? (head ? 34 : 22) : cls === 'crumb' ? 8 : head ? 20 : 13
      const side = size * 2
      Object.assign(symbol.style, {left: slot.cx - slot.x - size + 'px', top: slot.cy - slot.y - size + 'px',
        width: side + 'px', height: side + 'px'})
      glyph(svg(symbol, 'g', {transform: 'translate(' + size + ' ' + size + ')'}), node, size)
      const {display, hints, status} = readout(node)
      let description = 'J-lens: ' + display.map(w => w + translation(graph.english, w)).join(', ')
      if (status) description = status === 'no J-lens readout' ? status : 'J-lens readout: ' + status
      if (head) description = headNote
      button.setAttribute('aria-label', [cls === 'crumb' ? 'Go back to' : '', name(node), description,
        item.share, item.hint ? 'Start here' : '', cls === 'here' ? 'Details' : ''].filter(Boolean).join('. '))
      if (cls === 'crumb') {
        const label = make(button, 'span', 'past-word')
        const space = slot.w - 10
        if (display.length) {
          const size = 17 - Math.min(history.length - action - 1, 5) * .6
          token(make(label, 'span', 'trail-text'), display[0], 'primary', Math.min(size,
            (space - measure(translation(graph.english, display[0]), 12)) / measure(display[0], 1)))
        } else label.textContent = (head ? 'Head ' : 'Neuron ') + node.index
      } else {
        const here = cls === 'here'
        const label = make(button, 'span', 'caption')
        if (head) {
          if (here) {
            make(label, 'span', 'head-name', caption(node))
            make(label, 'span', 'head-note', headNote)
          } else make(label, 'span', 'head-title', 'Attention head ' + node.index)
        } else if (display.length) {
          const main = make(label, 'span', 'main-word')
          const space = here ? slot.w - 10 : compact ? slot.w - 158 : slot.w - 8
          const size = here ? compact ? 45 : Math.min(78, height * .134) : compact ? 24 : 30
          token(main, display[0], 'primary', Math.min(size,
            (space - measure(translation(graph.english, display[0]), 14)) / measure(display[0], 1)))
          if (here && display.length > 1) {
            const rest = make(label, 'span', 'rest')
            for (const [i, word] of display.slice(1).entries()) {
              const group = make(rest, 'span', '')
              token(group, word, '', compact ? 22 - i * 3 : 32 - i * 5)
            }
          }
        } else {
          make(label, 'span', 'status', status)
          if (!here && status !== 'no J-lens readout') lens(wrap, 'J-lens readout:')
        }
        if (here) button.setAttribute('aria-current', 'step')
        else {
          if (!head && !status) lens(wrap)
          make(label, 'span', 'title', head ? 'Layer ' + (node.layer + 1) : caption(node))
          const shareText = item.link.needed > 1 ? 'stops without it' : '−' + percent(item.link.needed) + ' without it'
          make(button, 'span', 'share', item.link.tested ? shareText : item.share)
          if (!compact && slot.cx < width / 2) wrap.classList.add('left')
          button.title = item.share
          if (item.hint) {
            make(button, 'span', 'hint', 'Start here')
            button.title += '. This part feeds the most others.'
          }
        }
      }
      button.onclick = () => cls === 'here' ? showDetails(node.id) : go(action, button)
      stops.push(button)
      return button
    }

    function drawBranches() {
      for (const [i, item] of branches.entries()) {
        const slot = choices[i]
        const {cx: x, cy: y} = layout.current
        const {cx: a, cy: b} = slot
        const bend = y + (b - y) * .48
        const turn = y + (incoming ? 1 : -1) * 54
        const d = compact ?
          `M${x} ${y} C${x} ${turn} 34 ${y} 34 ${turn} V${b} H${a}` :
          `M${x} ${y} C${x} ${bend} ${a} ${bend} ${a} ${b}`
        const button = part(item, slot, 'choice', item.node.id)
        button.wire = wire(d, item.link, item.active)
      }
    }
    function drawHistory() {
      if (!crumbs.length) return
      if (earlier) {
        const more = make(stage, 'button', 'earlier', start ? '…' : '→')
        more.setAttribute('aria-label', start ? 'Earlier steps' : 'Latest steps')
        place(more, crumbs[0])
        more.onclick = () => {
          historyEnd = start || history.length
          render()
          stage.querySelector('.earlier').focus()
        }
      }
      const slots = crumbs.slice(Number(earlier))
      if (end) slots.push(end)
      slots.forEach((slot, i) => {
        const index = start + i
        const item = history[index] || {node: current, lit: view.lit}
        if (i) {
          const prev = history[index - 1]
          const link = graph.links.find(l => l.from === prev.node.id && l.to === item.node.id ||
            l.to === prev.node.id && l.from === item.node.id)
          wire('M' + slots[i-1].cx + ' ' + slot.cy + ' H' + slot.cx, link, link?.active && prev.lit && item.lit)
        }
        if (slot !== end) part(item, slot, 'crumb', index)
        else {
          const marker = make(stage, 'div', 'terminus', 'L' + (current.layer + 1))
          place(marker, slot)
          const icon = svg(marker, 'svg', {class: view.lit ? 'lit' : 'quiet', 'aria-hidden': true})
          glyph(svg(icon, 'g', {transform: 'translate(28 24)'}), current, 11)
        }
      })
    }
    if (incoming) drawHistory()
    else drawBranches()
    const here = part({node: current, lit: view.lit}, layout.current, 'here')
    const controls = make(stage, 'div', 'controls')
    place(controls, layout.controls)
    if (current.kind !== 'head') {
      make(controls, 'span', 'part-name', caption(current))
      if (current.words.length || current.words_hidden) lens(controls, readout(current).status ? 'J-lens readout:' : 'J-lens readout')
    }
    make(controls, 'button', '', 'Details').onclick = () => showDetails(current.id)
    if (next) make(controls, 'button', 'next', next === 'back' ? 'Go back' : 'What it feeds').onclick = () => go(next)
    if (view.more) make(controls, 'button', 'next', '+ ' + view.more + ' more').onclick = () => go('more')
    if (view.offset) make(controls, 'button', '', 'First 4').onclick = () => go('first')
    if (incoming) drawBranches()
    else drawHistory()

    for (const [i, button] of stops.entries()) {
      button.tabIndex = button === here ? 0 : -1
      button.onfocus = () => {
        for (const stop of stops) stop.tabIndex = stop === button ? 0 : -1
      }
      button.onkeydown = event => {
        const delta = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[event.key]
        if (!delta) return
        event.preventDefault()
        stops[(i + delta + stops.length) % stops.length].focus()
      }
    }
    if (focus || hadFocus) here.focus({preventScroll: true})
    if (focus && compact && trail.length > 1) here.scrollIntoView({block: 'nearest'})
    if (before) travel(before, here)
  }

  new ResizeObserver(() => {
    if ([root.clientWidth, root.clientHeight].join() !== lastSize) {
      historyEnd = undefined
      render()
    }
  }).observe(root)
  document.addEventListener('keydown', event => {
    if (event.key !== 'Backspace' || root.hidden || document.querySelector('dialog[open]') || trail.length < 2) return
    event.preventDefault()
    go('back')
  })
  return {
    update(next) {
      const turn = mode === 'sober' && next === 'neuron'
      const darken = mode !== 'held' && next === 'held'
      mode = next
      if (mode === 'sober') {
        trail = startTrail(graph)
        historyEnd = undefined
        stage.replaceChildren()
      }
      render(null, turn, darken)
    },
    ids: () => trail.map(stop => stop.id)
  }
}

// Place labels nearest to their own glyphs, keeping the layer numbers clear.
// Process the current stop first, then its predecessors, skipping repeat visits.
export function mapLabels(nodes, guides, ids, width, height, english) {
  const labels = []
  const taken = nodes.map(({x, y, r}) => ({x, y, w: 2 * r + 8, h: 2 * r + 8}))
  for (const {x, y} of guides) taken.push({x, y, w: 22, h: 16})
  for (const id of new Set([...ids].reverse())) {
    const node = nodes.find(n => n.id === id)
    const [word] = readout(node).display
    if (!word) continue
    const meaning = translation(english, word)
    const w = Math.ceil(measure(word, 18) + measure(meaning, 12)) + 8
    const h = 26
    let best, cost = Infinity
    for (let dy = 0; dy <= height && dy < cost; dy += 6) {
      for (let dx = 0; dx <= width && dx < cost; dx += 6) {
        const distance = Math.hypot(dx, dy)
        if (distance >= cost) continue
        for (const x of [node.x + dx, node.x - dx]) {
          for (const y of [node.y - dy, node.y + dy]) {
            if (x < w / 2 || x > width - w / 2 || y < h / 2 || y > height - h / 2) continue
            if (taken.some(b => Math.abs(b.x - x) * 2 < w + b.w && Math.abs(b.y - y) * 2 < h + b.h)) continue
            cost = distance
            best = {node, x, y, w, h, word, meaning}
          }
        }
      }
    }
    if (best) {
      labels.push(best)
      taken.push(best)
    }
  }
  return labels
}
