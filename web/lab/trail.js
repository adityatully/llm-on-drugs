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
  if (incoming) return 'needed for ' + (link.needed > 1 ? 'all' : percent(link.needed)) + ' of the signal'
  return 'needs ' + (link.needed > 1 ? 'all of it' : percent(link.needed) + ' of its signal') + ' from here'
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

export function words(node) {
  const hints = node.words.map(word => word.trim()).filter(word => /\p{L}/u.test(word) && !word.startsWith('<|'))
  return [...new Set(hints)].slice(0, 3).join(' · ')
}

// Each button owns its entire label, including the share on its wire.
// On narrow plots the fan folds into a column with a rail to the left.
export function trailLayout(view, width, historyEnd = view.history.length) {
  const {branches, incoming, history, sober} = view
  const compact = width < 680
  const row = compact ? 68 : 0
  const fan = !branches.length ? 0 : compact ?
    branches.length * row + (branches.some(b => b.hint) ? 36 : 0) : 208
  const past = history.length ? 70 : 0
  const narrow = compact && !sober
  const center = narrow ? 120 : 158
  const height = fan + past + center
  const top = incoming ? past : fan
  const box = (x, y, w, h, cx, cy) => ({x, y, w, h, cx: x + cx, cy: y + cy})
  const mid = width / 2
  const current = narrow ? box(0, top, width, 76, 30, 38) :
    box(mid - 145, top, 290, center - 44, 145, incoming ? center - 74 : 30)
  const controls = box(0, top + center - 44, width, 44, mid, 22)
  const column = Math.min(210, width / Math.max(1, branches.length))
  let y = incoming ? past + center : 0
  const choices = branches.map(({hint}, i) => {
    if (!compact) {
      const left = mid + (i - branches.length / 2) * column
      return box(left + 3, y, column - 6, fan - 24, column / 2 - 3, incoming ? 84 : 100)
    }
    const h = row + (hint ? 36 : 0)
    const slot = box(38, y, width - 38, h, 22, h / 2)
    y += h
    return slot
  })
  const step = Math.min(108, width / Math.min(6, Math.max(1, history.length)))
  const start = Math.max(0, historyEnd - 5)
  const count = historyEnd - start + Number(history.length > 5)
  const crumbs = Array.from({length: count}, (_, i) =>
    box(mid + (i - count / 2) * step, incoming ? 0 : height - past, step, past, step / 2, 20))
  return {height, compact, current, controls, choices, crumbs, start}
}

export function mountTrail(root, graph, {svg, glyph, showDetails, motion}) {
  const stage = root.querySelector('#stage')
  const summary = root.querySelector('#summary')
  const direction = root.querySelector('#switch')
  let trail = startTrail(graph)
  let mode = 'sober'
  let historyEnd, lastWidth
  const make = (parent, tag, cls, text) => {
    const el = document.createElement(tag)
    el.className = cls
    if (text) el.textContent = text
    parent.append(el)
    return el
  }
  function place(el, {x, y, w, h}) {
    Object.assign(el.style, {left: x + 'px', top: y + 'px', width: w + 'px', height: h + 'px'})
  }
  function go(action, origin) {
    const before = (origin || stage.querySelector('.here'))?.querySelector('svg').getBoundingClientRect()
    trail = navigate(graph, trail, action)
    historyEnd = undefined
    render(before, true)
  }
  for (const button of direction.children) button.onclick = () => go(button.value)

  function render(before, focus = false) {
    const width = stage.clientWidth
    if (!width || root.hidden) return
    lastWidth = width
    const view = trailView(graph, trail, mode)
    const {incoming, current, branches, history, sober, next} = view
    const layout = trailLayout(view, width, historyEnd)
    const {compact, choices, crumbs, start, height} = layout
    direction.hidden = sober
    for (const button of direction.children) button.setAttribute('aria-pressed', button.value === trail.at(-1).direction)
    summary.hidden = !view.summary
    summary.textContent = view.summary
    const hadFocus = stage.contains(document.activeElement)
    stage.replaceChildren()
    stage.style.height = height + 'px'
    stage.classList.toggle('compact', compact && !sober)
    stage.classList.toggle('reverse', incoming)
    const wires = svg(stage, 'svg', {class: 'wires', width, height, 'aria-hidden': true})
    const stops = []
    function part(item, slot, cls, action) {
      const {node, lit} = item
      const button = make(stage, 'button', 'stop ' + cls)
      place(button, slot)
      const cx = slot.cx - slot.x, cy = slot.cy - slot.y
      const symbol = svg(button, 'svg', {class: lit ? 'lit' : 'quiet', 'aria-hidden': true})
      symbol.style.left = cx - 24 + 'px'
      symbol.style.top = cy - 24 + 'px'
      const group = svg(symbol, 'g', {transform: 'translate(24 24)'})
      const size = cls === 'here' ? (sober ? 25 : 17) : cls === 'crumb' ? 6 : 11
      glyph(group, node, size)
      if (cls === 'crumb') {
        make(button, 'span', 'number', node.index.toString())
        make(button, 'span', 'layer', 'L' + (node.layer + 1))
        button.setAttribute('aria-label', 'Go back to ' + name(node))
      } else {
        const label = make(button, 'span', 'caption')
        const title = make(label, 'span', 'title', name(node).replace(' in layer', ', layer'))
        const hints = words(node)
        if (hints) make(label, 'span', 'hints', hints)
        if (item.share) {
          make(button, 'span', 'share', item.share)
          if (item.hint) make(button, 'span', 'hint', 'Start here: this part feeds the most others.')
        }
        if (cls === 'here') {
          title.setAttribute('aria-current', 'step')
          button.setAttribute('aria-label', name(node) + (hints ? ', writes toward ' + hints : '') + '. Details')
        }
      }
      button.onclick = () => action === 'details' ? showDetails(current.id) : go(action, button)
      stops.push(button)
      return button
    }

    function drawBranches() {
      for (const [i, item] of branches.entries()) {
        const slot = choices[i]
        const {cx: x, cy: y} = layout.current
        const {cx: a, cy: b} = slot
        const bend = (y + b) / 2
        const d = compact ?
          `M${x} ${y} H14 V${b} H${a}` :
          `M${x} ${y} C${x} ${bend} ${a} ${bend} ${a} ${b}`
        const path = svg(wires, 'path', {d, class: item.active ? 'live' : '',
          'stroke-width': item.link.tested ? 1 + item.link.strength * 2 : 1.3})
        if (!item.link.tested) path.setAttribute('stroke-dasharray', '4 5')
        if (item.active && focus && !motion.matches) {
          path.setAttribute('pathLength', 1)
          path.setAttribute('stroke-dasharray', '1 1')
          path.animate([{strokeDashoffset: incoming ? '-1' : '1'}, {strokeDashoffset: '0'}], 400)
        }
        part(item, slot, 'choice', item.node.id)
      }
    }
    function drawHistory() {
      if (!crumbs.length) return
      const offset = Number(history.length > 5)
      if (offset) {
        const earlier = make(stage, 'button', 'earlier', start ? '…' : '→')
        earlier.setAttribute('aria-label', start ? 'Earlier steps' : 'Latest steps')
        place(earlier, crumbs[0])
        earlier.onclick = () => {
          historyEnd = start || history.length
          render()
          stage.querySelector('.earlier').focus()
        }
      }
      const slots = crumbs.slice(offset)
      svg(wires, 'path', {class: 'history-line', d: 'M' + slots[0].cx + ' ' + slots[0].cy + ' H' + slots.at(-1).cx})
      slots.forEach((slot, i) => part(history[start + i], slot, 'crumb', start + i))
    }
    if (incoming) drawHistory()
    else drawBranches()
    const here = part({node: current, lit: view.lit}, layout.current, 'here', 'details')
    const controls = make(stage, 'div', 'controls')
    place(controls, layout.controls)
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
    if (focus && compact) root.scrollIntoView({block: 'nearest', inline: 'nearest'})
    if (motion.matches || !focus) return
    if (before) {
      const after = here.querySelector('svg').getBoundingClientRect()
      const transform = 'translate(' + (before.left - after.left) + 'px,' + (before.top - after.top) + 'px)'
      here.querySelector('svg').animate([{transform}, {transform: 'none'}], {duration: 400, easing: 'ease-out'})
    }
    for (const el of [wires, ...stage.querySelectorAll('.choice, .here .caption')]) {
      el.animate([{opacity: 0}, {opacity: 1}], {duration: 400})
    }
  }

  new ResizeObserver(() => { if (stage.clientWidth !== lastWidth) render() }).observe(stage)
  document.addEventListener('keydown', event => {
    if (event.key !== 'Backspace' || root.hidden || document.querySelector('dialog[open]') || trail.length < 2) return
    event.preventDefault()
    go('back', [...stage.querySelectorAll('.crumb')].at(-1))
  })
  return {
    update(next) {
      const turn = mode === 'sober' && next === 'neuron'
      const before = turn && stage.querySelector('.here svg')?.getBoundingClientRect()
      mode = next
      if (mode === 'sober') {
        trail = startTrail(graph)
        historyEnd = undefined
      }
      render(before, turn)
    },
    ids: () => trail.map(stop => stop.id)
  }
}
