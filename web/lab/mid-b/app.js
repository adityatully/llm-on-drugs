'use strict'

const $ = selector => document.querySelector(selector)
const chart = $('#chart')
const engraving = $('#engraving')
const media = matchMedia('(prefers-reduced-motion: reduce)')
const mainParts = [
  'b10 n400', 'b11 n7347', 'b19 head 4', 'b20 n1112',
  'b24 head 27', 'b26 n3381', 'b30 n12111'
]
// Cross-axis positions and label anchors. The long axis always comes from layer.
const positions = [.78, .46, .49, .18, .71, .325, .695]
const horizontal = ['left', 'left', 'below', 'above', 'below', 'above', 'right']
const vertical = ['above', 'above', 'below', 'below', 'left', 'below', 'below']
// Hand-picked paths, with a bend relative to the space across the chart.
const bends = new Map([
  ['0-1', .13], ['1-2', -.16], ['1-3', -.24], ['2-3', .04],
  ['1-4', .35], ['2-4', -.08], ['4-5', -.16], ['4-6', .12]
])

let data, nodes, question, later
let mode = 'sober'
let selected = null
let expanded = false
let built = false
const findings = new Set()
const buttons = new Map()
const paths = new Map()

function partName(node) {
  return (node.kind === 'head' ? 'Head ' : 'Neuron ') + node.index
}

function count(test) {
  return `${Math.round(test.answers * test.french / 100)} of ${test.answers} answers in French`
}

function opening(test) {
  const example = test.examples.find(e => e.question === question)
  return example.text.match(/^[^.!?]+[.!?]/u)[0].replaceAll('**', '')
}

function condition(key) {
  if (key === 'held') return `${later} later parts held`
  if (key === 'held_random') return `${later} random parts held`
  return partName(data.nodes[0]) + ' turned up'
}

function stopMotion() {
  $('main').getAnimations({subtree: true}).forEach(a => a.cancel())
}

function showAnswer(key) {
  const test = data.tests[key]
  const french = test.french === 100
  $('main').classList.toggle('changed', key !== 'sober')
  $('#turn span').textContent = key === 'sober' ? 'Turn up one neuron' : 'Back to normal'
  const previous = $('#previous')
  const answer = $('#answer')
  previous.textContent = answer.textContent
  previous.style.color = getComputedStyle(answer).color
  $('#result').classList.toggle('french', french)
  answer.lang = french ? 'fr' : 'en'
  answer.textContent = opening(test)
  if (previous.textContent && !media.matches) {
    previous.animate([{visibility: 'visible', opacity: 1}, {visibility: 'visible', opacity: 0}], 230)
    answer.animate([{opacity: 0}, {opacity: 1}], 260)
  }
  $('#normal').hidden = key === 'sober'
  $('#condition').hidden = !key.startsWith('held')
  $('#condition').textContent = condition(key)
  $('#count').textContent = count(test)
  $('#scale').replaceChildren()
  for (let i = 0; i < test.answers; i++) {
    const mark = document.createElement('i')
    if (i < Math.round(test.answers * test.french / 100)) mark.className = 'lit'
    $('#scale').append(mark)
  }
}

function run(key) {
  stopMotion()
  mode = key
  selected = null
  showAnswer(key)
  updateParts(!built && key === 'neuron')
  if (key === 'neuron') built = true
  for (const id of ['held', 'held_random']) {
    $('#' + id).setAttribute('aria-pressed', key === id)
  }
  if (key !== 'sober' && !findings.has(key)) {
    findings.add(key)
    const item = document.createElement('li')
    item.textContent = condition(key)
    const value = document.createElement('span')
    value.textContent = count(data.tests[key])
    item.append(value)
    $('#findings').append(item)
  }
  if (key.startsWith('held')) {
    $('#turn').focus({preventScroll: true})
    $('.case').scrollIntoView({block: 'start'})
  }
}

function svg(parent, tag, attrs = {}) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag)
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value)
  parent.append(el)
  return el
}

function geometry(width, height) {
  const phone = matchMedia(expanded ? '(max-width: 960px)' : '(max-width: 860px)').matches
  const span = phone ? height : width
  const depth = phone ? width : height
  const point = (u, t) => phone ? [depth * (1 - t), span * u] : [span * u, depth * t]
  const pitch = (span - 48) / (data.layers - 1)
  const bow = expanded ? .23 : .92
  const along = (layer, t) => (24 + layer * pitch) / span - bow * (t - .46) ** 2
  const at = (layer, t) => point(along(layer, t), t)
  const placed = new Map()
  for (const node of data.nodes) {
    const index = mainParts.indexOf(node.id)
    if (!expanded && index < 0) continue
    let t = positions[index]
    if (expanded) {
      // Adjacent columns alternate slots. Two layers apart is at least 44px.
      const row = data.nodes.filter(n => n.layer === node.layer)
      // Keep the prominent part near its original position. Fill the remaining
      // slots from the middle out so sparse layers don't hug the edges.
      const primary = row.find(n => mainParts.includes(n.id))
      const reserved = primary && Math.floor(positions[mainParts.indexOf(primary.id)] * 8)
      const slots = [3, 4, 2, 5, 1, 6, 0, 7].filter(s => s !== reserved)
      const column = node === primary ? reserved : slots[row.filter(n => n !== primary).indexOf(node)]
      t = phone ? (column + .5) / 8 : (column * 2 + node.layer % 2 + .5) / 16
    }
    const u = along(node.layer, t)
    const [x, y] = point(u, t)
    placed.set(node.id, {x, y, u, t, index, anchor: (phone ? vertical : horizontal)[index]})
  }
  return {at, point, placed, phone}
}

function drawLayers(layout) {
  const rails = svg(engraving, 'g', {class: 'rails', fill: 'none'})
  let seed = 23
  function random() {
    seed = seed * 16807 % 2147483647
    return seed / 2147483647
  }
  for (let i = 0; i < data.layers; i++) {
    const start = layout.at(i, 0)
    const end = layout.at(i, 1)
    const mid = layout.at(i, .5)
    // Exact quadratic through the same three samples used to place the parts.
    const ctrl = mid.map((v, j) => 2 * v - (start[j] + end[j]) / 2)
    const d = `M${start} Q${ctrl} ${end}`
    const major = (i + 1) % 6 === 0
    svg(rails, 'path', {d, stroke: major ? '#3d4c62' : '#293648', 'stroke-width': major ? 1 : .8})
    svg(rails, 'path', {d, stroke: '#93a5be', 'stroke-width': 1.3, 'stroke-dasharray': '1 10', opacity: .47})
    let dust = ''
    for (let j = 0; j < 145; j++) {
      const [x, y] = layout.at(i, random())
      const offset = (random() - .5) * (random() * 10 + 2)
      dust += 'M' + (x + (layout.phone ? 0 : offset)).toFixed(1) + ' ' +
        (y + (layout.phone ? offset : 0)).toFixed(1) + 'h.2'
    }
    svg(rails, 'path', {d: dust, stroke: '#aabed9', 'stroke-width': .9, 'stroke-linecap': 'round', opacity: .39})
  }
}

function drawChart() {
  stopMotion()
  const layout = geometry(chart.clientWidth, chart.clientHeight)
  engraving.replaceChildren()
  const defs = svg(engraving, 'defs')
  for (const [id, colors] of Object.entries({
    sleep: ['#78889e', '#c1ccdb', '#8496b0'],
    active: ['#b9e6ff', '#569ed3', '#bdeaff'],
    focus: ['#eef5ff', '#c6e8ff', '#eef5ff']
  })) {
    const grad = svg(defs, 'linearGradient', {id, x2: layout.phone ? 0 : 1, y2: layout.phone ? 1 : 0})
    colors.forEach((color, i) => svg(grad, 'stop', {offset: i / 2, 'stop-color': color}))
  }
  drawLayers(layout)
  paths.clear()
  const background = svg(engraving, 'g')
  const foreground = svg(engraving, 'g')
  for (const link of data.links) {
    const a = layout.placed.get(link.from)
    const b = layout.placed.get(link.to)
    if (!a || !b) continue
    const key = a.index + '-' + b.index
    const bend = layout.phone && key === '2-4' ? .04 : bends.get(key)
    if (!expanded && bend === undefined) continue
    const control = layout.point((a.u + b.u) / 2, (a.t + b.t) / 2 + (expanded ? -.045 : bend))
    const d = `M${a.x} ${a.y} Q${control} ${b.x} ${b.y}`
    const path = svg(bend === undefined ? background : foreground, 'path', {
      d, class: link.tested ? 'link' : 'link untried',
      'stroke-width': bend === undefined ? 1.25 : link.tested ? 1.55 + Math.min(1, link.needed) : 2.4
    })
    paths.set(link, {path, extra: bend === undefined})
  }

  for (const [id, button] of buttons) {
    const p = layout.placed.get(id)
    button.hidden = !p
    if (!p) continue
    button.style.left = p.x + 'px'
    button.style.top = p.y + 'px'
    button.className = ['part', nodes.get(id).kind, p.index < 0 ? 'extra' : p.anchor,
      p.index === 0 ? 'source' : ''].join(' ')
    button.lastChild.hidden = expanded
  }
  updateParts()
}

// Follow tested paths only. A disconnected or unusable part has no demonstrated
// route from the push, even when the full set is visible.
function reachable() {
  const lit = new Set()
  if (mode === 'sober') return lit
  for (const node of data.nodes) {
    if (node.role !== 'later') lit.add(node.id)
    else if (mode !== 'held' && !node.unusable &&
      data.links.some(l => l.tested && l.to === node.id && lit.has(l.from))) lit.add(node.id)
  }
  return lit
}

function build(el, layer) {
  el.animate([{opacity: .16}, {opacity: getComputedStyle(el).opacity}], {
    duration: 250, delay: (layer - data.nodes[0].layer) * 56, fill: 'backwards'
  })
}

function updateParts(animate = false) {
  const lit = reachable()
  const near = new Set()
  const motion = animate && !media.matches
  for (const [link, {path, extra}] of paths) {
    const on = link.tested && lit.has(link.from) && lit.has(link.to)
    const local = selected === link.from || selected === link.to
    if (local) {
      near.add(link.from)
      near.add(link.to)
      path.parentNode.append(path)
    }
    const gradient = local ? 'focus' : on ? 'active' : 'sleep'
    path.setAttribute('stroke', 'url(#' + gradient + ')')
    path.style.opacity = local ? 1 : selected ? (extra ? .05 : .19) : extra ? .21 : on ? 1 : .83
    if (motion && on) build(path, nodes.get(link.to).layer)
  }
  for (const [id, button] of buttons) {
    if (button.hidden) continue
    const node = nodes.get(id)
    button.classList.toggle('live', lit.has(id))
    button.classList.toggle('near', near.has(id))
    button.classList.toggle('dim', Boolean(selected && !near.has(id)))
    button.setAttribute('aria-pressed', selected === id)
    const state = lit.has(id) ? 'active' : mode === 'held' ? 'held still' : mode === 'sober' ? 'at rest' : 'no confirmed path'
    button.setAttribute('aria-label', `${partName(node)}, layer ${node.layer + 1}, ${state}`)
    if (motion && lit.has(id)) build(button, node.layer)
  }
  $('#hint').hidden = Boolean(selected)
  $('#detail').hidden = !selected
  if (selected) describe(nodes.get(selected))
}

function describe(node) {
  $('#name').textContent = partName(node)
  $('#layer').textContent = 'Layer ' + (node.layer + 1)
  $('#lens').hidden = node.kind === 'head'
  const words = [...new Set(node.words.map(w => w.trim()))].slice(0, 4)
    .map(word => Object.hasOwn(data.english, word) ? `${word} (${data.english[word]})` : word)
  $('#words').textContent = node.kind === 'head' ? 'This attention head moves information between words.' :
    words.length ? words.join(' · ') : 'No words shown for this neuron.'
  const incoming = [...paths.keys()].filter(link => link.to === node.id)
  let loss
  if (node.role === 'source') loss = 'This is the neuron you turn up. Its individual links to the next layer weren’t tested.'
  else if (node.unusable) loss = 'The measurement for this part was unreliable.'
  else if (!incoming.length) loss = 'No incoming link was measured here.'
  else if (!incoming[0].tested) loss = `The link from ${partName(nodes.get(incoming[0].from))} wasn’t tested.`
  else {
    const losses = incoming.map((link, i) => {
      const percent = Math.round(link.needed * 1000) / 10
      const amount = link.needed >= 1 ? 'all of its signal' : percent + (i ? '%' : '% of its signal')
      return `${amount} without ${partName(nodes.get(link.from))}`
    })
    loss = 'It loses ' + losses.join(', or ') + '.'
  }
  $('#loss').textContent = loss
}

function select(id) {
  stopMotion()
  selected = selected === id ? null : id
  updateParts()
  if (selected) {
    const part = buttons.get(id).getBoundingClientRect()
    const card = $('#detail').getBoundingClientRect()
    if (part.bottom + 12 > card.top) window.scrollBy(0, part.bottom + 12 - card.top)
    else if (card.bottom > innerHeight) $('#detail').scrollIntoView({block: 'nearest'})
  }
}

function explain(title, paragraphs) {
  stopMotion()
  $('#info-title').textContent = title
  $('#explanation').replaceChildren()
  for (const text of paragraphs) {
    const p = document.createElement('p')
    p.textContent = text
    $('#explanation').append(p)
  }
  $('#info').showModal()
}

function setExpanded(value) {
  expanded = value
  if (!value && !mainParts.includes(selected)) selected = null
  $('#circuit').classList.toggle('expanded', value)
  $('#expand').setAttribute('aria-expanded', value)
  $('#expand').textContent = value ? `Show ${mainParts.length} parts` : `Show all ${nodes.size} parts`
  drawChart()
}

function setup(json) {
  data = json
  nodes = new Map(data.nodes.map(n => [n.id, n]))
  question = data.tests.sober.examples[0].question
  later = data.nodes.filter(n => n.role === 'later').length
  const first = data.nodes.filter(n => n.role === 'trunk').length
  $('#model').textContent = data.model.split('/').at(-1)
  $('#question').textContent = question
  $('#source').textContent = partName(data.nodes[0])
  $('#normal').textContent = 'Normally, “' + opening(data.tests.sober) + '”'
  $('#held').textContent = `Hold the ${later} later parts still`
  $('#held_random').textContent = `Hold ${later} random parts`
  $('#note').textContent = `Both hold tests used a fixed push to stand in for the first ${first} parts after ${partName(data.nodes[0])}.`

  for (const node of data.nodes) {
    const button = document.createElement('button')
    button.setAttribute('aria-controls', 'detail')
    button.title = `${partName(node)} · Layer ${node.layer + 1}`
    const label = document.createElement('span')
    label.className = 'label'
    label.textContent = partName(node)
    button.append(document.createElement('i'), label)
    button.onclick = event => {
      select(node.id)
      if (selected && event.detail === 0) $('#detail').focus({preventScroll: true})
    }
    buttons.set(node.id, button)
    $('#parts').append(button)
  }
  $('#turn').onclick = () => run(mode === 'sober' ? 'neuron' : 'sober')
  $('#held').onclick = () => run('held')
  $('#held_random').onclick = () => run('held_random')
  $('#expand').onclick = () => {
    setExpanded(!expanded)
    if (expanded && chart.getBoundingClientRect().top + chart.clientHeight * .4 > innerHeight) {
      $('.chart-head').scrollIntoView({block: 'start'})
    }
  }
  $('#about').onclick = () => explain('About this', [
    `These are recorded answers from ${$('#model').textContent}. You see the opening sentence for one question and the French count across all ${data.tests.sober.answers} answers.`,
    `Each curved line is one of the model’s ${data.layers} layers. We chose ${mainParts.length} of the ${nodes.size} parts by hand. A dotted line marks a link that wasn’t tested.`,
    `The later parts were needed for the switch to French, but the mapped parts aren’t the complete circuit. When only those parts could pass the change on, the result was ${count(data.tests.only)}.`,
    data.source
  ])
  $('#lens').onclick = () => explain('J-lens', [
    'J-lens translates what a neuron writes into words. They give a hint about what it does, but they can’t prove it.',
    data.lens
  ])
  $('#info .close').onclick = () => $('#info').close()
  function dismiss() {
    const button = buttons.get(selected)
    select(selected)
    button.focus({preventScroll: true})
  }
  $('#detail .close').onclick = dismiss
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && selected && !$('#info').open) dismiss()
  })
  $('#loading').hidden = true
  $('main').hidden = false
  setExpanded(false)
  run('sober')
  media.addEventListener('change', stopMotion)
  window.addEventListener('resize', drawChart)
}

fetch('../french.json').then(response => {
  if (!response.ok) throw new Error('Missing measurements')
  return response.json()
}).then(setup).catch(error => {
  console.error(error)
  $('main').hidden = true
  $('#loading').hidden = false
  $('#loading').textContent = 'The experiment couldn’t load. Check the connection and reload this page.'
})
