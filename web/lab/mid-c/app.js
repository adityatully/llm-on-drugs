const byId = id => document.getElementById(id)
const main = document.querySelector('main')
const circuit = byId('circuit')
const plot = byId('plot')
const answer = byId('answer')
const detail = byId('detail')
const phone = matchMedia('(max-width: 1023px)')
const reduced = matchMedia('(prefers-reduced-motion: reduce)')

// Coordinates along the reading direction increase with layer. The featured
// drawing makes room for captions. The full drawing uses one lane per layer.
const featured = [
  'b10 n400', 'b11 n7347', 'b19 head 4', 'b20 n1112',
  'b24 head 27', 'b26 n3381', 'b30 n12111'
]
const pairs = ['01', '12', '13', '23', '14', '24', '45', '46']
const desktop = [
  [.08, 238, 'below'], [.23, 238, 'above'], [.409, 238, 'below'],
  [.46, 112, 'right'], [.634, 214, 'above'], [.712, 52, 'right'], [.851, 52, 'right']
]
const vertical = [
  [.16, 38, 'right'], [.16, 132, 'right'], [.40, 231, 'right'],
  [.108, 326, 'right'], [.54, 427, 'left'], [.16, 520, 'right'], [.54, 612, 'right']
]

function positionParts(nodes, width, mobile, all) {
  const points = new Map()
  if (!all) {
    featured.forEach((id, i) => {
      const [fraction, y, side] = (mobile ? vertical : desktop)[i]
      points.set(id, {x: width * fraction, y, side})
    })
    return {points, height: mobile ? 656 : 373}
  }

  const layers = [...new Set(nodes.map(n => n.layer))].sort((a, b) => a - b)
  const slots = mobile ? Math.max(1, Math.floor(width / 46)) : 8
  let row = 0
  for (const layer of layers) {
    const group = nodes.filter(n => n.layer === layer)
    const primary = group.find(n => featured.includes(n.id))
    for (let start = 0; start < group.length; start += slots) {
      const lane = group.slice(start, start + slots)
      const step = mobile ? 54 : (width - 48) / (layers.length - 1)
      const along = 24 + row++ * step
      const across = mobile ? width : 416
      const place = (node, cross) => points.set(node.id, mobile ? {x: cross, y: along} : {x: along, y: cross})
      // Keep the silhouette of the featured path. Fill the other slots
      // around it, reserving at least 44px for each button.
      const gap = across / slots
      const available = Array.from({length: slots}, (_, i) => (i + .5) * gap)
      if (primary) {
        const i = featured.indexOf(primary.id)
        const anchor = mobile ? vertical[i][0] * width : desktop[i][1]
        const slot = Math.min(slots - 1, Math.floor(anchor / gap))
        place(primary, available.splice(slot, 1)[0])
      }
      const others = lane.filter(n => n !== primary)
      others.forEach((n, i) => place(n, available[Math.floor((i + .5) * available.length / others.length)]))
    }
  }
  return {points, height: mobile ? row * 54 : 416}
}

function wire(a, b, pair, mobile, all, width) {
  const start = `M ${a.x} ${a.y}`
  const end = `${b.x} ${b.y}`
  if (pair === '14') {
    // The outside arc passes around Head 4, leaving the triangle clear.
    if (all && mobile) return `${start} C ${width} ${a.y} ${width} ${b.y} ${end}`
    if (mobile) return `${start} C ${a.x} 213 ${width * .91} 148 ${width * .91} 275 S ${b.x} 372 ${end}`
    return `${start} C ${a.x} 388 ${b.x} 388 ${end}`
  }
  // Same-layer connections need to clear the buttons between their ends.
  if (all && mobile && a.y === b.y) return `${start} C ${a.x} ${a.y - 40} ${b.x} ${b.y - 40} ${end}`
  if (all && !mobile && a.x === b.x) return `${start} C ${a.x - 40} ${a.y} ${b.x - 40} ${b.y} ${end}`
  if (!all && !mobile && pair.startsWith('4')) {
    return `${start} C ${a.x + (b.x - a.x) * .65} ${a.y} ${b.x} ${b.y + 78} ${end}`
  }
  if (!all && mobile && pair === '24') {
    return `${start} C ${a.x} 295 ${width * 1.05} 300 ${end}`
  }
  const x = (a.x + b.x) / 2
  const y = (a.y + b.y) / 2
  return mobile ? `${start} C ${a.x} ${y} ${b.x} ${y} ${end}`
    : `${start} C ${x} ${a.y} ${x} ${b.y} ${end}`
}

function element(tag, text) {
  const el = document.createElement(tag)
  el.textContent = text
  return el
}
function nameOf(n) {
  return `${n.kind === 'neuron' ? 'Neuron' : 'Head'} ${n.index}`
}
function count(test) {
  return `${Math.round(test.answers * test.french / 100)} of ${test.answers} answers in French`
}
function sentence(test, question) {
  const example = test.examples.find(e => e.question === question)
  return example.text.replaceAll('**', '').match(/^.*?[.!?](?=\s|$)/u)[0]
}

async function start() {
  const response = await fetch('../french.json')
  if (!response.ok) throw Error(response.statusText)
  const {tests, nodes, links, english, source, model} = await response.json()
  const parts = new Map(nodes.map(n => [n.id, n]))
  const later = nodes.filter(n => n.role === 'later').length
  const first = nodes.filter(n => n.role === 'trunk').length
  const question = tests.sober.examples[0].question
  const normal = sentence(tests.sober, question)
  const neuron = nameOf(parts.get(featured[0]))
  const cases = {
    sober: 'Normal',
    neuron: `${neuron} turned up`,
    held: `${later} later parts held still`,
    held_random: `${later} random parts held still`
  }
  const seen = new Set()
  let state = 'sober'
  let selected = null
  let all = false
  let built = false

  byId('model').textContent = model.split('/').at(-1)
  byId('question').textContent = question
  byId('source').textContent = neuron
  byId('normal').textContent = normal
  byId('held').textContent = `Hold the ${later} later parts still`
  byId('held_random').textContent = `Hold ${later} random parts`
  byId('method').textContent = `Both hold tests used a fixed push to stand in for the first ${first} parts after ${neuron}.`
  byId('about').textContent = `We chose ${featured.length} parts by hand from ${nodes.length}. The ${later} later parts were needed as a group. The circuit extends beyond them. Keeping only those ${later} parts gave ${count(tests.only)}. The large answers are the opening sentences of recorded replies. The words beside neurons are J-lens hints. Thicker lines show greater signal loss.`
  byId('credit').textContent = source

  const buttons = new Map()
  const edges = []
  for (const n of nodes) {
    const button = document.createElement('button')
    const index = featured.indexOf(n.id)
    button.className = `node ${n.kind} ${n.role}`
    button.classList.toggle('extra', index < 0)
    button.setAttribute('aria-controls', 'detail')
    button.append(element('span', ''))
    button.firstChild.className = 'shape'
    if (index >= 0) {
      const words = n.words.slice(0, 2).map(w => english[w.trim()] ?? w.trim())
      const caption = element('span', words.join(' · ') || nameOf(n))
      if (words.length) caption.append(element('small', nameOf(n)))
      caption.className = 'caption'
      button.append(caption)
    }
    button.addEventListener('click', () => inspect(selected === n.id ? null : n.id))
    button.addEventListener('focus', () => {
      if (phone.matches && selected && button.matches(':focus-visible')) reveal(button)
    })
    buttons.set(n.id, button)
    byId('parts').append(button)
  }
  for (const link of links) {
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path')
    const pair = `${featured.indexOf(link.from)}${featured.indexOf(link.to)}`
    const extra = !pairs.includes(pair)
    path.classList.add('edge')
    path.classList.toggle('extra', extra)
    path.classList.toggle('dotted', !link.tested)
    if (link.tested) path.setAttribute('stroke-width', (extra ? .6 : 1.35) + Math.min(1, link.needed) * (extra ? 1 : 4.5))
    edges.push({...link, path, pair, extra})
    byId('edges').append(path)
  }

  function layout() {
    const width = plot.clientWidth
    const {points, height} = positionParts(nodes, width, phone.matches, all)
    plot.style.height = `${height}px`
    for (const [id, button] of buttons) {
      const point = points.get(id)
      button.hidden = !point
      if (!point) continue
      button.style.left = `${point.x}px`
      button.style.top = `${point.y}px`
      button.classList.remove('left', 'right', 'above', 'below')
      if (point.side) button.classList.add(point.side)
      const caption = button.querySelector('.caption')
      if (caption) caption.hidden = all
    }
    for (const {from, to, path, pair, extra} of edges) {
      path.style.display = !all && extra ? 'none' : ''
      if (all || !extra) path.setAttribute('d', wire(points.get(from), points.get(to), pair, phone.matches, all, width))
    }
    byId('expand').setAttribute('aria-expanded', all)
    byId('expand').textContent = all ? `Show ${featured.length} parts` : `Show all ${nodes.length} parts`
    fitAnswer()
  }

  function active(node) {
    return state !== 'sober' && !node.unusable && !(state === 'held' && node.role === 'later')
  }
  function light() {
    const nearby = new Set()
    for (const edge of edges) {
      if (!all && edge.extra) continue
      const {from, to, path} = edge
      const own = from === selected || to === selected
      if (own) { nearby.add(from); nearby.add(to) }
      path.classList.toggle('on', active(parts.get(from)) && active(parts.get(to)))
      path.classList.toggle('dim', !!selected && !own)
      path.classList.toggle('focus', own)
    }
    for (const n of nodes) {
      const button = buttons.get(n.id)
      const chosen = selected === n.id
      button.classList.toggle('on', active(n))
      button.classList.toggle('selected', chosen)
      button.classList.toggle('related', nearby.has(n.id))
      button.classList.toggle('dim', !!selected && !chosen && !nearby.has(n.id))
      button.setAttribute('aria-expanded', chosen)
      button.setAttribute('aria-describedby', chosen ? 'words loss' : '')
      const status = state === 'held' && n.role === 'later' ? 'held still' : active(n) ? 'on' : 'off'
      button.setAttribute('aria-label', `${nameOf(n)}, layer ${n.layer + 1}, ${status}`)
    }
  }

  function reveal(button) {
    const target = button.getBoundingClientRect()
    const top = detail.getBoundingClientRect().top
    if (target.bottom + 12 > top) window.scrollBy(0, target.bottom + 12 - top)
  }

  function inspect(id) {
    finishMotion()
    selected = id
    light()
    detail.hidden = !id
    byId('explanation').hidden = true
    byId('lens').setAttribute('aria-expanded', false)
    if (!id) return
    const n = parts.get(id)
    byId('layer').textContent = `Layer ${n.layer + 1}`
    byId('part').textContent = nameOf(n)
    byId('lens').hidden = n.kind === 'head'
    byId('words').textContent = n.kind === 'head' ? 'An attention head moves information between words.'
      : [...new Set(n.words.map(w => w.trim()))].join(' · ')
    const loss = byId('loss')
    loss.replaceChildren()
    const incoming = edges.filter(e => e.to === id && (all || !e.extra))
    if (n.role === 'source') loss.textContent = 'This is the neuron you turn up. The map starts here.'
    else if (!incoming.length || n.unusable) loss.textContent = 'No reliable signal loss is available for this part.'
    else for (const edge of incoming) {
      const sender = parts.get(edge.from)
      const parent = nameOf(sender) + (all ? ` in layer ${sender.layer + 1}` : '')
      const amount = edge.needed >= 1 ? 'all of its signal' : `${Math.round(edge.needed * 100)}% of its signal`
      loss.append(element('p', edge.tested ? `Without ${parent}, it loses ${amount}.` : `The link from ${parent} wasn’t tested.`))
    }
    if (phone.matches) {
      detail.scrollTop = 0
      reveal(buttons.get(id))
    } else detail.scrollIntoView({block: 'nearest'})
  }

  // Measure the actual typeface after it loads and also fit the fallback.
  function fitAnswer() {
    const current = answer.lastElementChild
    if (!current) return
    const text = sentence(tests[state], question)
    const words = text.split(' ')
    const lines = text === normal || state === 'held'
      ? (phone.matches ? [words.slice(0, 2), words.slice(2, 4), words.slice(4)] : [words.slice(0, 2), words.slice(2)])
      : state === 'held_random' ? [words.slice(0, 2), words.slice(2)] : [words]
    current.replaceChildren(...lines.map(line => element('span', line.join(' '))))
    current.style.fontSize = '100px'
    const scale = Math.min(answer.clientWidth / current.offsetWidth, answer.clientHeight / current.offsetHeight)
    current.style.fontSize = `${Math.floor(98 * scale)}px`
  }

  function finishMotion() {
    for (const animation of main.getAnimations({subtree: true})) animation.cancel()
    for (const child of answer.querySelectorAll('[aria-hidden]')) child.remove()
  }
  function show(next, record = true) {
    inspect(null)
    state = next
    const normalState = state === 'sober'
    const old = answer.lastElementChild
    const current = element('div', '')
    current.className = 'sentence'
    current.lang = tests[state].french ? 'fr' : 'en'
    if (old) old.setAttribute('aria-hidden', true)
    answer.append(current)
    fitAnswer()
    byId('turn').classList.toggle('on', !normalState)
    byId('action').textContent = normalState ? 'Turn up one neuron' : 'Back to normal'
    byId('compare').hidden = normalState
    byId('condition').hidden = state !== 'held' && state !== 'held_random'
    byId('condition').textContent = byId('condition').hidden ? '' : cases[state]
    byId('count').textContent = count(tests[state])
    for (const id of ['held', 'held_random']) byId(id).setAttribute('aria-pressed', state === id)
    light()
    if (old && !reduced.matches) {
      old.animate([{opacity: 1}, {opacity: 0}], 220).onfinish = () => old.remove()
      current.animate([{opacity: 0}, {opacity: 1}], 285)
    } else old?.remove()
    if (state === 'neuron' && !built) {
      built = true
      if (!reduced.matches) {
        const rise = (target, node) => target.animate([{opacity: .1, offset: 0}, {}], {
          delay: (node.layer - parts.get(featured[0]).layer) * 55, duration: 260, fill: 'backwards'
        })
        for (const n of nodes) {
          const button = buttons.get(n.id)
          if (!button.hidden && active(n)) rise(button.firstChild, n)
        }
        for (const e of edges) {
          if (e.tested && (all || !e.extra)) rise(e.path, parts.get(e.to))
        }
      }
    }
    if (record && !seen.has(state)) {
      seen.add(state)
      const line = element('li', cases[state])
      line.append(element('span', count(tests[state])))
      byId('findings').append(line)
    }
  }

  byId('turn').onclick = () => show(state === 'sober' ? 'neuron' : 'sober')
  for (const id of ['held', 'held_random']) {
    byId(id).onclick = () => {
      show(id)
      // On short screens the controls are below the result.
      if (answer.getBoundingClientRect().top < 0) main.scrollIntoView({block: 'start'})
    }
  }
  byId('expand').onclick = () => {
    inspect(null)
    all = !all
    circuit.classList.toggle('expanded', all)
    layout()
    light()
  }
  byId('lens').onclick = () => {
    const explanation = byId('explanation')
    explanation.hidden = !explanation.hidden
    byId('lens').setAttribute('aria-expanded', !explanation.hidden)
    if (!explanation.hidden) explanation.scrollIntoView({block: 'nearest'})
  }
  function close() {
    const button = buttons.get(selected)
    inspect(null)
    button?.focus({preventScroll: true})
  }
  byId('close').onclick = close
  circuit.addEventListener('keydown', event => {
    if (event.key === 'Escape' && selected) close()
  })
  reduced.addEventListener('change', finishMotion)
  byId('loading').hidden = true
  main.hidden = false
  show('sober', false)
  layout()
  let previousWidth = plot.clientWidth
  new ResizeObserver(() => {
    if (previousWidth === plot.clientWidth) return
    previousWidth = plot.clientWidth
    layout()
  }).observe(plot)
  phone.addEventListener('change', layout)
  document.fonts.ready.then(fitAnswer)
}
start().catch(error => {
  console.error(error)
  main.hidden = true
  byId('loading').hidden = false
  byId('loading').textContent = 'Couldn’t load the recorded answers. Reload the page to try again.'
})
