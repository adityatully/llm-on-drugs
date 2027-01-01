const $ = id => document.getElementById(id)
const phone = matchMedia('(max-width: 760px)')
const still = matchMedia('(prefers-reduced-motion: reduce)')
const svg = (tag, attributes, parent = $('paths')) => {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag)
  for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, value)
  parent.append(el)
  return el
}

// Coordinates as fractions of the drawing area. The two views share layer order.
const main = [
  ['b10 n400',     [.055, .61, 'below'], [.43, .08, 'right']],
  ['b11 n7347',    [.21, .45, 'above'],  [.54, .23, 'left']],
  ['b19 head 4',   [.41, .54, 'above'],  [.60, .415, 'left']],
  ['b20 n1112',    [.535, .73, 'below'], [.12, .55, 'right lower']],
  ['b24 head 27',  [.67, .43, 'above'],  [.58, .68, 'right']],
  ['b26 n3381',    [.81, .69, 'below'],  [.18, .805, 'right']],
  ['b30 n12111',   [.945, .24, 'below'], [.82, .93, 'left']]
]
// Endpoints plus a pair of cubic control points for each orientation.
const twigs = [
  [0, 1, [.12,.61, .14,.47], [.445,.14, .55,.13]],
  [1, 2, [.30,.42, .31,.62], [.63,.28, .66,.33]],
  [1, 3, [.28,.65, .36,.88], [.25,.33, .11,.40]],
  [2, 3, [.48,.52, .48,.72], [.48,.50, .23,.45]],
  [1, 4, [.39,-.14, .51,.36], [1.09,.29, .94,.48]],
  [2, 4, [.54,.53, .59,.44], [.65,.53, .61,.61]],
  [4, 5, [.73,.47, .72,.68], [.47,.76, .24,.69]],
  [4, 6, [.77,.51, .84,.18], [.69,.77, .84,.80]]
]
const primary = new Set(main.map(([id]) => id))
const label = n => (n.kind === 'neuron' ? 'Neuron ' : 'Head ') + n.index
const hint = n => n.words.find(w => /\p{Script=Latin}/u.test(w))?.trim()
const count = t => Math.round(t.answers * t.french / 100)
const metric = t => count(t) + ' of ' + t.answers + ' answers in French'
const firstLine = t => t.examples[0].text.match(/^[^.!?]+[.!?]/u)[0].replaceAll('**', '')
let data, nodes, focusLinks, later, source
let mode = 'sober', expanded = false, selected = null, built = false
let points, links, vertical, animations = []
const findings = new Set()

function isOn(n) {
  return mode !== 'sober' && !(mode === 'held' && n.role === 'later') && !n.unusable
}
function play(el, frames, duration, delay = 0) {
  if (!still.matches) animations.push(el.animate(frames, {duration, delay, fill: 'backwards', easing: 'ease-out'}))
}
function stop() {
  animations.forEach(a => a.cancel())
  animations = []
}
still.onchange = stop

// Use the recorded layer groups for the full view. Wrap wide layers onto
// two lines on small screens, keeping at least 44px between targets.
function positions() {
  const mobile = phone.matches
  $('garden').classList.toggle('full', expanded)
  const width = $('garden').clientWidth
  const result = new Map()
  if (expanded) {
    const layers = [...new Set(data.nodes.map(n => n.layer))].sort((a,b) => a-b)
    vertical = mobile || width < 72 + 56 * (layers.length - 1)
    const across = vertical ? width : 464
    const limit = Math.max(1, Math.floor(across / 44))
    let step = 0
    for (const layer of layers) {
      const row = data.nodes.filter(n => n.layer === layer)
      const lines = Math.ceil(row.length / limit)
      const perLine = Math.ceil(row.length / lines)
      for (let i = 0; i < row.length; i += perLine) {
        const group = row.slice(i, i + perLine)
        group.forEach((n, k) => {
          const u = 36 + step * (vertical ? 60 : (width - 72) / (layers.length - 1))
          const v = across / 2 + (k - (group.length - 1) / 2) * Math.min(70, across / group.length)
          result.set(n.id, vertical ? {x:v, y:u} : {x:u, y:v})
        })
        step++
      }
    }
    $('garden').style.height = (vertical ? step * 60 + 12 : across) + 'px'
  } else {
    $('garden').style.height = ''
    main.forEach(row => {
      const [x, y, side] = row[mobile ? 2 : 1]
      const center = mobile ? x * width : Math.max(56, Math.min(width - 56, x * width))
      result.set(row[0], {x: center, y: y * $('garden').clientHeight, side})
    })
  }
  return result
}

// Run each guide through its part. Interpolate skipped layers between
// the seven anchors, since the drawing gives close neighbors extra room.
function guides() {
  const down = phone.matches
  const span = down ? $('garden').clientWidth : $('garden').clientHeight
  const bend = down ? 12 : 21
  const anchors = main.map(([id]) => {
    const {x, y} = points.get(id)
    const t = (down ? x : y) / span
    return {layer: nodes.get(id).layer + 1, start: (down ? y : x) - 4*bend*t*(1-t)}
  })
  const xy = (u,v) => down ? [v,u] : [u,v]
  const group = svg('g', {fill:'none', stroke:'var(--guide)', 'stroke-width':1, opacity:.085})
  for (const [i, {layer, start}] of anchors.entries()) {
    const next = anchors[i+1]
    const steps = next ? next.layer - layer : 1
    for (let k = 0; k < steps; k++) {
      const u = k ? start + (next.start - start)*k/steps : start
      svg('path', {d:`M${xy(u,0)} Q${xy(u+2*bend,span/2)} ${xy(u,span)}`}, group)
    }
    if (![0,2,6].includes(i)) continue
    const [x,y] = xy(start, down ? 4 : 16)
    const number = svg('text', {x,y,'text-anchor':down ? 'start' : 'middle', dy:down ? '.34em' : 0})
    number.textContent = i === 0 ? 'Layer ' + layer : layer
  }
}

function curve(edge) {
  const a = points.get(edge.from), b = points.get(edge.to)
  if (!expanded) {
    const [x,y,u,v] = edge.bends[phone.matches ? 1 : 0]
    const w = $('garden').clientWidth, h = $('garden').clientHeight
    return [a, {x:x*w, y:y*h}, {x:u*w, y:v*h}, b]
  }
  const dx = vertical ? 0 : (b.x - a.x) * .48
  const dy = vertical ? (b.y - a.y) * .48 : 0
  return [a, {x:a.x+dx, y:a.y+dy}, {x:b.x-dx, y:b.y-dy}, b]
}

// Offset the two sides of a stem along its normals. Let the tip narrow
// to a fine edge, and use the same curve for the fine veins on its surface.
function stem([a,c,d,b], width) {
  const pair = (p, q) => Math.atan2(q.y-p.y, q.x-p.x)
  const angles = [pair(a,c), pair(a,d), pair(c,b), pair(d,b)]
  function side(k) {
    return [a,c,d,b].map((p,i) => {
      const r = k * [width, width*.87, width*.32, .55][i]
      return [p.x - Math.sin(angles[i])*r, p.y + Math.cos(angles[i])*r]
    })
  }
  const path = k => {
    const [p,q,r,s] = side(k)
    return `M${p} C${q} ${r} ${s}`
  }
  const [p,q,r,s] = side(-1)
  return {path, shape: path(1) + ` L${s} C${r} ${q} ${p}Z`}
}

function branch(edge, i, build) {
  const [a,c,d,b] = curve(edge)
  const own = selected && (edge.from === selected || edge.to === selected)
  const hot = edge.tested && isOn(nodes.get(edge.from)) && isOn(nodes.get(edge.to))
  const extra = expanded && !focusLinks.includes(edge)
  const opacity = own ? 1 : selected ? (extra ? .05 : .19) : extra ? .19 : 1
  const group = svg('g', {opacity})
  if (!edge.tested) {
    svg('path', {d:stem([a,c,d,b], 1).path(0), fill:'none', stroke:own ? 'var(--ink)' : 'var(--muted)',
      'stroke-width': extra ? 2 : 3, 'stroke-linecap':'round', 'stroke-dasharray':'0.1 9'}, group)
    return
  }
  const size = expanded ? 2.5 : phone.matches ? 3.8 : 6.6
  const {shape, path} = stem([a,c,d,b], 1 + size * Math.min(1, edge.needed))
  const t = k => depth(nodes.get(edge.from)) * (1 - k/2) + depth(nodes.get(edge.to)) * k/2
  const colors = [0,1,2].map(k => hot ? shade(t(k)) : `var(--rest${k+1})`)
  const gradient = svg('linearGradient', {id:'stem'+i, gradientUnits:'userSpaceOnUse',
    x1:a.x, y1:a.y, x2:b.x, y2:b.y}, group)
  colors.forEach((color,k) => svg('stop', {offset:k/2, style:'stop-color:' + color}, gradient))
  if (hot && !expanded) {
    const glow = svg('path', {d:shape, fill:'url(#stem'+i+')', style:'opacity:var(--glow)'}, group)
    glow.style.filter = 'blur(8px)'
  }
  svg('path', {d:shape, fill:'url(#stem'+i+')'}, group)
  const vein = (k, alpha, w) => svg('path', {d:path(k), opacity:alpha, fill:'none',
    stroke:hot ? 'var(--vein)' : 'var(--restvein)', 'stroke-width':w}, group)
  if (!expanded) {
    vein(-.88, .68, .85)
    vein(-.4, .43, .65)
    vein(1.7, .3, .7)
    vein(2.6, .17, .7)
  }
  if (own) vein(0, 1, 2)
  if (build && hot) play(group, [{opacity:0}, {opacity}], 360, delay(edge.from))
}

// Where a part sits between the first and the last layer shown, and its color there.
const depth = n => Math.min(1, (n.layer - source.layer) / (nodes.get(main.at(-1)[0]).layer - source.layer))
const shade = t => t < .5 ? `color-mix(in oklab, var(--d2) ${t*200}%, var(--d1))`
  : `color-mix(in oklab, var(--d3) ${t*200-100}%, var(--d2))`
const delay = id => (nodes.get(id).layer - source.layer) * 62
function paint(build = false) {
  $('paths').replaceChildren()
  if (!expanded) guides()
  const neighbors = new Set()
  links.forEach((edge, i) => {
    if (edge.from === selected) neighbors.add(edge.to)
    if (edge.to === selected) neighbors.add(edge.from)
    branch(edge, i, build)
  })
  for (const button of $('parts').children) {
    const id = button.dataset.id
    const n = nodes.get(id)
    const on = isOn(n)
    const held = mode === 'held' && n.role === 'later'
    button.setAttribute('aria-label', [button.querySelector('.word')?.textContent, label(n), 'layer ' + (n.layer+1),
      held ? 'held still' : on ? 'on' : n.unusable ? 'unmeasured' : 'off'].filter(Boolean).join(', '))
    button.setAttribute('aria-pressed', id === selected)
    if (id === selected) button.setAttribute('aria-describedby', 'part-info')
    else button.removeAttribute('aria-describedby')
    button.classList.toggle('lit', on)
    button.classList.toggle('neighbor', neighbors.has(id))
    button.classList.toggle('dim', !!selected && id !== selected && !neighbors.has(id))
    if (build && on) play(button.firstElementChild,
      [{opacity:0}, {}], 340, delay(id))
  }
}

function layout() {
  stop()
  const focusId = document.activeElement.dataset.id
  points = positions()
  links = expanded ? [...data.links.filter(e => !focusLinks.includes(e)), ...focusLinks] : focusLinks
  $('parts').replaceChildren()
  for (const [id, {x,y,side}] of points) {
    const n = nodes.get(id)
    const button = document.createElement('button')
    button.className = 'part ' + n.kind + ' ' + n.role + (primary.has(id) ? '' : ' extra')
    button.style.left = x + 'px'
    button.style.top = y + 'px'
    button.dataset.id = id
    button.style.setProperty('--lit', shade(depth(n)))
    button.setAttribute('aria-controls','detail')
    const bud = document.createElement('span')
    bud.className = 'bud'
    button.append(bud)
    if (side) {
      const title = document.createElement('span')
      title.className = 'label ' + side
      if (n.kind === 'neuron') {
        const word = document.createElement('span')
        word.className = 'word'
        word.textContent = hint(n)
        title.append(word)
      }
      title.append(label(n))
      button.append(title)
    }
    button.onclick = () => select(id === selected ? null : id)
    $('parts').append(button)
    if (focusId === id) button.focus({preventScroll:true})
  }
  $('expand').setAttribute('aria-expanded', expanded)
  $('expand').querySelector('span').textContent = expanded ? 'Show ' + main.length + ' parts' : 'Show all ' + nodes.size + ' parts'
  paint()
}

function loss(n) {
  if (n === source) return 'This is the neuron we turn up. Its direct effect on the next layer was not tested.'
  if (n.unusable) return 'There was no usable reading for this part.'
  const incoming = links.filter(edge => edge.to === n.id)
  if (!incoming.length) return 'No incoming link was measured for this part.'
  if (!incoming[0].tested) return 'The link from ' + label(source) + ' was not tested.'
  const from = e => label(nodes.get(e.from))
  const amount = e => e.needed >= 1 ? 'all' : Math.round(100 * e.needed) + '%'
  if (incoming.length <= 2) {
    return incoming.map(e => 'Without ' + from(e) + ', it loses ' + amount(e) + ' of its signal.').join(' ')
  }
  return 'Signal lost with one part removed at a time — ' +
    incoming.map(e => from(e) + ' (' + amount(e) + ')').join(', ') + '.'
}

function explain(open) {
  $('definition').hidden = !open
  $('lens').setAttribute('aria-expanded', open)
}

function showDetail(id) {
  selected = id
  document.querySelector('.key').hidden = !!id
  $('detail').hidden = !id
  const n = nodes.get(id)
  // Keep a single explanation next to the words, even on a tall phone map.
  const reading = n?.kind === 'neuron' && !n.words_hidden
  $(reading ? 'words' : 'expand').before($('lens'))
  $(reading ? 'close' : 'garden').before($('definition'))
  if (!id) return
  $('name').textContent = label(n)
  $('layer').textContent = 'Layer ' + (n.layer + 1)
  const sample = n.words.slice(0, 5).map(w => {
    const translation = data.english[w.trim()]
    return translation ? w + ' (' + translation + ')' : w
  })
  $('words').textContent = n.kind === 'head' ? 'Moves information between words.' :
    n.words_hidden ? 'Words hidden in the recording.' : sample.join(' · ')
  $('loss').textContent = loss(n)
}

function select(id) {
  stop()
  showDetail(id)
  paint()
  if (!id) return
  if (expanded) {
    const part = $('parts').querySelector('[aria-pressed=true]')
    const overlap = part.getBoundingClientRect().bottom + 10 - $('detail').getBoundingClientRect().top
    if (overlap > 0) window.scrollBy(0, overlap)
  } else {
    $('detail').scrollIntoView({block:'nearest'})
  }
}

function closePart() {
  const button = $('parts').querySelector('[aria-pressed=true]')
  select(null)
  button?.focus()
}

function record(key) {
  if (key === 'sober' || findings.has(key)) return
  findings.add(key)
  const row = document.createElement('li')
  const condition = document.createElement('span')
  condition.textContent = {
    neuron: label(source) + ' turned up',
    held: later + ' later parts held still',
    held_random: later + ' random parts held still'
  }[key]
  const result = document.createElement('span')
  result.textContent = metric(data.tests[key])
  const excerpt = document.createElement('span')
  excerpt.className = 'excerpt'
  excerpt.lang = data.tests[key].french === 100 ? 'fr' : 'en'
  excerpt.textContent = firstLine(data.tests[key])
  row.append(condition, result, excerpt)
  $('results').append(row)
}

function change(key) {
  stop()
  showDetail(null)
  const t = data.tests[key]
  const normal = key === 'sober'
  const answer = $('answer')
  const prev = $('previous')
  prev.textContent = answer.textContent
  prev.lang = answer.lang
  prev.className = answer.className
  mode = key
  document.body.classList.toggle('push', !normal)
  $('turn').querySelector('span').textContent = normal ? 'Turn up one neuron' : 'Back to normal'
  answer.textContent = firstLine(t)
  answer.lang = t.french === 100 ? 'fr' : 'en'
  answer.classList.toggle('short', key === 'neuron')
  document.body.classList.toggle('french', answer.lang === 'fr')
  document.title = $('why').textContent = normal ? 'What happens inside?' :
    answer.lang === 'fr' ? 'Why French?' : 'Where did it stop?'
  $('activation').hidden = !normal
  const condition = key === 'held' ? 'later' : 'random'
  const held = key.startsWith('held')
  $('count').textContent = metric(t) + (held ? ' with ' + later + ' ' + condition + ' parts held still' : '')
  $('baseline').textContent = normal ? data.model.split('/').at(-1) : 'Normally, “' + firstLine(data.tests.sober) + '”'
  $('plot').replaceChildren()
  for (let i = 0; i < t.answers; i++) {
    const mark = document.createElement('i')
    if (i < count(t)) mark.className = 'lit'
    $('plot').append(mark)
  }
  for (const test of ['held','held_random']) $(test).setAttribute('aria-pressed', test === key)
  if (prev.textContent && prev.textContent !== answer.textContent) {
    play(prev, [{opacity:1}, {opacity:0}], 180)
    play(answer, [{opacity:0}, {opacity:1}], 295)
  }
  const build = !built && !normal
  if (build) built = true
  paint(build)
  record(key)
  if (held && answer.getBoundingClientRect().top < 0) {
    document.querySelector('.findings').scrollIntoView({block:'nearest'})
  }
}

function start(raw) {
  data = raw
  nodes = new Map(data.nodes.map(n => [n.id,n]))
  source = data.nodes.find(n => n.role === 'source')
  later = data.nodes.filter(n => n.role === 'later').length
  const first = data.nodes.filter(n => n.role === 'trunk').length
  focusLinks = twigs.map(([i,j,...bends]) => {
    const edge = data.links.find(e => e.from === main[i][0] && e.to === main[j][0])
    edge.bends = bends
    return edge
  })
  const {sober, only, drug} = data.tests
  $('question').textContent = sober.examples[0].question
  $('source').textContent = label(source)
  $('held').textContent = 'Hold the ' + later + ' later parts still'
  $('held_random').textContent = 'Hold ' + later + ' random parts'
  const trunk = data.nodes.find(n => n.role === 'trunk')
  $('note').textContent = 'Both tests used a fixed push to stand in for the first ' + first + ' parts in layer ' + (trunk.layer + 1) + '.'
  $('model').textContent = 'These are recorded answers from ' + data.model.split('/').at(-1) +
    '. Each example shows the opening sentence. The fixed push alone gave ' + metric(drug) + '.'
  $('choice').textContent = 'We chose ' + main.length + ' of the ' + nodes.size +
    ' parts by hand. Thicker branches mean the receiving part lost more signal when the sending part was held still.'
  $('only').textContent = 'The ' + later + ' later parts were needed as a group in this test. They are not the complete circuit. Letting only those parts change gave ' + metric(only) + '.'
  $('credit').textContent = data.source
  $('turn').onclick = () => change(mode === 'sober' ? 'neuron' : 'sober')
  $('expand').onclick = () => {
    showDetail(null)
    expanded = !expanded
    layout()
  }
  $('lens').onclick = () => {
    explain($('definition').hidden)
    if (!$('definition').hidden) $('definition').scrollIntoView({block:'nearest'})
  }
  $('close').onclick = closePart
  for (const test of ['held','held_random']) $(test).onclick = () => change(test)
  document.addEventListener('keydown', e => {
    if (e.key !== 'Escape') return
    if (!$('definition').hidden) explain(false)
    else if (selected) closePart()
  })
  document.querySelector('main').hidden = false
  const pick = name => {
    document.documentElement.dataset.theme = name
    for (const b of $('themes').children) b.setAttribute('aria-pressed', b.value === name)
  }
  for (const b of $('themes').children) b.onclick = () => {
    pick(b.value)
    history.replaceState(null, '', '?theme=' + b.value)
  }
  const wanted = new URLSearchParams(location.search).get('theme')
  pick([...$('themes').children].some(b => b.value === wanted) ? wanted : 'evening')
  layout()
  change('sober')
  $('loading').hidden = true
  let lastWidth = document.documentElement.clientWidth
  window.addEventListener('resize', () => {
    if (document.documentElement.clientWidth === lastWidth) return
    lastWidth = document.documentElement.clientWidth
    layout()
  })
}
fetch('../french.json')
  .then(r => r.json())
  .then(start)
  .catch(error => {
    console.error(error)
    $('loading').textContent = 'Couldn’t load this experiment. Please reload the page.'
  })
