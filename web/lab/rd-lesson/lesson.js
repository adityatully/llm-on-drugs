import {read, name, layer, label} from './case.js'
import {picture} from './light.js'

const $ = selector => document.querySelector(selector)
const screens = [...document.querySelectorAll('section')]
const modal = $('dialog')
function add(parent, tag, text) {
  const el = document.createElement(tag)
  el.textContent = text
  parent.append(el)
  return el
}

function explain(title, ...lines) {
  $('#name').textContent = title
  $('#copy').replaceChildren()
  for (const line of lines) add($('#copy'), 'p', line)
  modal.showModal()
  modal.scrollTop = 0
}

async function start() {
  const response = await fetch('../french.json')
  if (!response.ok) throw Error('Could not load the experiment')
  const data = await response.json()
  const {answers, count, question, source, first, later, route} = read(data)
  $('#model').textContent = data.model.split('/').at(-1)
  // Qwen3-8B MLP width, docs/drugs.md. The recording supplies layer count.
  $('#count').textContent = 'Inside are ' + (12288 * data.layers).toLocaleString('en-US') + ' neurons'
  $('#question').setAttribute('aria-label',question)
  for (const word of question.split(/\s+|(?=\?)/)) add($('#question'), 'span', word)
  for (const word of source.words.slice(0, 3)) add($('#words'), 'span', word.trim())
  $('#orb').style.setProperty('--effect', (data.tests.neuron.french - data.tests.sober.french) / 100)
  $('#result').textContent = count('neuron') + ' answers came back in French.'
  $('#hold').textContent = 'Hold ' + later + ' parts still and see if the French goes away.'
  const lens = 'The J-lens translates what a neuron writes into words. They hint at what it might do, but they can’t prove it.'
  for (const button of document.querySelectorAll('.lens')) {
    button.onclick = () => explain('J-lens', lens,
      name(source) + ' in layer ' + (source.layer+1) + ' has these top results in order.',
      source.words.slice(0,3).map(w => data.english[w] ? w + ' (' + data.english[w] + ')' : w).join(' · '),
      'On the path we show the first result with at least two Latin letters.',
      data.lens)
  }
  $('#details').onclick = () => explain('The experiment',
    'These are recorded answers. We show the first sentence of each reply to the same question. Blue light means English and peach means French. The ribbons in the answers illustrate the words forming.',
    'Before the drug, ' + count('sober') + ' answers were in French. With ' + name(source).toLowerCase() + ' in layer ' + (source.layer+1) + ' turned up, ' + count('neuron') + ' were. The circle grows with the change in the share of French answers.',
    'The faint dots are a sample of neurons across ' + data.layers + ' layers. They show where neurons sit, without measuring their activity.',
    'The links from the original neuron to the first ' + first + ' parts that reacted were not tested. We leave them out. For the path we ranked tested pairs of links from a first responding neuron through an attention head to another neuron.',
    'We removed each input separately and measured how much of the next part’s reaction disappeared. We capped each share at 100% and multiplied the two shares to pick the strongest path. Denser light means a bigger share. Each part is sized by its strongest link on this path. Color moves from pink to gold in later layers.',
    'For the hold tests, a fixed push stood in for what the first ' + first + ' parts wrote. That push alone gave ' + count('drug') + ' replies in French.',
    'We held ' + later + ' traced parts at their usual values. ' + count('held') + ' replies were in French. Holding as many random parts gave ' + count('held_random') + '.',
    'The traced parts were needed as a group, but the circuit is incomplete. When only those parts could react, ' + count('only') + ' replies were in French.',
    data.source)

  const targets = route.parts.map((n, i) => {
    const button = add($('#route'), 'button', '')
    button.className = 'part ' + n.kind
    const size = i === 1 ? Math.max(...route.shares) : route.shares[i / 2]
    button.style.setProperty('--size', 'min(' + (10 + size * 8) + 'vw,' + (6 + size * 6) + 'vh)')
    // Same layer ramp as the shader.
    const t = (n.layer - route.parts[0].layer) / (route.parts[2].layer - route.parts[0].layer)
    button.style.setProperty('--color', 'rgb(255 ' + (100+102*t) + ' ' + (160-54*t) + ')')
    add(button, 'span', '').className = 'shape'
    const title = add(button, 'span', label(n))
    title.className = 'label'
    add(title, 'small', layer(n))
    button.setAttribute('aria-label', name(n) + ', ' + layer(n))
    button.onclick = () => {
      const notes = n.kind === 'head' ? ['An attention head moves information between words.'] :
        ['J-lens words include ' + n.words.slice(0, 4).map(w => w.trim()).join(', ') + '.', lens]
      for (const e of route.links.filter(e => e.from === n.id || e.to === n.id)) {
        const from = route.parts.find(p => p.id === e.from)
        const to = route.parts.find(p => p.id === e.to)
        notes.push('Taking away the input from ' + name(from).toLowerCase() + ' reduced the reaction of ' +
          name(to).toLowerCase() + ' by ' + +(100 * e.needed).toFixed(1) + '%.')
        if (e.needed > 1) notes.push('A drop over 100% means the reaction went past its starting point.')
      }
      explain(name(n) + ' · ' + layer(n), ...notes)
    }
    return button
  })

  let page = 0
  let held = false
  const image = picture($('canvas'), $('#ink'), answers, route, targets, data.layers)
  const dots = screens.map((s, i) => {
    const button = add($('#steps'), 'button', '')
    button.setAttribute('aria-label', s.querySelector('h1').textContent)
    button.onclick = () => show(i)
    return button
  })
  function show(i) {
    if (i < 0 || i >= screens.length) return
    const active = document.activeElement
    screens[3].classList.toggle('reveal', i === 3 && page === 2 && image.animated())
    page = i
    screens.forEach((s,j) => {
      s.inert = i !== j
      s.classList.toggle('active', i === j)
      if (i === j) dots[j].setAttribute('aria-current', 'step')
      else dots[j].removeAttribute('aria-current')
    })
    $('#spoken').textContent = screens[i].querySelector('h1').textContent +
      (i === 0 ? '. ' + question + ' ' + answers[0] : i === 3 ? '. ' + answers[1] : '')
    $('#back').disabled = i === 0
    $('#next').hidden = i === 5
    $('#explore').hidden = i !== 5
    if (active === $('#next') && i === 5) dots[i].focus({preventScroll:true})
    if (active === $('#back') && i === 0) $('#next').focus()
    if (active.closest('section')?.inert || (active === $('#explore') && i !== 5)) dots[i].focus({preventScroll:true})
    image.move(i, held)
  }
  function hold(value) {
    held = value
    $('#held').setAttribute('aria-pressed', held)
    $('#random').setAttribute('aria-pressed', !held)
    const result = count(held ? 'held' : 'held_random') + ' answers in French'
    $('#outcome').textContent = result
    add($('#outcome'), 'span', '. ' + answers[held ? 3 : 2]).className = 'sr'
    image.move(page, held)
  }
  $('#held').onclick = () => hold(true)
  $('#random').onclick = () => hold(false)
  $('#back').onclick = () => show(page - 1)
  $('#next').onclick = () => show(page + 1)
  document.addEventListener('keydown', e => {
    if (modal.open || e.altKey || e.metaKey || e.ctrlKey) return
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault()
      const forward = e.key === 'ArrowRight'
      if (e.target.closest('#switch') && page === 5) {
        hold(!forward)
        $(forward ? '#random' : '#held').focus()
      } else show(page + (forward ? 1 : -1))
    }
  })
  let touch
  document.addEventListener('touchstart', e => {
    touch = !modal.open && e.touches.length === 1 ? e.touches[0] : null
  }, {passive:true})
  document.addEventListener('touchend', e => {
    if (!touch || modal.open) return
    const dx = e.changedTouches[0].clientX - touch.clientX
    const dy = e.changedTouches[0].clientY - touch.clientY
    touch = null
    if (Math.abs(dx) > Math.max(44, Math.abs(dy)*1.5)) show(page + (dx < 0 ? 1 : -1))
  })
  hold(false)
  show(0)
  $('nav').hidden = false
}

start().catch(err => {
  console.error(err)
  explain('Lesson unavailable', 'Please load the lesson through the lab server and refresh the page.')
})
