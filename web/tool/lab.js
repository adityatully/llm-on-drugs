import {title, drugs, buildRecipe, encode, decode, describe, neuronName, pair, key, partName,
  fullName, nextTest, guidance, layout, visible, best, verdict, percent, tokenText, possiblePiece} from './logic.js'
import {connect} from './api.js'

const $ = id => document.getElementById(id)
const {element, draw, ink} = figure
const say = text => element('span', text, 'say')
function quote(text, entry) {
  const piece = entry.piece && text === entry.sober
  return element('q', tokenText(text,entry.before,entry.after,entry.sober) + (piece ? '…' : ''))
}
function focus(el, end = el) {
  if ($('lab').hidden) return
  el.focus({preventScroll:true})
  if (el.getBoundingClientRect().top < 0 || end.getBoundingClientRect().bottom > innerHeight)
    el.scrollIntoView({block:'start',behavior:matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'})
}
const message = (id, text) => { $(id).textContent = text }
const calibration = new Map()
let api, topic = '', active, run, trace, selected, parts, scanned
let tested

// Only the current job may publish tokens, progress, errors or results.
function cancel() {
  if (!active) return
  active.controller.abort()
  active.restore?.()
  message(active.status, '')
  active = null
  $('run').disabled = false
}
async function job(status, waiting, work) {
  if (!api) return message(status, 'The live model is offline.')
  cancel()
  const current = active = {controller:new AbortController(), status}
  if (status === 'finding') $('run').disabled = true
  message(status, api.waiting ? waiting : '')
  const call = async (name, body, receive) => {
    const data = await api.request(name, body, current.controller.signal, receive && ((...args) => {
      if (active === current) receive(...args)
    }))
    if (active !== current) throw Error('Cancelled')
    return data
  }
  try {
    await work(call, current)
    if (active === current) message(status, '')
  } catch (error) {
    if (active !== current) return
    current.restore?.()
    message(status, error instanceof TypeError ? 'The lab lost its connection. Please try again.' : error.message)
  } finally {
    if (active === current) { active = null; $('run').disabled = false }
  }
}

async function start() {
  message('connection','Checking for the live model…')
  try {
    api = await connect()
    message('connection',api.message)
    if (api.presets) fixedChoices()
    for (const opt of $('drug').options) opt.disabled = opt.value !== 'custom' && !api.drugs.includes(opt.value)
    $('run').disabled = false
    window.addEventListener('hashchange',openLink)
    if (!openLink()) {
      if (api.presets) choose(api.presets[0])
      else if (custom() && !picked().length) find('forget')
    }
  } catch {
    message('connection','The live model is offline. You can still explore the recorded experiment.')
  }
}

function fixedChoices() {
  for (const el of document.querySelectorAll('#prompt,#strength,#lookup input,#lookup button,#numbers input,#numbers button')) {
    el.disabled = true
    el.setAttribute('aria-describedby','connection')
    el.title = 'The live model is needed to change this.'
  }
  const questions = api.questions.length === 1 ? [] : api.questions
  $('examples').replaceChildren(...questions.map(q => {
    const b = element('button',q,'link')
    b.onclick = () => setPrompt(q)
    return b
  }))
  $('drug').replaceChildren(...api.drugs.map(name => new Option(title(name),name)))
  document.querySelector('.starters').replaceChildren(...api.presets.map(d => {
    const b = element('button',title(d.name),'link')
    b.onclick = () => { edit(); choose(d) }
    return b
  }))
  $('duration').hidden = true
}

function choose(d) {
  cancel()
  $('drug').value = d.name
  for (const b of $('examples').children) b.disabled = !api.hasQuestion(d.name,b.textContent)
  if (!api.hasQuestion(d.name,$('prompt').value)) $('prompt').value = api.questions.find(q => api.hasQuestion(d.name,q))
  $('choices').replaceChildren()
  $('picker').hidden = true
  message('summary','')
  message('finding','')
  message('running','')
  topic = $('word').value = ''
  controls(d.strength)
  if (d.kind === 'recipe') {
    if (d.name === 'French') find('',{layer:10,neuron:400})
    else find(d.name)
  }
}

const custom = () => $('drug').value === 'custom' || api?.presets?.find(d => d.name === $('drug').value)?.kind === 'recipe'
const picked = () => [...$('choices').querySelectorAll(':checked')].map(el => el.value.split(',').map(Number))
const settings = () => ({drug:custom() ? picked() : $('drug').value, strength:$('strength').valueAsNumber})
function resetCopy() {
  message('copied','')
  $('url').hidden = true
}
function controls(strength = .6) {
  resetCopy()
  $('custom').hidden = !custom() && !api?.presets
  $('manual').hidden = !custom()
  $('picker').hidden = !custom() || !$('choices').childElementCount
  message('description',drugs[$('drug').value] || '')
  message('power',custom() ? 'Size' : 'Strength')
  $('strength').max = custom() ? 1.5 : 1
  $('strength').value = strength
  message('value',$('strength').value)
}
function summarize() {
  const drug = picked(), n = drug.length, box = $('summary')
  const first = calibration.get(String(drug[0]))
  if (!n) return message('summary','Use the J-lens hints to choose up to ten neurons.')
  if (topic) box.replaceChildren(n === 1 ? 'One neuron that pushes for ' : (n === 10 ? 'Ten' : n)+' neurons that push for ',
    element('em',topic),n === 1 ? ' is selected.' : ' are selected.')
  else if (String(drug) === '10,400') box.replaceChildren('Selected neuron 400 in layer 11 for French.')
  else box.replaceChildren(n === 1 ? neuronName(drug[0])+' selected.' : n+' neurons selected.')
  if (first) box.append(n === 1 ? ' Its J-lens words include ' : ' The first neuron’s J-lens words include ',say((first.reads || first.up).join(' · ')),'.')
}
function addChoice(coords) {
  const label = element('label',null,'tick'), input = element('input')
  Object.assign(input,{type:'checkbox',value:String(coords),checked:true,disabled:!!api?.presets})
  const data = calibration.get(input.value)
  const text = element('span',neuronName(coords))
  if (data) text.append('　',say((data.reads || data.up).join(' · ')))
  label.append(input,text)
  $('choices').append(label)
}
$('choices').onchange = e => {
  if (picked().length > 10) {
    e.target.checked = false
    return message('finding','Untick a neuron before adding another.')
  }
  edit()
  resetCopy()
  message('finding','')
  summarize()
}
function fill({drug,strength}, word = '') {
  if (!api.presets) $('drug').value = typeof drug === 'string' ? drug : 'custom'
  $('choices').replaceChildren()
  topic = $('word').value = word
  $('manual').open = $('picker').open = false
  $('picker').hidden = !custom()
  message('finding','')
  message('running','')
  if (custom()) { drug.forEach(addChoice); summarize() }
  controls(strength)
}
function openLink() {
  if (!location.hash) return
  try {
    const value = decode(location.hash)
    cancel()
    if (api.presets) {
      const d = api.presets.find(d => d.strength === value.strength && (d.kind === 'ours'
        ? value.drug === d.name : String(value.drug) === String(d.recipe?.blocks.map(b => [b.layer,b.neurons[0]]))))
      if (!d) {
        choose(api.presets[0])
        message('shared','This recipe needs the live model.')
        return true
      }
      choose(d)
    } else fill(value)
    message('shared','Shared recipe · ' + describe(value))
    return true
  } catch {
    message('shared','This recipe link is invalid. Choose a drug to start.')
  }
}
$('copy').onclick = async () => {
  let url
  try {
    url = location.origin + location.pathname + encode(settings())
    history.replaceState(null,'',url)
  } catch (e) {
    return message('copied',e.message)
  }
  try {
    await navigator.clipboard.writeText(url)
    message('copied','Recipe link copied.')
  } catch {
    $('url').hidden = false
    $('url').value = url
    $('url').select()
    message('copied','Copy the selected link.')
  }
}
function edit() {
  if (active?.status === 'running') cancel()
  message('shared','')
}
function setPrompt(text) {
  edit()
  $('prompt').value = text
}
$('prompt').oninput = edit
$('drug').onchange = () => {
  edit()
  if (api?.presets) return choose(api.presets[$('drug').selectedIndex])
  if (active?.status === 'finding') cancel()
  controls()
  if (custom() && !$('choices').childElementCount) find('forget')
}
$('strength').oninput = () => { edit(); resetCopy(); message('value',$('strength').value) }
for (const example of $('examples').children) example.onclick = () => setPrompt(example.textContent)
$('lookup').oninput = $('numbers').oninput = edit
for (const starter of document.querySelectorAll('[data-word]')) starter.onclick = () => { edit(); find(starter.dataset.word) }
$('french').onclick = () => { edit(); find('',{layer:10,neuron:400}) }
$('lookup').onsubmit = e => { e.preventDefault(); edit(); find($('word').value.trim()) }
$('numbers').onsubmit = e => {
  e.preventDefault()
  edit()
  find('',{layer:$('layer').valueAsNumber-1,neuron:$('neuron').valueAsNumber},true)
}
function find(word, coords, manual = false) {
  if (!custom()) { $('drug').value = 'custom'; controls() }
  job('finding','Reading J-lens words…',async call => {
    const rows = coords ? [await call('neuron',coords)] : (await call('find',{word})).neurons
    if (!rows.length) throw Error('No neurons turned up. Try another word.')
    const drug = rows.map(n => [n.layer,n.neuron])
    drug.forEach((coords,i) => calibration.set(String(coords),rows[i]))
    if (!manual) return fill({drug,strength:api.presets ? $('strength').valueAsNumber : .6},word)
    const existing = $('choices').querySelector('input[value="'+drug[0]+'"]')
    $('picker').hidden = false
    $('picker').open = true
    if (picked().length === 10 && !existing?.checked) throw Error('Untick a neuron before adding another.')
    if (existing) existing.checked = true
    else addChoice(drug[0])
    topic = ''
    resetCopy()
    summarize()
  })
}

// Keep the last completed answer intact until the stream succeeds.
function beginStream(current, label) {
  const saved = ['normal','drugged','hint','used'].map(id => [$(id),[...$(id).childNodes]])
  const hidden = [$('answers').hidden,$('trace').hidden]
  current.restore = () => {
    for (const [el,children] of saved) el.replaceChildren(...children)
    ;[$('answers').hidden,$('trace').hidden] = hidden
  }
  for (const [el] of saved) el.replaceChildren()
  $('answers').hidden = false
  $('trace').hidden = true
  message('used',label)
}
$('prompt').onkeydown = e => { if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); $('run').click() } }
$('run').onclick = () => {
  message('shared','')
  const prompt = $('prompt').value.trim()
  if (!prompt) { $('prompt').focus(); return message('running','Type a question first.') }
  const value = settings()
  if (!value.drug.length) return message('running','Find a word or choose a neuron first.')
  if ($('drug').selectedOptions[0].disabled) return message('running','This drug is unavailable. Choose another one.')
  const label = describe(value,topic)
  job('running','Preparing both answers…', async (call,current) => {
    if (Array.isArray(value.drug)) for (const [layer,neuron] of value.drug) {
      const id = String([layer,neuron])
      if (calibration.has(id)) continue
      message('running','Checking neuron sizes…')
      calibration.set(id,await call('neuron',{layer,neuron}))
    }
    const recipe = buildRecipe(value,calibration)
    let id
    if (api.waiting) message('running','Waiting for the model…')
    const done = await call('run',{prompt,...recipe},(type,data) => {
      if (type === 'start') {
        id = data.run
        beginStream(current,prompt+' · '+label)
        if (api.waiting) message('running','Writing both answers…')
      }
      if (type === 'token' && ['normal','drugged'].includes(data.row)) $(data.row).textContent += data.text
    })
    if (!id) throw Error('The run did not start. Please try again.')
    run = {id,label,words:done.words,tests:new Map()}
    trace = null
    message('tracing','')
    message('hint',guidance(done,!!api.presets))
    markWords(done)
    focus($('answers'))
  })
}

function markWords({words,pick}) {
  const box = $('drugged')
  box.replaceChildren()
  const max = Math.max(.001,...words.filter(w => w.testable).map(w => w.surprise))
  for (const w of words) {
    if (!w.testable) { box.append(w.text); continue }
    const text = w.text.trim()
    const button = element('button',text || w.text)
    if (!text) button.setAttribute('aria-label',tokenText(w.text))
    const available = api.available('trace',{run:run.id,word:w.i})
    button.style.textDecorationThickness = available ? ((api.presets ? 2 : 1) + 4*w.surprise/max) + 'px' : '1px'
    if (!available) button.title = 'This word was not recorded.'
    button.classList.toggle('pick',w.i === pick)
    button.setAttribute('aria-pressed','false')
    button.onclick = () => loadTrace(w.i,button)
    if (text) box.append(w.text.match(/^\s*/)[0],button,w.text.match(/\s*$/)[0])
    else box.append(button)
  }
}

const target = () => ({run:run.id,word:trace.word})
function loadTrace(word,button) {
  job('tracing','Finding parts to test and measuring their links…',async call => {
    const data = await call('trace',{run:run.id,word})
    if (!run.tests.has(word)) run.tests.set(word,new Map())
    tested = run.tests.get(word)
    trace = data
    for (const b of $('drugged').querySelectorAll('button')) b.setAttribute('aria-pressed',String(b === button))
    const prefix = run.words.slice(0,word).map(w=>w.text).join('')
    trace.piece = possiblePiece(data.sober,prefix,$('normal').textContent)
    $('prediction').replaceChildren('The normal model would have written ',
      quote(data.sober,{before:data.drugged,sober:data.sober,piece:trace.piece}),' here.')
    message('pieces',trace.piece ? 'The model writes in pieces, so this may be the start of a word.' : '')
    $('trace').hidden = false
    showParts()
  })
}
function showParts(back) {
  scanned = back
  parts = back ? best(back) : trace.suspects
  selected = null
  $('trace').querySelector('details').open = false
  $('card').hidden = $('result').hidden = true
  message('testing','')
  message('guide',scanned ? 'Best repairs, chosen after looking at all parts. Press one to see the measured recovery.'
    : 'These ten parts are estimated to matter most for this word. Press one to test it.')
  message('legend', 'Squares are attention heads. Circles are groups of neurons called MLPs. ' +
    (scanned ? 'Only links from the original trace are available. ' : '') +
    'A thicker link means that restoring the earlier part removed more of the change in the next one. ' +
    (!trace.own?.length ? 'This drug has no source node because it does not directly change specific MLPs. ' : '') +
    'A part gets color only if, tested alone, it beats at least 19 of 20 random sets, its recovery exceeds measurement noise and fewer than 5 random sets restored the normal word.')
  message('group',parts.length === 10 ? 'Set all ten back' : 'Set all back')
  $('search').hidden = !!scanned || !api.available('scan',target())
  $('group').hidden = !canTest(parts)
  renderCircuit(true)
  focus($('prediction'),$('circuit'))
}
function renderCircuit(animate = false) {
  const box = $('circuit')
  lastWidth = box.clientWidth
  if (!trace || !lastWidth) {
    box.replaceChildren()
    $('list').replaceChildren()
    return message('linkCount','')
  }
  const graph = layout(parts,trace.links,lastWidth,trace.own)
  graph.visible = visible
  graph.count = shown => message('linkCount','Showing '+shown+' of '+graph.total+' measured links. Focus or hover over a part to see all its links.')
  for (const n of graph.nodes) {
    if (n.layers) {
      Object.assign(n,{label:'Your drug',shape:'source',dy:94})
      continue
    }
    const p = parts.find(p => key(p) === key(n))
    Object.assign(n,{name:partName(p),label:partName(p),shape:n.part === 32 ? '' : 'head',
      action:() => select(p),selected:p === selected,dy:n.i%2 ? 42 : -42,
      color:tested.get(key(p))?.win ? ink(n.layer/35) : null})
  }
  draw(box,graph,animate)
  renderList()
}
let lastWidth
new ResizeObserver(() => {
  if (lastWidth !== $('circuit').clientWidth) renderCircuit()
}).observe($('circuit'))
const asPart = ([layer,part]) => ({layer,part})
const ownPart = p => trace.own?.some(id => String(id) === key(p))
const canTest = group => api.available('test',{...target(),parts:group.map(pair)})
const change = p => 'Change ' + Number(p.change.toPrecision(3)) + ' × typical output.'
const amount = p => scanned ? 'Recovery ' + percent(p.score) + (ownPart(p) ? ' · Directly changed by this recipe' : '') : 'estimated to bring the word back '+percent(p.estimate)+' of the way'
function renderList() {
  const list = $('list')
  list.replaceChildren()
  const ordered = [...parts].sort((a,b) => a.layer-b.layer || a.part-b.part)
  for (const p of ordered) {
    const b = element('button',fullName(p)+' · '+amount(p)+(tested.get(key(p))?.win ? ' · Beat random sets' : ''))
    b.setAttribute('aria-pressed',String(selected === p))
    b.onclick = () => select(p)
    list.append(b)
  }
  if (scanned) {
    const missed = parts.filter(p => !ownPart(p) && !trace.suspects.some(s => key(s) === key(p)))
    if (missed.length) list.append(element('p','The estimate missed '+missed.map(fullName).join(', ')+'.'))
    list.append(element('p','Original estimates and measured recovery'))
    for (const p of trace.suspects) {
      const score = scanned[p.layer*33+p.part]
      list.append(element('p',fullName(p)+' · Estimate '+percent(p.estimate)+' · Measured '+(Number.isFinite(score) ? percent(score) : 'unavailable')))
    }
  }
  if (trace.own?.length) list.append(element('p','Your drug groups the MLPs changed directly. When several reach the same part, the drawing uses the largest share. Each measured link is listed below.'))
  for (const link of trace.links) {
    list.append(element('p',fullName(asPart(link.from))+' → '+fullName(asPart(link.to))+' · '+percent(link.share)+' less change','small'))
  }
}
const late = p => p.part === 32 && p.layer >= 28
const lateNote = 'A late part can restore the word without being where the effect began.'
function select(p, show = true) {
  cancel()
  message('testing','')
  selected = p
  renderCircuit()
  $('card').hidden = false
  $('result').hidden = true
  message('part',fullName(p))
  const original = trace.suspects.find(s => key(s) === key(p))
  message('explain',(p.part === 32 ? 'This group of neurons transforms information at the current word. '
    : 'An attention head carries information between words. ') + (scanned ? amount(p) : 'It is '+amount(p)+'. '+change(p)) +
    (scanned ? ' · Chosen after looking. ' + (original ? change(original) : 'The scan did not report its change.') : '') +
    (late(p) ? ' '+lateNote : ''))
  showMeasurement(p)
  $('single').hidden = !canTest([p])
  $('inside').hidden = p.part !== 32 || !api.available('inside',{...target(),layer:p.layer})
  $('neurons').replaceChildren()
  message('looking','')
  if (show) focus($('part'),$('card'))
}
function showMeasurement(p) {
  const measurement = tested.get(key(p))
  message('measured',measurement ? 'Measured recovery was '+percent(measurement.back)+'.' : '')
}
$('inside').onclick = () => job('looking','Measuring neurons in this layer…',async call => {
  const data = await call('inside',{...target(),layer:selected.layer})
  const box = $('neurons')
  box.replaceChildren(element('p',data.message || 'J-lens words hint at the direction each neuron moved.'))
  for (const n of data.neurons) {
    const row = element('div','Neuron '+n.neuron+' · '+(n.up ? 'up' : 'down')+' · Change '+Number(n.change.toPrecision(3))+'　')
    row.append(say(n.reads.join(' · ')))
    box.append(row)
  }
})
$('scan').onclick = () => job('testing','Preparing the search…',async call => {
  const data = await call('scan',target(),(type,p) => {
    if (api.waiting && type === 'progress') message('testing','Testing parts · '+p.done+' of '+p.of)
  })
  showParts(data.back)
})

function compare(group) {
  const label = (group.length === 1 ? fullName(group[0]) : 'All '+group.length+' parts') + (scanned ? ' · Chosen after looking' : '')
  job('testing','Setting parts back and testing random sets of the same size…',async (call,current) => {
    let data
    try {
      data = await call('test',{...target(),parts:group.map(pair)})
    } catch (error) {
      if (active === current) record(finding(label,trace))
      throw error
    }
    const result = verdict(data)
    if (group.length === 1) {
      tested.set(key(group[0]),{win:result.win,back:data.back})
      showMeasurement(group[0])
      renderCircuit()
    }
    const columns = element('div',null,'columns')
    const left = element('div'), right = element('div'), wrote = element('p')
    const entry = finding(label,data)
    wrote.append(quote(entry.before,entry),' → ',quote(entry.after,entry))
    left.append(element('h2',result.words),wrote,element('p',result.score+' · Recovery '+percent(data.back),'small'))
    right.append(element('h2',result.random),element('p',result.distinct))
    columns.append(left,right)
    const explanation = 'Recovery measures how far the score moved toward the normal word. ' +
      (Math.abs(data.back) <= data.noise ? 'This movement is within measurement noise. ' : '') +
      (group.length > 1 ? 'This tests the group together. ' : '') +
      (group.length > 1 && group.some(late) ? lateNote+' ' : '') +
      (data.returned ? 'Try the same drug on another question.' : '')
    const box = $('result')
    box.replaceChildren(element('p',label),element('p','This tests one word, with the earlier words kept fixed.'),columns,element('p',explanation,'small'))
    if (!data.returned && data.writes === data.drugged) {
      const {part,action,hint} = nextTest(parts.filter(p => canTest([p])),tested,
        group.length > 1 || $('group').hidden,scanned,$('search').hidden)
      const button = element('button',part ? 'Test '+fullName(part) : action === 'answers' ? 'See answers' : $(action).textContent,'go')
      button.onclick = () => {
        if (part) { select(part,false); compare([part]) }
        else if (action === 'answers') focus($('answers'))
        else $(action).click()
      }
      box.append(element('p',hint),button)
    }
    box.hidden = false
    record(entry)
    focus(box)
  })
}
$('single').onclick = () => compare([selected])
$('group').onclick = () => compare(parts)

const store = 'qwen-lab-findings-v1'
let findings = []
const localWarning = () => message('privacy','Browser storage is unavailable. New tests may only last until you leave this page.')
function line(entry) {
  const li = element('li')
  li.append(entry.label.replace(/^Fake lab · Simulated answers and measurements · /,''),' · ',quote(entry.before,entry))
  if (entry.after != null) li.append(' → ',quote(entry.after,entry))
  if (entry.part) li.append(' · '+entry.part)
  li.append(' · '+(entry.score || 'Test failed without a measurement'))
  if (entry.part && entry.score) li.append(' restored ',quote(entry.sober,entry))
  return li
}
function finding(part,data) {
  return {label:run.label, piece:trace.piece, part, before:data.drugged, after:data.writes,
    sober:data.sober, score:data.random && data.random.returned+' of '+data.random.back.length+' random sets'}
}
function record(entry) {
  findings.unshift(entry)
  $('history').prepend(line(entry))
  $('notes').hidden = false
  try { localStorage.setItem(store,JSON.stringify(findings)) } catch { localWarning() }
}
try {
  const entries = JSON.parse(localStorage.getItem(store) || '[]')
  if (entries.some(e => Object.hasOwn(e,'question'))) {
    for (const e of entries) delete e.question
    try { localStorage.setItem(store,JSON.stringify(entries)) }
    catch { localStorage.removeItem(store); localWarning() }
  }
  $('history').replaceChildren(...entries.map(line))
  $('notes').hidden = !entries.length
  findings = entries
} catch { localWarning() }

start()
