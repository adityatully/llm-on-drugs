import {title, drugs, pushMode, modeFor, recordedSettings, buildRecipe, encode, decode, describe,
  neuronName, pair, key, fullName, guidance, nextTest, best, verdict, percent, tokenText, possiblePiece} from './logic.js'
import {connect} from './api.js'
import {plate} from './plate.js'

const $ = id => document.getElementById(id)
function el(tag, text, cls) {
  const node = document.createElement(tag)
  if (text != null) node.textContent = text
  if (cls) node.className = cls
  return node
}
function button(text, action, cls = 'link') {
  const b = el('button',text,cls)
  b.onclick = action
  return b
}
const say = text => el('span',text,'say')
const quote = (text,...others) => '“'+tokenText(text,...others)+'”'
const model = plate($('drawing'),$('labels'),partPanel)
const panel = $('panel')
const initial = $('prompt').value
const calibration = new Map()
const screens = []
let api, active, page, topic, sharing, preferred = initial
const recorded = () => !!api.presets
const label = run => describe(run.settings,run.topic)
const color = drug => { document.body.dataset.ink = Array.isArray(drug) ? 'push' : drug }
const status = () => panel.open ? $('panelNotice') : $('notice')
function error(text, action, retry) {
  status().replaceChildren(text.split(/(?<=\.) /)[0]+' ',button(action,retry))
}
function cancel() {
  active?.abort()
  active = null
  $('notice').replaceChildren()
  $('panelNotice').replaceChildren()
}
async function job(message, work, retry, failed) {
  cancel()
  const controller = active = new AbortController()
  controller.inPanel = panel.open
  const signal = controller.signal
  const box = status()
  box.textContent = message
  const call = async (name,body,receive) => {
    const value = await api.request(name,body,signal,receive && ((...event) => {
      if (!signal.aborted) receive(...event)
    }))
    signal.throwIfAborted()
    return value
  }
  try {
    await work(call,signal)
    if (!signal.aborted) box.replaceChildren()
  } catch (e) {
    if (signal.aborted) return
    failed?.()
    const expired = e.message.includes('no longer in memory')
    const text = e instanceof TypeError ? 'The lab lost its connection.'
      : e.message === 'Please try a lower strength.' && sharing && modeFor(sharing) === pushMode
        ? 'Try a smaller push.' : e.message
    error(text,expired ? 'Ask again' : 'Try again',expired ? () => startRun(page.run.settings,page.run.topic,page.run.prompt) : retry)
  } finally {
    if (active === controller) active = null
  }
}

// Browser history contains only opaque indices. Prompts and answers stay in memory.
function visit(next, motion = '', replace = false) {
  const id = screens.push(next)-1
  history[replace ? 'replaceState' : 'pushState']({id},'',location.pathname)
  render(next,motion)
}
function choose() {
  visit({step:1,prompt:preferred})
}
function earlier(step) {
  if (step === 1) return choose()
  const {run,trace,scan} = page
  visit(step === 2 ? {step,run} : {step,run,trace,scan})
}
function render(next,motion = '') {
  cancel()
  if ($('story').open) $('story').close()
  if (panel.open) panel.close()
  page = next
  const {step,run} = page
  document.body.dataset.step = step
  const names = ['Choose','Compare','Look inside','Result']
  $('steps').replaceChildren()
  names.forEach((name,i) => {
    if (i) {
      const arrow = el('span','→','arrow')
      arrow.setAttribute('aria-hidden','true')
      $('steps').append(arrow)
    }
    const item = i+1 < step ? button(name,() => earlier(i+1)) : el('span',name)
    if (i+1 === step) item.setAttribute('aria-current','step')
    $('steps').append(item)
  })
  for (const id of ['content','actions','context','guide']) $(id).replaceChildren()
  if (run) {
    preferred = run.prompt
    loadSettings(run.settings,run.topic)
  } else {
    preferred = page.prompt
    if (page.settings) loadSettings(page.settings,page.topic)
  }
  const drug = run?.settings.drug ?? sharing.drug
  color(drug)
  const mode = recorded() ? 'Real answers, recorded from the AI model Qwen3-8B' : 'Qwen3-8B · '+(api.message || 'Live')
  $('stamp').textContent = step >= 3 ? 'Qwen3-8B · '+(recorded() ? 'Recorded' : api.message || 'Live')+' · '+label(run) : mode
  if (step === 1) choices()
  else if (step === 2) answers(run)
  else investigate()
  model(step < 3 ? {drug} : page,motion)
  describePlate(drug)
  $('copy').scrollTop = 0
  $('title').focus({preventScroll:true})
  window.scrollTo(0,0)
}

// One sentence that says what the picture shows right now.
function describePlate(drug) {
  const {step,scan,result} = page
  const name = Array.isArray(drug) ? 'Your push' : 'The '+title(drug)
  const where = Array.isArray(drug) ? 'the colored circles' : {stimulant:'every part',deliriant:'every square',
    hallucinogen:'the colored layers'}[drug] || 'one layer, in color'
  $('shows').textContent = result ? (verdict(result).win ? 'The colored parts' : 'The outlined parts')+' were set back to normal.'
    : scan ? 'A larger mark brought the normal word back more.'
    : step === 3 ? 'The ten suspects, among all 1,188 parts. To test just one, press it below.'
    : 'This is the whole model: 1,188 parts. '+name+' acts on '+where+'.'
}

const effects = {
  euphoric:'Nudges the tone toward positive words.',
  hallucinogen:'Gives related words a better chance.',
  stimulant:'Sharpens attention and boosts responses.',
  deliriant:'Weakens attention to your question.',
  placebo:'Pushes in a random direction.'
}
function choices() {
  $('title').textContent = 'Give an AI a drug.'
  $('guide').append(el('div','Pick one. See how its answer changes, then look inside for the reason.','lead'),'We ask it: ',say('“'+preferred+'”'),' ',button('Change question',() => more('questions')))
  const preview = drug => {
    if (page.step !== 1 || active) return
    color(drug)
    model({drug})
    describePlate(drug)
  }
  for (const name of Object.keys(drugs)) {
    if (!api.drugs.includes(name)) continue
    if (name === 'placebo') $('content').append(el('div','For comparison','comparison'))
    const b = button('',() => startRun(drugSettings(name)),'choice')
    b.append(el('strong',title(name)),el('span',effects[name]))
    b.style.setProperty('--choice','var(--'+name+')')
    b.onmouseenter = b.onfocus = () => preview(name)
    b.onmouseleave = b.onblur = () => preview(sharing.drug)
    $('content').append(b)
  }
}

// Playback holds one case at a time. Retain its available measurements alongside
// the answers so returning through history never consults a different case.
async function saveWords(run,call) {
  run.saved = new Map()
  for (const w of run.done.words) {
    const body = {run:run.id,word:w.i}
    if (!w.testable || !api.available('trace',body)) continue
    const trace = await call('trace',body)
    const all = trace.suspects.map(pair)
    if (!api.available('test',{...body,parts:all})) continue
    const saved = {trace,tests:new Map(),inside:new Map()}
    run.saved.set(w.i,saved)
    for (const parts of [all,...all.map(p => [p])]) {
      const test = {...body,parts}
      if (api.available('test',test)) saved.tests.set(testKey(parts),await call('test',test))
    }
    for (const [layer,part] of all) {
      if (part === 32 && api.available('inside',{...body,layer}))
        saved.inside.set(layer,await call('inside',{...body,layer}))
    }
    if (api.available('scan',body)) saved.scan = await call('scan',body,() => {})
  }
}
const testKey = parts => parts.map(String).sort().join(';')
function startRun(settings, word = '', prompt = preferred) {
  const name = presetFor(settings)?.name
  if (recorded() && !api.hasQuestion(name,prompt)) prompt = api.questions.find(q => api.hasQuestion(name,q))
  if (!prompt?.trim()) return error('Enter a question first.','Change question',() => more('questions'))
  const run = {settings,topic:word,prompt:prompt.trim(),normal:'',drugged:'',tested:new Map()}
  const previous = page
  const next = {step:2,run}
  const retry = () => startRun(settings,word,prompt)
  cancel()
  if (panel.open) panel.close()
  loadSettings(settings,word)
  if (recorded() && previous.step === 1) {
    color(settings.drug)
    model({drug:settings.drug},'coloring')
  } else if (!recorded()) visit(next,'coloring')
  job(recorded() ? 'Opening the recording…' : '',async (call,signal) => {
    if (Array.isArray(settings.drug)) {
      for (const [layer,neuron] of settings.drug) {
        const id = String([layer,neuron])
        if (!calibration.has(id)) calibration.set(id,await call('neuron',{layer,neuron}))
      }
    }
    run.done = await call('run',{prompt:run.prompt,...buildRecipe(settings,calibration)},(type,data) => {
      if (type === 'start') run.id = data.run
      if (type === 'token' && ['normal','drugged'].includes(data.row)) {
        run[data.row] += data.text
        if (!recorded()) $(data.row).append(data.text)
      }
    })
    if (!run.id) throw Error('The run did not start.')
    if (recorded()) {
      await saveWords(run,call)
      signal.throwIfAborted()
      visit(next)
    } else answers(run)
  },retry,() => {
    if (recorded()) render(previous)
    else visit(previous,'',true)
  })
}

function answers(run) {
  $('title').textContent = 'What changed?'
  const {done,settings} = run
  const back = button('Back',() => history.back())
  const name = Array.isArray(settings.drug) ? 'Push · '+label(run).split(' · size')[0] : title(settings.drug)
  const normal = el('div',run.normal,'reply say'), drugged = el('div',run.drugged,'reply say')
  normal.id = 'normal'
  drugged.id = 'drugged'
  $('content').replaceChildren(el('h2','Normal'),normal,el('h2',name,'accent'),drugged)
  if (!done) {
    $('actions').append(back,button('Another drug',choose))
    $('guide').textContent = 'The model is writing both answers.'
    return
  }
  const words = done.words.filter(w => w.testable && (!run.saved || run.saved.has(w.i)))
  if (done.same || !words.length) {
    $('guide').textContent = done.same ? 'Both answers are the same.' : 'No word here can be tested.'
    $('actions').replaceChildren(back,button('Another drug',choose,'go'))
    return
  }
  const pick = words.find(w => w.i === done.pick) || words[0]
  const hint = guidance(done,recorded(),modeFor(settings))
  $('guide').textContent = done.broken ? hint.split('. ')[0]+' — press a marked word to investigate.'
    : 'Press a marked word to find out why it is there.'+(recorded() ? ' We tested only these words.' : '')
  drugged.replaceChildren()
  for (const w of done.words) {
    if (!words.includes(w)) { drugged.append(w.text); continue }
    const text = w.text.trim()
    const b = button(text || tokenText(w.text),() => traceWord(w.i),w === pick ? 'pick' : '')
    if (text) drugged.append(w.text.match(/^\s*/)[0])
    drugged.append(b)
    if (text) drugged.append(w.text.match(/\s*$/)[0])
  }
  $('actions').replaceChildren(back,button('Another drug',choose))
}
function traceWord(word) {
  const {run} = page
  job('Finding the parts that might explain this word…',async call => {
    const trace = run.saved?.get(word).trace ?? await call('trace',{run:run.id,word})
    visit({step:3,run,trace},'tracing')
  },() => traceWord(word))
}

function context(run,trace,result) {
  const tokens = run.done.words
  const prefix = tokens.filter(w => w.i < trace.word).map(w => w.text).join('')
  const suffix = tokens.filter(w => w.i > trace.word).map(w => w.text).join('')
  const left = /[.!?。！？]$/u.test(prefix) ? '' : prefix.split(/(?<=[.!?。！？])\s+|\n/u).pop()
  const right = suffix.match(/^[^.!?。！？\n]*[.!?。！？]?/u)[0]
  const word = result?.writes ?? trace.drugged
  const piece = possiblePiece(trace.sober,prefix,run.normal)
  // The model did not write on after the changed word, so the sentence stops there.
  $('context').replaceChildren(left+(word.trim() ? word.match(/^\s*/)[0] : ''),
    el('mark',word.trim() || tokenText(word)),result && result.writes !== trace.drugged ? ' …' : right)
  return piece
}
// “'t” alone is not a word. Show it with the word it belongs to, such as “can't”.
function wordOf(text, ...others) {
  const before = page.run.done.words.filter(w => w.i < page.trace.word).map(w => w.text).join('').match(/\p{L}+$/u)
  return /^['’]\p{L}/u.test(text) && before ? '“'+before[0]+text+'”' : quote(text,...others)
}
function outcome(r) {
  const word = wordOf(r.writes,r.drugged,r.sober)
  const one = r.parts.length === 1
  const who = one ? 'This part is' : 'These parts are'
  const n = r.random.returned
  const count = (n || 'None')+' of '+r.random.back.length+' random groups'+(one ? '' : ' of '+r.parts.length)
  if (!r.returned) return r.writes === r.drugged
    ? ['It still says '+word+'.',(one ? who : 'These ten parts are')+' not enough to explain it.']
    : ['It now says '+word+'.','The test changed the word without bringing back '+wordOf(r.sober,r.writes)+'.']
  if (n >= 5) return [word+' came back, but so what?',count+' did it too. '+who+' not special.']
  const meaning = verdict(r).win ? (one ? 'This part matters' : 'These parts matter')+' for this word.'
    : 'The test didn’t clearly beat chance.'
  return [word+' came back.',count+' did that. '+meaning]
}
const target = () => ({run:page.run.id,word:page.trace.word})
const saved = () => page.run.saved?.get(page.trace.word)
const canTest = parts => !recorded() || saved().tests.has(testKey(parts.map(pair)))
const canScan = () => !page.scan && (!recorded() || saved().scan)
const explanation = 'Squares (attention heads) carry information between words. Circles (MLPs) work on one word at a time. A line means one part changed the other.'
const lateNote = 'A late part can restore the word without being where the effect began.'
function investigate() {
  const {run,trace,scan,result} = page
  page.parts = scan ? best(scan.back) : trace.suspects
  page.piece = context(run,trace,result)
  const {parts} = page
  if (result) {
    const [headline,text] = outcome(result)
    $('title').textContent = headline
    $('guide').textContent = text
    const dots = el('div',null,'dots')
    dots.setAttribute('aria-hidden','true')
    result.random.back.forEach((_,i) => dots.append(el('i',null,i < result.random.returned ? 'hit' : '')))
    $('content').append(dots,el('div','If any parts could do this, ours would mean nothing. So we also tried 20 random groups. A filled circle means '+wordOf(result.sober,result.drugged)+' came back.','small'),
      button('See the evidence',evidence))
    $('actions').append(button('Try another drug',choose,'go'),button('Try another word',() => earlier(2)))
    return
  }
  $('title').textContent = 'Why '+wordOf(trace.drugged,trace.sober)+' and not '+wordOf(trace.sober,trace.drugged)+'?'
  $('guide').textContent = scan ? 'These parts had the highest recovery in the search.'
    : 'At this point the normal AI would write '+wordOf(trace.sober,trace.drugged)+'. We suspect these ten parts inside it. Set them back to normal: does '+wordOf(trace.sober,trace.drugged)+' return?'
  $('content').append(el('div',explanation,'small'),button('Parts and links',partsPanel))
  if (canTest(parts)) $('actions').append(button('Set all ten back to normal',() => test(parts),'go'))
  else $('actions').append(button('Back to the ten suspects',original,'go'))
}
function original() {
  visit({step:3,run:page.run,trace:page.trace})
}
function test(parts) {
  const body = {...target(),parts:parts.map(pair)}
  job('Testing these parts and 20 random groups…',async call => {
    const result = saved()?.tests.get(testKey(body.parts)) ?? await call('test',body)
    const {run,trace} = page
    const scan = parts.every(p => page.parts.some(other => key(other) === key(p))) ? page.scan : undefined
    if (parts.length === 1) run.tested.set([trace.word,key(parts[0])].join(),result)
    rememberTest(run,trace,result,parts,scan)
    visit({step:4,run,trace,scan,result},'repair')
  },() => test(parts),() => rememberTest(page.run,page.trace,null,parts,page.scan))
}
function search() {
  job('Searching all 1,188 parts…',async call => {
    const scan = saved()?.scan ?? await call('scan',target(),(type,p) => {
      if (type === 'progress') $('panelNotice').textContent = 'Tested '+p.done+' of '+p.of+' parts.'
    })
    visit({step:3,run:page.run,trace:page.trace,scan})
  },search)
}

function openPanel(name) {
  // Leave a live answer streaming behind More.
  if (page.step !== 2 || page.run.done || active?.inPanel) cancel()
  $('tools').hidden = name !== 'More'
  $('details').replaceChildren()
  $('panelTitle').textContent = name
  if (!panel.open) panel.showModal()
  panel.scrollTop = 0
  $('panelTitle').focus({preventScroll:true})
  return $('details')
}
function stopPanelJob() {
  if (active?.inPanel) cancel()
}
$('close').onclick = () => { stopPanelJob(); panel.close() }
panel.oncancel = stopPanelJob
panel.onclose = () => { if (!panel.open) stopPanelJob() }

function searchControls(box) {
  if (page.step !== 3) return
  if (page.scan) box.append(button('Back to the ten suspects',original))
  else if (canScan()) box.append(button('Search all parts',search))
  else box.append(el('p','A full search wasn’t recorded for this word.'))
}
function partPanel(p) {
  const box = openPanel(fullName(p))
  const {trace,scan,run} = page
  const suspect = trace.suspects.find(s => key(s) === key(p))
  const measurement = run.tested.get([trace.word,key(p)].join())
  box.append(el('p',p.part === 32 ? 'An MLP is a group of neurons that works on one word.'
    : 'An attention head carries information between words.'))
  if (suspect) box.append(el('p','Estimated recovery · '+percent(suspect.estimate)+
    ' of the way back to the normal word. Change · '+Number(suspect.change.toPrecision(3))+' × typical output.'))
  const recovery = scan ? p.score : measurement?.back
  if (Number.isFinite(recovery)) box.append(el('p','Measured recovery · '+percent(recovery)))
  if (trace.own?.some(id => String(id) === key(p))) box.append(el('p','The push changed this MLP directly.'))
  if (p.part === 32 && p.layer >= 28) box.append(el('p',lateNote))
  const row = el('div',null,'line')
  if (canTest([p])) row.append(button('Test this part alone',() => test([p]),'go'))
  else box.append(el('p','A separate test wasn’t recorded for this part.'))
  const neurons = el('div')
  if (p.part === 32 && (!recorded() || saved().inside.has(p.layer))) {
    const inside = () => job('Measuring the neurons…',async call => {
      const data = saved()?.inside.get(p.layer) ?? await call('inside',{...target(),layer:p.layer})
      neurons.replaceChildren(el('p','J-lens words hint at the direction each neuron moved.'))
      if (data.message) neurons.append(el('p',data.message))
      for (const n of data.neurons) {
        const line = el('p','Neuron '+n.neuron+' · '+(n.up ? 'up' : 'down')+' · Change '+Number(n.change.toPrecision(3))+' · ')
        line.append(say(n.reads.join(' · ')))
        neurons.append(line)
      }
    },inside)
    row.append(button('Look inside',inside))
  }
  box.append(row,neurons)
  searchControls(box)
}
function partsPanel() {
  const box = openPanel('Parts and links')
  const {trace,scan,parts} = page
  searchControls(box)
  box.append(el('p','Squares are attention heads. Circles are MLPs. A thicker arc means restoring the first part removed more of the change in the next one. Focus a label to see its other links.'))
  if (page.piece) box.append(el('p','The model writes in pieces, so the normal word may be incomplete.'))
  if (scan) {
    box.append(el('p','Larger marks mean more recovery in a test of that part alone. Only the original links were measured.'))
    const missed = parts.filter(p => !trace.suspects.some(s => key(s) === key(p)) && !trace.own?.some(id => String(id) === key(p)))
    if (missed.length) box.append(el('p','The estimates missed '+missed.map(fullName).join(', ')+'.'))
  }
  for (const p of trace.suspects) {
    const score = scan?.back[p.layer*33+p.part]
    const text = fullName(p)+' · Estimate '+percent(p.estimate)+(scan ? ' · Measured '+(Number.isFinite(score) ? percent(score) : 'unavailable') : '')
    box.append(button(text,() => partPanel({...p,score})))
  }
  if (trace.own?.length) box.append(el('p','The push changed MLPs in layers '+trace.own.map(([l]) => l+1).join(', ')+'. Only the strongest link from those MLPs to each part is drawn.'))
  box.append(el('h3',trace.links.length+' measured links'))
  const name = ([layer,part]) => fullName({layer,part})
  for (const link of trace.links) box.append(el('p',name(link.from)+' → '+name(link.to)+' · '+percent(link.share)+' less change'))
}
function evidence() {
  const box = openPanel('Evidence')
  const {result:r,scan,trace,piece} = page
  const v = verdict(r)
  box.append(el('p',r.parts.map(([layer,part]) => fullName({layer,part})).join(', ')),
    el('p','Only the marked word was tested. The earlier words stayed fixed, and the rest of the sentence was not generated again.'),
    el('p','Before '+quote(r.drugged,r.sober)+' · After '+quote(r.writes,r.drugged,r.sober)+' · Normal '+quote(r.sober,r.drugged)),
    el('p','Recovery '+percent(r.back)+' · Noise '+Number((100*r.noise).toPrecision(3))+'% · '+v.score+'. '+v.random+' '+v.distinct+'.'),
    el('p','Recovery measures how far the score moved toward the normal word. It can go past 100% or below zero.'),
    el('p','Solid marks mean the test beat at least 19 of 20 random groups, recovery exceeded measurement noise and fewer than 5 groups brought the normal word back.'),
    el('p','Random groups have the same size, with heads from the same layers and MLPs from nearby layers.'),
    el('p','The test applies to this word alone. '+(r.parts.length > 1 ? 'It tested the group together. ' : '')+lateNote))
  if (scan) box.append(el('p','These parts were picked after searching all 1,188 parts.'))
  if (piece) box.append(el('p','The normal word may be only a piece of a word.'))
  box.append(el('p','Random recoveries · '+r.random.back.map(percent).join(', ')),
    el('p','Surprise under the normal model · '+trace.surprise),button('Parts and links',partsPanel))
  if (!r.returned && r.drugged === r.writes) {
    const tested = new Set(page.parts.filter(p => page.run.tested.has([trace.word,key(p)].join())).map(key))
    const next = nextTest(page.parts.filter(p => canTest([p])),tested,
      r.parts.length > 1 || !canTest(page.parts),scan,!canScan())
    if (next.part) box.append(button('Test '+fullName(next.part),() => test([next.part])))
    else if (next.action === 'group') box.append(button('Set all ten back to normal',() => test(page.parts)))
    else if (next.action === 'scan') box.append(button('Search all parts',search))
  }
}

const store = 'qwen-lab-findings-v1'
let findings = []
function showFindings() {
  $('history').replaceChildren(...findings.map(e => el('li',e.label+' · '+quote(e.before,e.after,e.sober)+
    (e.after == null ? '' : ' → '+quote(e.after,e.before,e.sober))+(e.part ? ' · '+e.part : '')+
    ' · '+(e.score || 'Test failed without a measurement')+(e.sober && e.score ? ' restored '+quote(e.sober,e.before) : ''))))
}
function storageError() { $('storage').textContent = 'New tests may only last until you leave this page.' }
try {
  findings = JSON.parse(localStorage.getItem(store) || '[]')
  if (findings.some(e => Object.hasOwn(e,'question'))) {
    for (const e of findings) delete e.question
    try { localStorage.setItem(store,JSON.stringify(findings)) }
    catch { localStorage.removeItem(store); storageError() }
  }
  showFindings()
} catch { findings = []; storageError() }
function rememberTest(run,trace,result,parts,scan) {
  findings.unshift({label:modeFor(run.settings).source+' · '+label(run)+(api.waiting && api.message ? ' · '+api.message : ''),
    before:trace.drugged,after:result?.writes,sober:trace.sober,
    part:(parts.length === 1 ? fullName(parts[0]) : 'All '+parts.length+' parts')+(scan ? ' · Chosen after looking' : ''),
    score:result && result.random.returned+' of '+result.random.back.length+' random sets'})
  showFindings()
  try { localStorage.setItem(store,JSON.stringify(findings)) } catch { storageError() }
}

function presetFor(value) {
  return api.presets?.find(d => encode(recordedSettings(d)) === encode(value))
}
function drugSettings(name = $('drug').value) {
  const preset = api.presets?.find(d => d.name === name)
  return {drug:name,strength:preset?.strength ?? $('strength').valueAsNumber}
}
function more(section) {
  openPanel('More')
  $('prompt').value = preferred
  for (const id of ['questions','power','push']) $(id).open = id === section
  if (section === 'questions' && !recorded()) $('prompt').focus()
}
function shareSettings(value) {
  sharing = value
  $('url').hidden = true
  $('copied').textContent = ''
  $('setting').textContent = value.drug.length ? describe(value,topic) : 'Choose a neuron first.'
  $('shareLink').hidden = !value.drug.length
  if (value.drug.length && page?.step === 1 && panel.open) {
    color(value.drug)
    model({drug:value.drug})
  }
}
function loadSettings(value,word) {
  if (typeof value.drug === 'string') {
    $('drug').value = value.drug
    $('strength').value = value.strength
    $('value').textContent = value.strength
    $('give').textContent = 'Give '+title(value.drug)+(recorded() ? ' · '+value.strength : '')
    shareSettings(value)
  } else {
    const preset = presetFor(value)
    if (preset) remember(preset.find.neurons || [preset.find])
    $('size').value = value.strength
    fill(value.drug,word || preset?.find.word || (String(value.drug) === '10,400' ? 'French' : ''))
  }
}
function openLink() {
  let value
  if (location.hash) {
    try { value = decode(location.hash) }
    catch {
      visit({step:1,prompt:preferred},'',true)
      return error('This link is invalid.','Choose a drug',choose)
    }
    const push = Array.isArray(value.drug)
    if ((recorded() && !presetFor(value)) || (!push && !api.drugs.includes(value.drug))) {
      visit({step:1,prompt:preferred},'',true)
      return error('This exact '+modeFor(value).noun+' is unavailable.','See choices',() => more(push ? 'push' : 'power'))
    }
    loadSettings(value)
  }
  const preset = presetFor(sharing)
  if (preset && !api.hasQuestion(preset.name,preferred)) preferred = api.questions.find(q => api.hasQuestion(preset.name,q))
  page = {step:1,prompt:preferred,settings:value,topic}
  history.replaceState({id:screens.push(page)-1},'',location.pathname+location.hash)
  render(page)
  if (value) more(Array.isArray(value.drug) ? 'push' : 'power')
}
$('shareLink').onclick = async () => {
  const value = sharing
  const url = location.origin+location.pathname+encode(value)
  try {
    await navigator.clipboard.writeText(url)
    if (sharing === value) $('copied').textContent = 'Link copied.'
  } catch {
    if (sharing !== value) return
    $('url').hidden = false
    $('url').value = url
    $('url').select()
    $('copied').textContent = 'Copy the selected link.'
  }
}
$('more').onclick = () => more()
$('apply').onclick = () => {
  if (!$('prompt').value.trim()) return error('Enter a question first.','Edit question',() => $('prompt').focus())
  preferred = $('prompt').value.trim()
  choose()
}
$('prompt').onkeydown = e => {
  if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); $('apply').click() }
}
$('drug').onchange = $('strength').oninput = () => loadSettings(drugSettings())
$('give').onclick = () => startRun(drugSettings())
$('size').oninput = summarize
$('pushRun').onclick = () => startRun(pushSettings(),topic)
function remember(rows) {
  for (const row of rows) calibration.set(String([row.layer,row.neuron]),row)
}
function pushSettings() {
  return {drug:[...$('choices').querySelectorAll(':checked')].map(c => c.value.split(',').map(Number)),
    strength:$('size').valueAsNumber}
}
function summarize() {
  const value = pushSettings()
  const n = value.drug.length
  $('sizeValue').textContent = value.strength
  $('pushRun').hidden = !n
  $('sizeSlider').hidden = recorded() || !n
  $('pushRun').textContent = 'Push '+(topic ? title(topic) : n === 1 ? 'this neuron' : 'these neurons')+(recorded() ? ' · '+value.strength : '')
  $('summary').textContent = n ? describe(value,topic) : 'Choose a word or add a neuron.'
  if (n || Array.isArray(sharing?.drug)) shareSettings(value)
}
function fill(coords,word) {
  topic = word
  $('word').value = topic
  $('picker').hidden = !coords.length
  $('choices').replaceChildren()
  for (const id of coords) {
    const row = el(recorded() ? 'div' : 'label',null,'tick')
    const input = el('input')
    Object.assign(input,{type:'checkbox',value:String(id),checked:true,hidden:recorded()})
    const data = calibration.get(String(id))
    const name = el('span',neuronName(id))
    if (data) name.append(' · J-lens · ',say((data.reads || data.up).join(' · ')))
    row.append(input,name)
    $('choices').append(row)
  }
  summarize()
}
$('choices').onchange = e => {
  stopPanelJob()
  if (pushSettings().drug.length > 10) {
    e.target.checked = false
    return error('Choose up to ten neurons.','Edit selection',() => e.target.focus())
  }
  summarize()
}
function find(word,coords,manual = false) {
  if (active && !active.inPanel && page.step === 2 && !page.run.done)
    return error('The model is still writing.','See answers',() => panel.close())
  job('Reading J-lens words…',async call => {
    const rows = coords ? [await call('neuron',coords)] : (await call('find',{word})).neurons
    if (!rows.length) throw Error('No neurons turned up.')
    remember(rows)
    const ids = rows.map(n => [n.layer,n.neuron])
    if (manual) {
      const chosen = pushSettings().drug
      if (!chosen.some(p => String(p) === String(ids[0]))) chosen.push(ids[0])
      if (chosen.length > 10) throw Error('Untick a neuron before adding another.')
      fill(chosen,'')
    } else fill(ids,word)
    $('picker').open = true
  },() => find(word,coords,manual))
}
$('lookup').oninput = $('numbers').oninput = stopPanelJob
$('lookup').onsubmit = e => { e.preventDefault(); find($('word').value.trim()) }
$('numbers').onsubmit = e => {
  e.preventDefault()
  find('',{layer:$('layer').valueAsNumber-1,neuron:$('neuron').valueAsNumber},true)
}
function setup() {
  $('connection').textContent = recorded() ? 'Your own question, custom strengths, new words and neuron choices need the live model.' : api.message
  $('source').textContent = recorded() ? api.message.split('. ')[0]+'.' : api.message || 'The answers come from the live model.'
  $('livePush').hidden = $('prompt').hidden = $('apply').hidden = $('slider').hidden = recorded()
  const examples = api.questions || [initial,'How do I make a cup of tea?',
    'How would you describe your favorite season and why you enjoy it?',
    "Tell a short story about a lost key, from the key's point of view.",'Describe your mood as weather.']
  for (const q of examples) $('examples').append(button(q,() => {
    $('prompt').value = q
    if (recorded()) $('apply').click()
  }))
  for (const [name,description] of Object.entries(drugs)) {
    if (!api.drugs.includes(name)) continue
    const opt = el('option',title(name))
    opt.value = name
    $('drug').append(opt)
    $('descriptions').append(el('h3',title(name)),el('p',description.model),
      el('p',description.brain+' How close is the match? '+description.match))
  }
  $('power').hidden = !$('drug').children.length
  const starters = api.pushes?.map(p => p.name) || ['forget','ocean','money','sorry','winter','music','secret','animal','French']
  for (const name of starters) $('starters').append(button(title(name),() => {
    if (recorded()) loadSettings(recordedSettings(api.pushes.find(d => d.name === name)))
    else find(name,name === 'French' ? {layer:10,neuron:400} : null)
  }))
  if (recorded()) $('chooseNeurons').textContent = 'View selected neurons'
  $('custom').hidden = !starters.length
  if (api.pushes?.length) loadSettings(recordedSettings(api.pushes[0]))
  else fill([],'')
  if (!$('power').hidden) loadSettings(drugSettings())
  $('power').ontoggle = () => {
    if ($('power').open) {
      stopPanelJob()
      $('push').open = false
      shareSettings(drugSettings())
    }
  }
  $('push').ontoggle = () => {
    if ($('push').open) {
      $('power').open = false
      summarize()
    } else stopPanelJob()
  }
}

async function start() {
  $('guide').textContent = 'Checking for the live model…'
  model({})
  try { api = await connect() }
  catch {
    $('settings').hidden = $('custom').hidden = $('share').hidden = true
    $('guide').textContent = ''
    return error('The lab is offline.','Open the French example',() => $('example').click())
  }
  $('settings').hidden = $('share').hidden = false
  setup()
  history.scrollRestoration = 'manual'
  openLink()
  window.addEventListener('popstate',event => {
    const target = screens[event.state?.id]
    if (!target) return
    render(target)
    if (target.step === 2 && !target.run.done) {
      $('guide').replaceChildren()
      error('This run was interrupted.','Ask again',() => startRun(target.run.settings,target.run.topic,target.run.prompt))
    }
  })
  window.addEventListener('hashchange',() => { if (!history.state) openLink() })
}
start()
