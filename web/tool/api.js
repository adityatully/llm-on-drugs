export async function events(body, receive) {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    while (true) {
      const chunk = await reader.read()
      buffer += decoder.decode(chunk.value, {stream: !chunk.done})
      let split
      while ((split = /\r?\n\r?\n/.exec(buffer))) {
        const block = buffer.slice(0, split.index)
        buffer = buffer.slice(split.index + split[0].length)
        const type = block.match(/^event: *(\w+)/m)?.[1]
        if (!type) continue
        const data = JSON.parse(block.match(/^data: *(.*)/m)[1])
        if (type === 'error') throw Error(data.message)
        if (type === 'done') return data
        receive(type, data)
      }
      if (chunk.done) throw Error('The stream ended early. Please try again.')
    }
  } finally {
    reader.cancel().catch(() => {})
  }
}

export async function request(name, body, signal, receive) {
  const response = await fetch('../../lab/' + name, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body), signal
  })
  if (receive && response.headers.get('content-type')?.includes('text/event-stream')) {
    return events(response.body, receive)
  }
  const data = await response.json().catch(() => null)
  if (data?.error) throw Error(data.error)
  if (!response.ok || !data || receive) throw Error('The lab could not finish this request. Please try again.')
  return data
}

async function saved(file, signal) {
  const response = await fetch('recorded/' + file, {signal})
  if (!response.ok) throw Error('This recording could not be loaded.')
  return response.json()
}

export async function connect() {
  try {
    const response = await fetch('../../live')
    const info = await response.json()
    if (response.ok && info.live && info.lab === 1) {
      const message = info.tiny ? 'Test mode: random text'
        : response.headers.get('X-Fake-Lab') ? 'Fake lab · Simulated answers and measurements' : ''
      return {request, drugs:info.drugs, message, waiting:true, available:() => true}
    }
  } catch { /* Static hosts may return a 404, HTML or a network error. */ }
  return playback(await saved('index.json'))
}

function answer(data) {
  if (data?.error) throw Error(data.error)
  if (!data) throw Error('This measurement was not recorded.')
  return data
}

async function stream(events, receive, signal, animate = false) {
  const duration = animate && !globalThis.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    ? Math.min(1350, events.length * 18) : 0
  const start = performance.now()
  for (const [i, [type, data]] of events.entries()) {
    const delay = start + duration * i / events.length - performance.now()
    if (delay > 0) await new Promise(resolve => setTimeout(resolve, delay))
    signal?.throwIfAborted()
    if (type === 'error') throw Error(data.message)
    if (type === 'done') return data
    receive(type, data)
  }
  throw Error('The recording ended early.')
}

const groupKey = parts => parts.map(String).sort().join(';')
function testKey(entry, parts) {
  if (parts.length === 1) return String(parts[0])
  const suspects = entry.trace.suspects.map(p => [p.layer,p.part])
  if (groupKey(parts) === groupKey(suspects)) return 'all'
}

function matches(d, {drug, strength}) {
  if (drug.kind !== d.kind) return false
  if (d.kind === 'ours') return d.name === drug.name && strength === d.strength
  // The page and the recorder each computed amounts before final JSON
  // rounding. Allow the two four-decimal roundings, never a different dose.
  const blocks = drug.recipe.blocks
  return strength === 1 && d.recipe?.blocks.length === blocks.length &&
    d.recipe.blocks.every((b,i) => b.layer === blocks[i].layer &&
      String(b.neurons) === String(blocks[i].neurons) && Math.abs(b.amount - blocks[i].amount) < .0001)
}

function playback({date, drugs, questions, files}) {
  const presets = drugs.filter(d => files.some(f => f.drug === d.name))
  if (!presets.length) throw Error('No recordings yet.')
  const lookup = (name, prompt) => files.find(f => f.drug === name && questions[f.question] === prompt)
  let current
  function entry({run, word}) {
    return current && current.run[0][1].run === run ? current.words[word] : undefined
  }
  function available(name, body) {
    const item = entry(body)
    if (!item) return false
    if (name === 'test') return !!item.test[testKey(item,body.parts)]
    if (name === 'inside') return !!item.inside[body.layer]
    if (name === 'scan') return item.scan?.at(-1)[0] === 'done'
    return !!item[name] && !item[name].error
  }
  async function request(name, body, signal, receive) {
    signal?.throwIfAborted()
    if (name === 'find') return answer(presets.find(d => d.name === body.word && d.name !== 'French')?.find)
    if (name === 'neuron') {
      const french = presets.find(d => d.name === 'French')
      return answer(body.layer === 10 && body.neuron === 400 && french?.find)
    }
    if (name === 'run') {
      const drug = presets.find(d => matches(d,body))
      const file = drug && lookup(drug.name,body.prompt)
      if (!file) throw Error('This combination was not recorded.')
      const data = answer(await saved(file.file,signal))
      const done = await stream(data.run,receive,signal,true)
      signal?.throwIfAborted()
      current = data
      // A few recorded words could not be measured. Suggest the first one that was.
      const good = Object.keys(data.words).filter(i => !data.words[i].trace.error).map(Number)
      return {...done, pick:good.includes(done.pick) ? done.pick : good[0] ?? null}
    }
    const item = entry(body)
    if (!item) throw Error('This word was not recorded.')
    if (name === 'trace') return answer(item.trace)
    if (name === 'scan') return stream(answer(item.scan),receive,signal)
    if (name === 'inside') return answer(item.inside[body.layer])
    if (name === 'test') return answer(item.test[testKey(item,body.parts)])
    throw Error('This call was not recorded.')
  }
  const recorded = questions.filter((_,i) => files.some(f => f.question === i))
  const when = new Date(date).toLocaleDateString('en-GB',{dateStyle:'long',timeZone:'UTC'})
  return {
    request, available, presets, drugs:presets.map(d => d.name), waiting:false,
    questions:recorded,
    hasQuestion:lookup,
    message:'Recorded on the real Qwen3-8B on '+when+'. Pick a drug'+(recorded.length > 1 ? ' and a question' : '')+'. For your own question the live model is needed.'
  }
}
