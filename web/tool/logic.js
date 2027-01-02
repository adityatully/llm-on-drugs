export const drugs = {
  euphoric: {
    brain: 'Some euphorics can make positive emotions easier to read and negative emotions harder to read.',
    model: 'A small shift toward positive tone in one middle layer boosts positive signals and softens negative ones.',
    match: 'Fair for the effect, weak for the mechanism.'
  },
  hallucinogen: {
    brain: 'A leading account says psychedelic hallucinogens loosen the grip of expectations on perception.',
    model: 'The model tries to spread its predictions over more words, favoring alternatives related to its first choice.',
    match: 'Fair for the effect, weak for the mechanism.'
  },
  stimulant: {
    brain: 'With stimulants, brain chemicals called catecholamines are thought to amplify signals so they stand out from noise.',
    model: 'Every layer sharpens attention and makes neurons respond more strongly to changes in their input.',
    match: 'Fair.'
  },
  deliriant: {
    brain: 'Deliriants block receptors for acetylcholine, which normally gives outside signals more weight.',
    model: 'Every layer lowers attention scores for your question more than for the model’s earlier words.',
    match: 'Fair.'
  },
  placebo: {
    brain: 'This comparison does not model a brain process.',
    model: 'A random push at the same place and of the same length as the Euphoric’s push.',
    match: 'Use it to see what any push of that size does.'
  }
}

export const drugMode = {noun:'drug', source:'Your drug', answer:'Drugged answer', control:'Strength'}
export const pushMode = {noun:'push', source:'Your push', answer:'Pushed answer', control:'Size'}
export const modeFor = ({drug}) => Array.isArray(drug) ? pushMode : drugMode

export function recordedSettings(d) {
  const drug = d.kind === 'ours' ? d.name : d.recipe.blocks.map(b => [b.layer,b.neurons[0]])
  return {drug,strength:d.strength}
}

export const title = name => name[0].toUpperCase() + name.slice(1)
export const partName = p => p.part === 32 ? 'MLP' : 'Head ' + p.part
export const fullName = p => 'Layer ' + (p.layer + 1) + ' · ' + partName(p)
export const neuronName = ([l, n]) => 'Layer ' + (l + 1) + ' · Neuron ' + n
export const pair = p => [p.layer, p.part]
export const key = p => pair(p).join(',')
export const percent = n => Math.round(n * 100) + '%'

// Share the recipe in slider units. Never trust raw activation amounts from a URL.
// Resolve the coordinates against the current model on Run.
function check(value) {
  const bad = () => { throw Error('These settings are invalid.') }
  if (!value || Object.keys(value).length !== 2) bad()
  const {drug, strength} = value
  if (!Number.isFinite(strength) || strength < 0 || Number(strength.toFixed(2)) !== strength) bad()
  if (typeof drug === 'string') {
    if (!Object.hasOwn(drugs, drug) || strength > 1) bad()
  } else {
    if (!Array.isArray(drug) || !drug.length || drug.length > 10 || strength > 1.5) bad()
    for (const entry of drug) {
      if (!Array.isArray(entry) || entry.length !== 2 || !entry.every(Number.isInteger)) bad()
      const [l, n] = entry
      if (l < 0 || l >= 36 || n < 0 || n >= 12288) bad()
    }
    if (new Set(drug.map(String)).size !== drug.length) bad()
  }
  return {drug, strength}
}

export const encode = value => '#' + encodeURIComponent(JSON.stringify(check(value)))
export function decode(hash) {
  if (!hash.startsWith('#') || hash.length > 1024) throw Error('Invalid link.')
  return check(JSON.parse(decodeURIComponent(hash.slice(1))))
}

export function describe({drug, strength}, word) {
  if (typeof drug === 'string') return title(drug) + ' · strength ' + strength
  const name = word ? title(word) + (drug.length === 10 ? '' : ' (' + drug.length + ')')
    : String(drug) === '10,400' ? 'French' : drug.length === 1 ? neuronName(drug[0]) : drug.length + ' neurons'
  return name + ' · size ' + strength
}

export function nextTest(parts, tested, group, scanned, noScan = false) {
  if (!group) {
    const next = parts.filter(p => !tested.has(key(p))).sort((a,b) => (b.estimate ?? b.score) - (a.estimate ?? a.score))[0]
    if (next) return {part:next, hint:scanned ? 'Try the best remaining repair from the search.' : 'Try the untested part with the largest estimate.'}
    return {action:'group', hint:'Try all the parts together.'}
  }
  return scanned || noScan ? {action:'answers', hint:'Try another underlined word.'}
    : {action:'scan', hint:'Try searching all parts.'}
}

export function buildRecipe(settings, calibration) {
  const {drug, strength} = check(settings)
  if (typeof drug === 'string') return {drug: {kind: 'ours', name: drug}, strength}
  const blocks = drug.map(([layer, neuron]) => {
    const scale = calibration.get(String([layer, neuron]))?.amount_at_1
    if (!Number.isFinite(scale) || scale <= 0) throw Error('The size for this neuron is unavailable.')
    const amount = strength * scale / Math.sqrt(drug.length)
    if (amount > 400) throw Error('This push is too large. Try a smaller size.')
    return {kind: 'neurons', mode: 'add', layer, neurons: [neuron], amount}
  })
  const recipe = {format: 1, name: 'Selected neurons', when: 'both', blocks}
  return {drug: {kind: 'recipe', recipe}, strength: 1}
}

export function tokenText(text, ...others) {
  if (!text.trim() || others.some(s => s != null && s !== text && s.trim() === text.trim()))
    return text.replace(/\n/g,'↵').replace(/\s/g,'␣') || '∅'
  return text.trim()
}

// After the answers diverge the trace gives only one choice, with no known boundary.
export function possiblePiece(sober, prefix, normal) {
  const start = prefix + sober
  const rest = normal.startsWith(start) ? normal.slice(start.length) : ''
  return /[\p{L}\p{N}]$/u.test(sober) && (!rest || /^[\p{L}\p{M}\p{N}'’]/u.test(rest))
}

export function verdict(r) {
  const {back, returned, distinct} = r.random
  const total = back.length
  const win = total === 20 && r.beats >= 19 && r.back > r.noise && returned < 5
  let words = r.returned ? 'The normal word returned'
    : r.writes === r.drugged ? 'The chosen word stayed the same' : 'A different word appeared'
  if (returned >= 5) words += ' — '+(r.parts?.length > 1 ? 'this group is' : 'this part is')+' not special here.'
  return {words, win, random: returned+' of '+total+' random sets restored the normal word.',
    distinct: distinct+' different random sets', score: 'Beat ' + r.beats + ' of ' + total + ' random sets'}
}

export function guidance(done, fixed = false, mode = drugMode) {
  const retry = 'Try another '+mode.noun+' or question.'
  if (fixed) {
    if (done.same) return 'Both answers are the same. '+retry
    if (done.pick === null || !done.words.some(w => w.testable)) return 'No word here can be tested. '+retry
    return (done.broken ? 'The text broke down. ' : '') + 'Press an underlined word to see its recording.'
  }
  if (done.broken) return 'The text broke down. Try '+(mode === pushMode ? 'a smaller push.' : 'less strength.')
  if (done.same) return 'Both answers are the same. Try '+(mode === pushMode ? 'a larger push.' : 'more strength.')
  if (!done.words.some(w => w.testable)) return 'No word here can be tested. '+retry
  return 'Press an underlined word. A thicker line means more surprise for the normal model.'
}

export function best(back) {
  return back.map((score, i) => ({layer: Math.floor(i / 33), part: i % 33, score}))
    .filter(p => Number.isFinite(p.score))
    .sort((a, b) => b.score - a.score).slice(0, 10)
}

// One mark per source and destination. Keep the original trace intact for the list.
export function layout(parts, links, width, own = []) {
  const vertical = width < 900
  const sources = new Set(own.map(String))
  const ordered = parts.filter(p => !sources.has(key(p))).sort((a,b) => a.layer-b.layer || a.part-b.part)
  if (own.length) ordered.unshift({layers:own.map(([l])=>l+1).sort((a,b)=>a-b)})
  const height = vertical ? ordered.length * 64 + 12 : 318
  const center = vertical ? (width+138)/2 : 174
  const spread = vertical ? Math.min(160,(width-144)/2) : 136
  const nodes = ordered.map((p,i) => {
    const offset = Math.sin(i*2.4) * (vertical ? spread*.08 : 20)
    return {...p,i,
      x:vertical ? center+offset : width*(i+.5)/ordered.length,
      y:vertical ? 38+i*64 : center+offset}
  })
  const byId = new Map(nodes.map(n => [key(n),n]))
  const pairs = new Map(), strongest = new Map()
  for (const {from,to,share} of links) {
    const a = sources.has(String(from)) ? nodes[0] : byId.get(String(from))
    const b = byId.get(String(to))
    if (!a || !b || a.i >= b.i) continue
    const id = a.i+','+b.i
    if (pairs.get(id)?.share >= share) continue
    const edge = {a,b,share}
    pairs.set(id,edge)
    if (!strongest.has(b) || strongest.get(b).share < share) strongest.set(b,edge)
  }
  const edges = [...pairs.values()]
  for (const edge of edges) {
    const {a,b,share} = edge
    edge.primary = share >= .3 || strongest.get(b) === edge
    // Alternate sides and lift longer arcs farther from the row of nodes.
    const span = b.i-a.i
    const side = span%2 ? -1 : 1
    const bend = (5-span)*(vertical ? 6 : 10)
    const lane = center + side * spread * (.54 + .074*span)
    const mid = vertical ? (a.y+b.y)/2 : (a.x+b.x)/2
    edge.controls = vertical
      ? span === 1 ? [a.x,mid,b.x,mid] : [lane,a.y+bend,lane,b.y-bend]
      : span === 1 ? [mid,a.y,mid,b.y] : [a.x+bend,lane,b.x-bend,lane]
  }
  return {nodes,edges,vertical,height,total:links.length}
}

export const visible = (edge,node) => edge.primary || edge.a === node || edge.b === node
