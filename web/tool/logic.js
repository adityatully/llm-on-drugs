export const drugs = {
  stimulant: 'Sharpens attention and makes neurons respond more steeply.',
  hallucinogen: 'Loosens word choice by giving alternatives more weight.',
  deliriant: 'Weakens attention to your question more than to the answer.',
  euphoric: 'Pushes the writing toward a happier tone.',
  placebo: 'Pushes as hard as the Euphoric in a random direction.'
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
  const bad = () => { throw Error('This recipe is invalid. Choose a drug or select up to ten different neurons.') }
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
  if (!hash.startsWith('#') || hash.length > 1024) throw Error('Invalid recipe link.')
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

export function verdict(r) {
  const total = r.random.back.length
  const win = total === 20 && r.beats >= 19 && r.back > r.noise
  let words = 'A different word appeared'
  if (r.returned) words = 'The right word came back'
  else if (r.writes === r.drugged) words = 'Nothing changed'
  const random = r.returned && r.random.returned > 0 ? 'Random parts did this too'
    : r.random.returned ? 'Some random sets brought it back' : 'No random set brought it back'
  const distinct = r.random.distinct < 20 ? r.random.distinct + ' different random sets' : ''
  return {words, random, win, distinct, score: 'Beat ' + r.beats + ' of ' + total + ' random sets'}
}

export function guidance(done, fixed = false) {
  if (fixed) {
    if (done.same) return 'Both answers are the same. Try another drug or question.'
    if (!done.words.some(w => w.testable)) return 'No word here can be tested. Try another drug or question.'
    return (done.broken ? 'The text broke down. ' : '') + 'Press a word with a thicker underline to see its recording.'
  }
  if (done.broken) return 'This only broke the text. Try less strength or a smaller size.'
  if (done.same) return 'Both answers are the same. Try more strength or a larger size.'
  if (!done.words.some(w => w.testable)) return 'No word here can be tested. Try another question.'
  return 'Press an underlined word. A thicker line means more surprise for the normal model.'
}

export function best(back) {
  return back.map((score, i) => ({layer: Math.floor(i / 33), part: i % 33, score}))
    .filter(p => Number.isFinite(p.score))
    .sort((a, b) => b.score - a.score).slice(0, 10)
}

// Equal slots keep coincident layers and dense clusters individually selectable.
// Long links take the outer lanes, short ones join adjacent nodes directly.
export function layout(parts, links, width) {
  const vertical = width < 900
  const ordered = [...parts].sort((a, b) => a.layer - b.layer || a.part - b.part)
  const height = vertical ? ordered.length * 64 + 12 : 318
  const positions = [.45, .61, .36, .54, .69, .4, .63, .49, .33, .57]
  const nodes = ordered.map((p, i) => ({
    ...p, i,
    x: vertical ? width * (.64 + (positions[i] - .5) * .52) : width * (i + .5) / ordered.length,
    y: vertical ? 38 + i * 64 : 60 + positions[i] * 240
  }))
  const byId = new Map(nodes.map(n => [key(n), n]))
  const edges = []
  for (const {from, to, share} of links) {
    const a = byId.get(String(from)), b = byId.get(String(to))
    if (!a || !b || a.i >= b.i) continue
    const far = b.i - a.i > 1
    let controls
    if (vertical) {
      const x = width * (.86 + .013 * (b.i - a.i))
      const mid = (a.y + b.y) / 2
      controls = far ? [x, a.y + 24, x, b.y - 24] : [a.x, mid, b.x, mid]
    } else {
      const y = (a.y + b.y > 364) ? height + 8 + 4 * (b.i - a.i) : 32 - 3 * (b.i - a.i)
      const mid = (a.x + b.x) / 2
      controls = far ? [a.x + 35, y, b.x - 35, y] : [mid, a.y, mid, b.y]
    }
    edges.push({a, b, share, controls})
  }
  return {nodes, edges, vertical, height}
}
