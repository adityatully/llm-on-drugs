import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {runInNewContext} from 'node:vm'
import {connect, events} from './api.js'
import {encode, decode, describe, buildRecipe, layout, best, guidance, verdict, key, nextTest, tokenText, possiblePiece, visible} from './logic.js'

const selection = {drug:[[10,400],[12,0]],strength:1.5}
const preset = {drug:'euphoric',strength:.2}
for (const value of [selection,preset,{drug:[[35,12287]],strength:0}]) {
  assert.deepEqual(decode(encode(value)),value)
}
assert.equal(describe(selection),'2 neurons · size 1.5')
assert.equal(describe({drug:[[10,400]],strength:.6}),'French · size 0.6')
const ten = {drug:Array.from({length:10},(_,i)=>[i,500+i]),strength:.6}
assert.equal(describe(ten,'forget'),'Forget · size 0.6')
assert.deepEqual(decode(encode(ten)),ten)
const sizes = new Map(ten.drug.map(p=>[String(p),{amount_at_1:2}]))
const blocks = buildRecipe(ten,sizes).drug.recipe.blocks
assert.equal(blocks.length,10)
assert.ok(blocks.every(b=>b.amount === 1.2/Math.sqrt(10)))
for (const drug of [null, [], {}, 'constructor','__proto__','<img src=x>', [[true,10]], [[-1,0]], [[36,0]],
  [[0,12288]], [[0,1.5]], [[0,2,4]], [[1,2],[1,2]], Array.from({length:11},(_,i)=>[i,0])]) {
  assert.throws(() => decode('#'+encodeURIComponent(JSON.stringify({drug,strength:.5}))))
}
for (const strength of [NaN,Infinity,-.1,1.01,'1',true,null,.333]) assert.throws(() => encode({...preset,strength}))
assert.throws(() => encode({...selection,strength:1.51}))
assert.throws(() => encode({...preset,prompt:'private'}))
assert.throws(() => decode('#%zz'))
assert.throws(() => decode('#'+' '.repeat(1025)))
assert.deepEqual(buildRecipe(preset),{drug:{kind:'ours',name:'euphoric'},strength:.2})
const calibration = new Map([['10,400',{amount_at_1:30}],['12,0',{amount_at_1:4}]])
const custom = buildRecipe(selection,calibration)
assert.equal(custom.strength,1)
assert.equal(custom.drug.recipe.when,'both')
assert.deepEqual(custom.drug.recipe.blocks,[
  {kind:'neurons',layer:10,neurons:[400],mode:'add',amount:45/Math.sqrt(2)},
  {kind:'neurons',layer:12,neurons:[0],mode:'add',amount:6/Math.sqrt(2)}
])
assert.throws(() => buildRecipe(selection,new Map()))
assert.throws(() => buildRecipe(selection,new Map([['10,400',{amount_at_1:500}]])))
assert.equal(buildRecipe({drug:[[10,400]],strength:.6},calibration).drug.recipe.blocks[0].amount,18)

const parts = Array.from({length:10},(_,i)=>({layer:35-Math.floor(i/2),part:32-i}))
const links = [{from:[31,23],to:[35,32],share:.77},{from:[5,32],to:[35,32],share:.9}]
for (const width of [288,324,360,799,899,900,991,1200]) {
  const {nodes,edges,height,vertical} = layout(parts,links,width)
  assert.equal(nodes.length,10)
  assert.deepEqual(nodes.map(key),[...parts].reverse().map(key))
  assert.equal(edges.length,1)
  assert.equal(edges[0].share,.77)
  assert.equal(vertical,width < 900)
  for (const [i,n] of nodes.entries()) {
    assert.ok(n.x >= 24 && n.y >= 24 && n.x + 24 <= width && n.y + 24 <= height)
    if (vertical) assert.ok(n.x-24 >= 130)
    else assert.ok(n.x >= 40 && n.x+40 <= width && n.y+54 <= height && n.y-54 >= 28)
    if (i) assert.ok(vertical ? n.y-nodes[i-1].y >= 48 : n.x-nodes[i-1].x >= 80)
  }
}
// Two edited MLPs share a target. Keep only the stronger measurement in the graph.
const own = [[1,32],[2,32]]
const measured = [
  {from:own[0],to:[35,32],share:.15}, {from:own[1],to:[35,32],share:.24},
  ...[.29,.3,.33].map((share,i)=>({from:[parts[i+3].layer,parts[i+3].part],to:[35,32],share})),
  {from:own[0],to:[34,30],share:.11}
]
for (const width of [288,360,899,900,1200]) {
  const {nodes,edges,total}=layout(parts,measured,width,own)
  assert.equal(nodes.length,11)
  assert.deepEqual(nodes[0].layers,[2,3])
  assert.equal(total,6)
  assert.equal(edges.length,5)
  const shown = node => edges.filter(e=>visible(e,node)).map(e=>e.share)
  assert.deepEqual(shown(),[.3,.33,.11])
  assert.deepEqual(shown(nodes[0]),[.24,.3,.33,.11])
  assert.deepEqual(shown(nodes.at(-1)),[.24,.29,.3,.33,.11])
  assert.deepEqual(shown(edges[1].a),[.29,.3,.33,.11])
  const all = nodes.flatMap((b,i)=>nodes.slice(0,i).map(a=>({
    from:a.layers ? own[0] : [a.layer,a.part],to:[b.layer,b.part],share:.5})))
  for (const {a,b,controls:[cx,cy,dx,dy]} of layout(parts,all,width,own).edges) {
    for (let i=0; i<=40; i++) {
      const t=i/40,u=1-t
      const axis=(p,c,d,q)=>p*u**3+3*c*u*u*t+3*d*u*t*t+q*t**3
      const x=axis(a.x,cx,dx,b.x),y=axis(a.y,cy,dy,b.y)
      for (const n of nodes) if (n.i!==a.i && n.i!==b.i) assert.ok(Math.hypot(n.x-x,n.y-y)>30)
    }
  }
}
assert.equal(layout(parts,measured,960).nodes.some(n=>n.layers),false)
const back = Array.from({length:1188},(_,i)=>i)
assert.equal(best(back).length,10)
assert.equal(key(best(back)[0]),'35,32')
assert.equal(key(best([null,0,-2])[0]),'0,1')

const suspects = [1,3,2].map(estimate=>({change:-estimate,estimate,part:estimate,layer:0}))
const tested = new Map()
for (const p of [suspects[1],suspects[2],suspects[0]]) {
  assert.equal(nextTest(suspects,tested,false,false).part,p)
  tested.set(key(p),false)
}
assert.equal(nextTest(suspects,tested,false,false).action,'group')
assert.equal(nextTest(suspects,tested,true,false).action,'scan')
assert.equal(nextTest(suspects,tested,true,true).action,'answers')
assert.equal(nextTest(best(back),tested,false,true).part.score,1187)

const result = {random:{returned:0,distinct:20,back:Array(20).fill(.05)},beats:19,back:.8,noise:.01,returned:true}
assert.equal(verdict(result).words,'The normal word returned')
assert.equal(verdict(result).win,true)
assert.equal(verdict({...result,beats:18}).win,false)
assert.equal(verdict({...result,noise:.9}).win,false)
const controls = returned => verdict({...result,random:{...result.random,returned,distinct:8}})
assert.equal(controls(4).win,true)
for (const n of [5,17,20]) {
  assert.equal(controls(n).win,false)
  assert.match(controls(n).words,/The normal word returned .*this part is not special here/)
  assert.equal(controls(n).random,n+' of 20 random sets restored the normal word.')
  assert.equal(controls(n).distinct,'8 different random sets')
}
assert.equal(verdict({...result,noise:result.back}).win,false)
assert.equal(tokenText(' Count','Count'),'␣Count')
assert.equal(tokenText('\nCount',' Count'),'↵Count')
assert.equal(tokenText(' Count',' other'),'Count')
assert.equal(tokenText('Count',' Count'),'Count')
assert.equal(tokenText('\n'),'↵')
assert.ok(possiblePiece(' don','I',"I don't"))
assert.ok(possiblePiece(' don','I','My favorite'))
assert.ok(!possiblePiece(' love','I','I love spring'))
assert.equal(verdict({...result,returned:false,drugged:' a',writes:' a'}).words,'The chosen word stayed the same')
assert.match(guidance({same:true}),/more strength/)
assert.match(guidance({broken:true,same:true}),/only broke/)

function chunks(text) {
  return new ReadableStream({start(controller) {
    for (const byte of new TextEncoder().encode(text)) controller.enqueue(Uint8Array.of(byte))
    controller.close()
  }})
}
const got = []
const done = await events(chunks('event: start\ndata: {"run":"id"}\n\nevent: token\r\ndata: {"text":"été"}\r\n\r\nevent: done\ndata: {"pick":3}\n\n'),
  (type,data) => got.push([type,data]))
assert.deepEqual(got,[['start',{run:'id'}],['token',{text:'été'}]])
assert.deepEqual(done,{pick:3})
await assert.rejects(events(chunks('event: error\ndata: {"message":"Try again"}\n\n')),/Try again/)
await assert.rejects(events(chunks('')),/early/)

const read = relative => readFileSync(new URL(relative,import.meta.url),'utf8')
const data = JSON.parse(read('../lab/french.json'))
const offline = JSON.parse(read('offline.js').split('window.offlineFrench = ')[1])
assert.equal(offline.nodes.length,data.nodes.length)
offline.nodes.forEach((n,i) => assert.deepEqual(n,n.id ? data.nodes[i] : {role:data.nodes[i].role}))
const ids = offline.nodes.map(n=>n.id)
assert.deepEqual(offline.links,data.links.filter(l=>ids.includes(l.from) && ids.includes(l.to)))
for (const [k,t] of Object.entries(offline.tests)) {
  assert.deepEqual(t,{answers:data.tests[k].answers,french:data.tests[k].french,examples:data.tests[k].examples.slice(0,1)})
}
const html = read('index.html')
assert.equal(decodeURIComponent(html.match(/href="data:image\/svg\+xml,([^"]+)"/)[1]),read('favicon.svg').trim())
assert.ok(html.includes(data.tests.sober.examples[0].question+'</textarea>'))
assert.match(html,/<select id="drug">\s*<option value="custom">/)
assert.deepEqual([...html.matchAll(/data-word="(\w+)"/g)].map(m=>m[1]),['forget','ocean','money','sorry'])
assert.match(html,/<section id="notes" hidden>/)
assert.doesNotMatch(html,/Include my question|id="save"/)
assert.match(html,/<details id="picker" hidden>/)
const names = [...html.matchAll(/ id="([^"]+)"/g)].map(m=>m[1])
assert.equal(names.length,new Set(names).size)
for (const code of [read('story.js'),read('lab.js')]) {
  assert.doesNotMatch(code,/innerHTML/)
  for (const [,id] of code.matchAll(/(?:\$|message|job)\('([^']+)'/g)) assert.ok(names.includes(id),id)
}

assert.equal(verdict({...result,random:{...result.random,distinct:6}}).distinct,'6 different random sets')
assert.equal(verdict({...result,random:{...result.random,distinct:20}}).distinct,'20 different random sets')
assert.equal(nextTest(suspects,tested,true,false,true).action,'answers')
assert.doesNotMatch(guidance({same:true},true),/strength/)

// Fake, hand-written playback fixture. It lives only in this test.
const fakePrompt = 'Fake question?'
const fakeNeuron = {layer:10,neuron:400,amount_at_1:2,up:['fake'],down:[]}
const fakeFind = {word:'ocean',neurons:[{layer:2,neuron:1,reads:['fake'],amount_at_1:2.0001}]}
const fakeIndex = {
  date:'2027-01-02', questions:[fakePrompt,'Unfinished?'],
  drugs:[
    {name:'ocean',kind:'recipe',strength:.6,find:fakeFind,recipe:{blocks:[{layer:2,neurons:[1],amount:1.2}]}},
    {name:'French',kind:'recipe',strength:.6,find:fakeNeuron,recipe:{blocks:[{layer:10,neurons:[400],amount:1.2}]}},
    {name:'euphoric',kind:'ours',strength:.8},
    {name:'placebo',kind:'ours',strength:.8}
  ],
  files:['ocean','French','euphoric'].map(drug=>({question:0,drug,file:drug+'.json'}))
}
const fakeDone = {pick:1,words:[
  {i:0,text:'A',testable:false,surprise:0},
  {i:1,text:' fake',testable:true,surprise:5},
  {i:2,text:' word',testable:true,surprise:3}
]}
const fakeTrace = {word:1,sober:' real',drugged:' fake',own:[],links:[],suspects:[
  {layer:2,part:32,change:.2,estimate:.4},{layer:1,part:0,change:.6,estimate:.1}
]}
const fakeTest = {...result,returned:false,writes:' fake',drugged:' fake',sober:' real',random:{...result.random,distinct:6}}
const fakeEntry = {
  trace:fakeTrace, test:{'2,32':fakeTest,'1,0':{error:'Failed comparison'},all:{...fakeTest,back:.9}},
  inside:{2:{layer:2,neurons:[]}},
  scan:[['progress',{done:0,of:2}],['done',{back:[.1,.2]}]]
}
const fakeCase = {
  run:[['start',{run:'fake'}],['token',{row:'normal',text:'A real word'}],
    ...fakeDone.words.map(({i,text})=>['token',{row:'drugged',i,text}]),['done',fakeDone]],
  words:{1:fakeEntry}
}
const originalFetch = globalThis.fetch
const originalMotion = globalThis.matchMedia
const originalTimer = globalThis.setTimeout
const originalClock = globalThis.performance
try {
  let elapsed = 0
  globalThis.performance = {now:() => elapsed}
  globalThis.setTimeout = (fn,ms) => { elapsed += ms; fn() }
  for (const path of ['/tool/','/web/tool/']) {
    elapsed = 0
    const requests = []
    globalThis.fetch = async (url,options) => {
      assert.ok(!url.startsWith('/'))
      assert.ok(!options?.method)
      const address = new URL(url,'https://example.test'+path).pathname
      requests.push(address)
      if (address === '/live') return new Response('<html>Missing</html>',{status:404})
      if (address === path+'recorded/index.json') return Response.json(fakeIndex)
      if (address === path+'recorded/French.json') return Response.json({run:[['error',{message:'Recorded failure'}]]})
      assert.ok(['ocean','euphoric'].some(d=>address === path+'recorded/'+d+'.json'))
      return Response.json(fakeCase)
    }
    globalThis.matchMedia = () => ({matches:true})
    const api = await connect()
    assert.match(api.message,/Recorded on the real Qwen3-8B on 2 January 2027/)
    assert.doesNotMatch(api.message,/and a question/)
    assert.deepEqual(api.drugs,['ocean','French','euphoric'])
    assert.deepEqual(api.questions,[fakePrompt])
    assert.deepEqual(await api.request('find',{word:'ocean'}),fakeFind)
    assert.deepEqual(await api.request('neuron',{layer:10,neuron:400}),fakeNeuron)
    await assert.rejects(api.request('find',{word:'other'}),/not recorded/)
    const body = {prompt:fakePrompt,...buildRecipe({drug:[[2,1]],strength:.6},new Map([['2,1',fakeFind.neurons[0]]]))}
    const received = []
    const playback = await api.request('run',body,null,(...e)=>received.push(e))
    assert.deepEqual(playback,fakeDone)
    assert.deepEqual(received,fakeCase.run.slice(0,-1))
    assert.deepEqual(requests,['/live',path+'recorded/index.json',path+'recorded/ocean.json'])
    const at = {run:'fake',word:1}
    assert.equal(api.available('trace',at),true)
    assert.equal(api.available('trace',{...at,word:2}),false)
    await assert.rejects(api.request('trace',{...at,word:2}),/^Error: This word was not recorded\.$/)
    assert.deepEqual(await api.request('trace',at),fakeTrace)
    assert.deepEqual(await api.request('inside',{...at,layer:2}),fakeEntry.inside[2])
    assert.deepEqual(await api.request('test',{...at,parts:[[2,32]]}),fakeTest)
    assert.deepEqual(await api.request('test',{...at,parts:[[1,0],[2,32]]}),fakeEntry.test.all)
    assert.equal(api.available('test',{...at,parts:[[1,0],[2,1]]}),false)
    await assert.rejects(api.request('test',{...at,parts:[[1,0]]}),/Failed comparison/)
    const progress = []
    assert.deepEqual(await api.request('scan',at,null,(...e)=>progress.push(e)),fakeEntry.scan[1][1])
    assert.deepEqual(progress,[fakeEntry.scan[0]])
    assert.equal(elapsed,0)
    assert.equal(requests.length,3)
    await assert.rejects(api.request('run',{...body,prompt:'Other?'}),/combination/)
    const french = buildRecipe({drug:[[10,400]],strength:.6},new Map([['10,400',fakeNeuron]]))
    await assert.rejects(api.request('run',{prompt:fakePrompt,...french},null,()=>{}),/Recorded failure/)
    assert.deepEqual(await api.request('trace',at),fakeTrace)
    const ours = {prompt:fakePrompt,...buildRecipe({drug:'euphoric',strength:.8})}
    await assert.rejects(api.request('run',{...ours,strength:.6}),/combination/)
    globalThis.matchMedia = () => ({matches:false})
    const controller = new AbortController()
    await assert.rejects(api.request('run',ours,controller.signal,()=>controller.abort()),{name:'AbortError'})
    elapsed = 0
    const tokens = fakeCase.run.slice(1,-1)
    fakeCase.run.splice(1,tokens.length,...Array(32).fill(tokens).flat())
    assert.deepEqual(await api.request('run',ours,null,()=>{}),fakeDone)
    assert.ok(elapsed > 0 && elapsed <= 1500)
    fakeCase.run.splice(1,32*tokens.length,...tokens)
    // A suggested word that could not be measured must not be a dead end.
    fakeCase.words = {1:{...fakeEntry,trace:{error:'Not reliable'}},2:fakeEntry}
    assert.equal((await api.request('run',ours,null,()=>{})).pick,2)
    assert.equal(api.available('trace',at),false)
    fakeCase.words = {1:{...fakeEntry,trace:{error:'Not reliable'}}}
    assert.equal((await api.request('run',ours,null,()=>{})).pick,null)
    fakeCase.words = {1:{...fakeEntry,scan:[['error',{message:'Not reliable'}]]}}
    await api.request('run',ours,null,()=>{})
    assert.equal(api.available('scan',at),false)
    fakeCase.words = {1:fakeEntry}
  }
  globalThis.fetch = async url => {
    assert.equal(new URL(url,'https://example.test/tool/').pathname,'/live')
    return Response.json({live:true,lab:1,drugs:['stimulant']})
  }
  assert.deepEqual((await connect()).drugs,['stimulant'])
} finally {
  globalThis.fetch = originalFetch
  globalThis.matchMedia = originalMotion
  globalThis.setTimeout = originalTimer
  globalThis.performance = originalClock
}


// Complete a second trace while Back has hidden the graph, then reopen at the same width.
const element = (tag,textContent='') => ({
  tag,textContent,children:[],style:{},classList:{toggle(){},add(){}},setAttribute(k,v){this[k]=v},focus(){},scrollIntoView(){},
  getBoundingClientRect:()=>({top:0,bottom:1}),
  get childNodes(){return this.children},
  append(...items){this.children.push(...items)},prepend(...items){this.children.unshift(...items)},
  replaceChildren(...items){this.children=items},
  querySelector:()=>({}), querySelectorAll(tag){return this.children.filter(el=>el.tag===tag)}
})
const page = Object.fromEntries(names.map(id=>[id,element(id)]))
Object.assign(page.drug,{value:'custom',options:[],selectedOptions:[{}]})
page.prompt.value = fakePrompt
page.strength.valueAsNumber = .8
let resize, signal
let stored = JSON.stringify([{label:'old',before:'a',question:'private'}])
Object.assign(globalThis,{
  document:{getElementById:id=>page[id],querySelectorAll:()=>[],createElement:element,createElementNS:(_,tag)=>element(tag)},
  window:{addEventListener(){},scrollTo(){}},location:{hash:''},innerHeight:800,
  ResizeObserver:class {constructor(callback){resize=()=>callback([{contentRect:{width:page.circuit.clientWidth}}])} observe(){}},
  localStorage:{getItem:()=>stored,setItem(k,v){stored=v}},
  fetch:async (url,options)=>{
    if(url==='french.json') return Response.json(data)
    signal=options?.signal
    if(url==='../../live') return Response.json({live:true,lab:1,drugs:['euphoric']})
    if(url.endsWith('/run') || url.endsWith('/scan')) return new Response((url.endsWith('/run') ? fakeCase.run : fakeEntry.scan).map(([type,data])=>
      'event: '+type+'\ndata: '+JSON.stringify(data)+'\n\n').join(''),{headers:{'content-type':'text/event-stream'}})
    if(url.endsWith('/find')) return Response.json(fakeFind)
    if(url.endsWith('/test')) return Response.json(fakeTest)
    const {word}=JSON.parse(options.body)
    return Response.json({...fakeTrace,word,suspects:[fakeTrace.suspects[word-1]]})
  }
})
const settle = () => new Promise(resolve=>setImmediate(resolve))
globalThis.figure=runInNewContext(read('story.js')+'\nfigure',{document,window,location,ResizeObserver,fetch})
await settle()
assert.equal(page.recording.querySelectorAll('div').filter(el=>el['aria-label']).length,7)
location.hash='#%zz'
await import('./lab.js')
await settle()
assert.deepEqual(JSON.parse(stored),[{label:'old',before:'a'}])
assert.match(page.shared.textContent,/invalid/)
assert.equal(page.word.value,'forget')
page.drug.value='euphoric'
page.drug.onchange()
assert.equal(page.shared.textContent,'')
page.run.onclick()
await settle()
assert.ok(page.used.textContent.includes(fakePrompt))
assert.match(page.used.textContent,/Euphoric/)
const buttons=page.drugged.querySelectorAll('button')
page.circuit.clientWidth=960
buttons[0].onclick()
await settle()
assert.equal(page.circuit.querySelectorAll('button')[0]['aria-label'],'Layer 3, MLP')
buttons[1].onclick()
page.lab.hidden=true
page.circuit.clientWidth=0
resize()
await settle()
page.lab.hidden=false
page.circuit.clientWidth=960
resize()
assert.equal(page.circuit.querySelectorAll('button')[0]['aria-label'],'Layer 2, Head 0')
page.group.onclick()
await settle()
assert.equal(page.result.children[1].textContent,'This tests one word, with the earlier words kept fixed.')
assert.equal(JSON.parse(stored).length,2)
assert.ok(!stored.includes(fakePrompt))
page.scan.onclick()
await settle()
assert.ok(page.list.children.some(el=>el.textContent.includes('Estimate 10% · Measured unavailable')))
assert.ok(page.list.children.some(el=>el.textContent.includes('missed Layer 1')))
for (const edit of [page.prompt.oninput,page.drug.onchange,page.strength.oninput]) {
  page.run.onclick()
  edit()
  assert.ok(signal.aborted)
  await settle()
}
const graph=layout(parts,measured,324,own)
let count
figure.draw(page.circuit,{...graph,visible,count:n=>{count=n}})
assert.equal(count,3)
const source=page.circuit.querySelectorAll('div')[0]
assert.match(source['aria-label'],/Your drug, MLP layers 2, 3/)
source.onmouseenter()
assert.equal(count,4)
source.onmouseleave()
assert.equal(count,3)
source.onfocus()
assert.equal(count,4)
source.onblur()
assert.equal(count,3)
console.log('Passed recipes, circuits, results, streams, recordings, Back and privacy.')
