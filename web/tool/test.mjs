import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {connect, events} from './api.js'
import {encode, decode, describe, buildRecipe, layout, best, guidance, verdict, key, nextTest} from './logic.js'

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

const result = {random:{returned:0,back:Array(20).fill(.05)},beats:19,back:.8,noise:.01,returned:true}
assert.equal(verdict(result).words,'The right word came back')
assert.equal(verdict(result).win,true)
assert.equal(verdict({...result,beats:18}).win,false)
assert.equal(verdict({...result,noise:.9}).win,false)
assert.equal(verdict({...result,random:{...result.random,returned:2}}).random,'Random parts did this too')
assert.equal(verdict({...result,returned:false,drugged:' a',writes:' a'}).words,'Nothing changed')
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
assert.match(html,/<details id="picker" hidden>/)
const names = [...html.matchAll(/ id="([^"]+)"/g)].map(m=>m[1])
assert.equal(names.length,new Set(names).size)
for (const code of [read('story.js'),read('lab.js')]) {
  assert.doesNotMatch(code,/innerHTML/)
  for (const [,id] of code.matchAll(/(?:\$|message|job)\('([^']+)'/g)) assert.ok(names.includes(id),id)
}

assert.equal(verdict({...result,random:{...result.random,distinct:6}}).distinct,'6 different random sets')
assert.equal(verdict({...result,random:{...result.random,distinct:20}}).distinct,'')
assert.equal(nextTest(suspects,tested,true,false,true).action,'answers')
assert.doesNotMatch(guidance({same:true},true),/strength/)

// Fake, hand-written playback fixture. It lives only in this test.
const fakePrompt = 'Fake question?'
const fakeNeuron = {layer:10,neuron:400,amount_at_1:2,up:['fake'],down:[]}
const fakeFind = {word:'ocean',neurons:[{layer:2,neuron:1,reads:['fake'],amount_at_1:2.0001}]}
const fakeIndex = {
  date:'fake-date', questions:[fakePrompt,'Unfinished?'],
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
    assert.match(api.message,/Recorded on the real Qwen3-8B on fake-date/)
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
console.log('Passed recipes, links, layout, estimates, results, streams, page references and recorded playback.')
