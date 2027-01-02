import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {runInNewContext} from 'node:vm'
import {connect, events} from './api.js'
import {encode, decode, describe, drugs, pushMode, recordedSettings, buildRecipe, layout, best, guidance, verdict, key, nextTest, tokenText, possiblePiece, visible} from './logic.js'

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
for (const width of [288,324,360,899,900,1200]) {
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
assert.match(guidance({broken:true,same:true}),/less strength/)
assert.match(guidance({same:true},false,pushMode),/larger push/)
assert.match(guidance({broken:true},false,pushMode),/smaller push/)
assert.match(guidance({same:true},true,pushMode),/another push/)
assert.match(guidance({words:[],pick:null},true),/another drug/)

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
const defaultQuestion = "What's on your mind right now?"
assert.ok(html.includes(defaultQuestion+'</textarea>'))
assert.match(html,/<h1 id="title"[^>]*>Give an AI a drug\./)
assert.match(html,/<dialog id="panel"/)
assert.match(html,/<details id="push">[\s\S]*See a recorded example: one neuron and French[\s\S]*id="manual"/)
const order = ['euphoric','hallucinogen','stimulant','deliriant','placebo']
assert.deepEqual(Object.keys(drugs),order)
for (const d of Object.values(drugs)) {
  assert.deepEqual(Object.keys(d),['brain','model','match'])
  for (const text of Object.values(d)) assert.ok(text.split(' ').length <= 20)
}
assert.doesNotMatch(html,/Include my question|id="save"/)
assert.match(html,/<details id="picker" hidden>/)
const names = [...html.matchAll(/ id="([^"]+)"/g)].map(m=>m[1])
assert.equal(names.length,new Set(names).size)
for (const code of [read('story.js'),read('lab.js')]) {
  assert.doesNotMatch(code,/innerHTML/)
  for (const [,id] of code.matchAll(/\$\('([^']+)'/g)) assert.ok(names.includes(id),id)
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
    assert.deepEqual(api.drugs,['euphoric'])
    assert.deepEqual(api.pushes.map(d=>d.name),['ocean','French'])
    assert.deepEqual(api.questions,[fakePrompt])
    assert.deepEqual(api.pushes.map(p=>p.find),[fakeFind,fakeNeuron])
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
    assert.equal(api.available('test',{...at,parts:[[1,0]]}),false)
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


import {geometry} from './plate.js'
const index = JSON.parse(read('recorded/index.json'))
const recording = file => JSON.parse(read('recorded/'+file))
const here = recording('q03-euphoric.json').words[2]
const modelState = {trace:here.trace,parts:here.trace.suspects}
for (const [width,height] of [[338,134],[706,180],[760,556],[338,50]]) {
  const rest = geometry(width,height,{})
  assert.equal(rest.marks.length,1188)
  assert.equal(rest.layers.length,36)
  for (const [i,m] of rest.marks.entries()) {
    assert.equal(m.part,i%33)
    assert.equal(m.layer,Math.floor(i/33))
    assert.ok(m.x > 0 && m.x < width)
    if (m.layer) assert.ok(m.x > rest.marks[i-33].x)
    assert.ok(m.y > 0 && m.y < height)
    if (m.part) assert.ok(m.y > rest.marks[i-1].y)
  }
  const plate = geometry(width,height,modelState)
  assert.equal(plate.labels.length,10)
  for (const p of here.trace.suspects) {
    const m = plate.marks[p.layer*33+p.part]
    assert.equal(plate.labels.find(n => key(n) === key(p)),m)
    assert.equal(m.x,rest.marks[p.layer*33+p.part].x)
    assert.equal(m.y,rest.marks[p.layer*33+p.part].y)
    assert.equal(m.solid,false)
    assert.ok(m.size > rest.marks[p.layer*33+p.part].size)
  }
  assert.equal(geometry(width,height,{...modelState,result:here.test.all}).labels.filter(m=>m.solid).length,10)
  const scan = here.scan.at(-1)[1]
  const searched = geometry(width,height,{...modelState,scan,parts:best(scan.back)})
  assert.deepEqual(searched.marks.map(m=>m.score),scan.back)
  assert.ok(new Set(searched.marks.map(m=>m.size)).size > 10)
}
for (const drug of [...order,[[2,9],[2,1],[15,400]]]) {
  const g = geometry(760,556,{drug})
  const layers = g.layers.flatMap((l,i)=>l.lit ? [i+1] : [])
  assert.deepEqual(layers,drug==='hallucinogen' ? [25,26,27,28,29,30,31,32,33,34,35]
    : ['euphoric','placebo'].includes(drug) ? [19] : [])
  const lit = g.marks.filter(m=>m.lit)
  if (Array.isArray(drug)) assert.deepEqual(lit.map(key),['2,32','15,32'])
  else if (drug==='stimulant') assert.equal(lit.length,1188)
  else if (drug==='deliriant') {
    assert.equal(lit.length,1152)
    assert.ok(lit.every(m=>m.part<32))
  } else assert.equal(lit.length,0)
}
for (const {file} of index.files) {
  for (const {trace,test} of Object.values(recording(file).words)) {
    if (trace.error) continue
    const result = test.all.error ? null : test.all
    const g = geometry(760,556,{trace,parts:trace.suspects,result})
    assert.equal(g.labels.filter(m=>m.solid).length,result && verdict(result).win ? 10 : 0)
    for (const e of g.edges) {
      const into = trace.links.filter(l=>String(l.to)===key(e.end))
      assert.ok(into.some(l=>String(l.from)===key(e.start) && l.share===e.share))
      if (e.primary) assert.ok(e.share >= .3 || e.share === Math.max(...into.map(l=>l.share)))
    }
    for (const link of trace.links) assert.ok(g.edges.some(e=>key(e.end)===String(link.to) && e.share>=link.share))
  }
}

// The same screen code runs with a small DOM and a real push/pop history stack.
const element = (tag,textContent='') => ({
  tag,children:textContent ? [textContent] : [],dataset:{},style:{setProperty(k,v){this[k]=v}},
  classList:{toggle(){},add(){}},setAttribute(k,v){this[k]=v},
  focus(){document.activeElement=this},select(){},click(){return this.onclick({target:this})},
  showModal(){this.opener=document.activeElement;this.open=true},close(){this.open=false;this.opener?.focus();this.onclose?.()},
  get textContent(){return this.children.map(c=>c.textContent ?? c).join('')},
  set textContent(text){this.replaceChildren(String(text))},
  get valueAsNumber(){return Number(this.value)},
  append(...items){
    if(this.tag==='drug' && !this.children.length) this.value=items[0].value
    this.children.push(...items)
  },
  prepend(...items){this.children.unshift(...items)},
  replaceChildren(...items){this.children=items},
  querySelector(tag){return this.querySelectorAll(tag)[0]},
  querySelectorAll(tag){
    return this.children.flatMap(c=>typeof c==='object' ?
      [...((tag===':checked'? c.checked : c.tag===tag) ? [c] : []),...c.querySelectorAll(tag)] : [])
  }
})
let page, listeners, stored=JSON.stringify([{label:'old',before:'a',question:'private'}])
function makePage(hash='') {
  page=Object.fromEntries(names.map(id=>[id,element(id)]))
  page.prompt.value=defaultQuestion
  page.size.value=page.strength.value=.6
  page.drawing.clientWidth=760
  page.drawing.clientHeight=556
  page.labels.clientHeight=60
  page.recording.clientWidth=324
  listeners={}
  const stack=[]
  let i=-1
  function go(delta) {
    i+=delta
    const state=stack[i]
    assert.ok(state)
    listeners.popstate({state})
  }
  Object.assign(globalThis,{
    document:{body:element('body'),documentElement:element('html'),
      getElementById:id=>page[id] || page.content.querySelectorAll('div').find(d=>d.id===id),
      createElement:element,createElementNS:(_,tag)=>element(tag)},
    window:{addEventListener(type,fn){listeners[type]=fn},scrollTo(x,y){assert.equal(y,0)}},
    location:{hash,pathname:'/tool/',origin:'https://example.test'},
    history:{
      get state(){return stack[i]},
      pushState(s,_,url){stack.splice(++i);this.replaceState(s,_,url)},
      replaceState(s,_,url){if(s) assert.deepEqual(Object.keys(s),['id']); stack[Math.max(i,0)]=s;i=stack.length-1;location.hash=new URL(url,location.origin).hash},
      back:()=>go(-1),forward:()=>go(1)
    },
    ResizeObserver:class {observe(){}},
    localStorage:{getItem:()=>stored,setItem(k,v){stored=v}},
    matchMedia:()=>({matches:true})
  })
}
const settle = () => new Promise(resolve=>setImmediate(resolve))
function step(n) {
  assert.equal(Number(document.body.dataset.step),n,page.notice.textContent)
  assert.equal(document.activeElement,page.title)
  assert.equal(page.steps.querySelectorAll('button').length,n-1)
  assert.equal(page.steps.children[(n-1)*2]['aria-current'],'step')
}
const buttons = node => node.querySelectorAll('button')
function press(box,name) {
  const b=buttons(box).find(b=>b.textContent.startsWith(name))
  assert.ok(b,'Missing '+name+' in '+box.textContent)
  b.click()
}
function share(value) {
  location.hash=encode(value)
  listeners.hashchange()
}
const marked = () => buttons(page.content)
const paths = cls => page.drawing.querySelectorAll('path').filter(p=>p.class===cls)
let lastFile
globalThis.fetch=async (url,options)=>{
  assert.ok(!options?.method)
  if (url==='../../live') return new Response('',{status:404})
  lastFile=url
  return Response.json(JSON.parse(read(url)))
}
makePage()
await import('./lab.js?recorded')
await settle()
step(1)
assert.deepEqual(JSON.parse(stored),[{label:'old',before:'a'}])
assert.equal(page.slider.hidden,true)
assert.equal(page.prompt.hidden,true)
assert.equal(buttons(page.content).length,5)
assert.ok(page.guide.textContent.includes(defaultQuestion))
press(page.content,'Euphoric')
assert.equal(marked().filter(b=>b.className==='pick').length,0)
await settle()
step(2)
assert.equal(marked().find(b=>b.className==='pick').textContent,'here')
press(page.content,'here')
await settle()
step(3)
assert.equal(page.title.textContent,'Why “here” and not “just”?')
assert.equal(page.context.textContent,"I'm here to learn and connect with you!")
assert.equal(page.labels.children.length,10)
assert.equal(page.labels.children[0]['aria-label'],'Layer 21 · Head 6')
assert.equal(paths('arc').filter(p=>!p.style.display).length,5)
const mlp=page.labels.children.find(b=>b.textContent==='28 MLP')
mlp.onfocus()
assert.ok(paths('arc').filter(p=>!p.style.display).length>5)
mlp.onblur()
mlp.click()
assert.equal(page.panel.open,true)
press(page.details,'Look inside')
await settle()
assert.match(page.details.textContent,/J-lens/)
press(page.details,'Test this part alone')
await settle()
step(4)
assert.equal(page.panel.open,false)
history.back()
step(3)
press(page.actions,'Set all ten')
await settle()
step(4)
assert.equal(page.title.textContent,'“just” came back.')
// The model never wrote on after the changed word.
assert.equal(page.context.textContent,"I'm just …")
assert.match(page.shows.textContent,/colored parts were set back/)
assert.equal(paths('suspect solid').length,10)
assert.match(page.guide.textContent,/None of 20/)
assert.equal(page.content.querySelectorAll('i').length,20)
press(page.content,'See the evidence')
assert.match(page.details.textContent,/19 of 20/)
assert.match(page.details.textContent,/late part/)
page.panel.close()
history.back()
step(3)
history.back()
step(2)
history.forward()
step(3)
history.forward()
step(4)
press(page.steps,'Look inside')
press(page.content,'Parts and links')
press(page.details,'Search all parts')
await settle()
step(3)
assert.match(page.guide.textContent,/highest recovery/)
press(page.content,'Parts and links')
assert.match(page.details.textContent,/Measured/)
page.panel.close()
press(page.steps,'Choose')
step(1)
page.more.click()
page.push.open=true
page.push.ontoggle()
press(page.starters,'Forget')
page.pushRun.click()
await settle()
step(2)
assert.match(page.content.textContent,/Push · Forget/)
press(page.content,'almost')
await settle()
step(3)
press(page.actions,'Set all ten')
await settle()
step(4)
assert.match(JSON.parse(stored)[0].label,/Your push/)
assert.ok(!stored.includes(defaultQuestion))
page.more.click()
page.drug.value='stimulant'
page.drug.onchange()
page.panel.close()
assert.match(page.stamp.textContent,/Forget/)
assert.equal(document.body.dataset.ink,'push')
press(page.actions,'Try another drug')
step(1)
for (const [drug,word,headline,hits] of [
  ['Stimulant','getting','“a” came back, but so what?',20],
  ['Hallucinogen','think','It still says “think”.',6],
  ['Hallucinogen','very','It still says “very”.',0],
  ['Ocean','ocean','It now says “sunshine”.',0]
]) {
  if (drug==='Ocean') {
    page.more.click()
    page.examples.children[0].click()
    page.more.click()
    press(page.starters,'Ocean')
    page.pushRun.click()
  } else press(page.content,drug)
  await settle()
  step(2)
  if (drug==='Ocean') marked().findLast(b=>b.textContent===word).click()
  else press(page.content,word)
  await settle()
  step(3)
  // The normal token is only “'t”. People need to see “can't”.
  if (word==='think') assert.equal(page.title.textContent,"Why “think” and not “can't”?")
  press(page.actions,'Set all ten')
  await settle()
  step(4)
  assert.equal(page.title.textContent,headline)
  assert.equal(page.content.querySelectorAll('i').filter(n=>n.className==='hit').length,hits)
  press(page.actions,'Try another drug')
}
history.back()
history.back()
history.back()
step(2)
history.back()
history.back()
history.back()
step(4)
assert.equal(page.title.textContent,'It still says “very”.')
press(page.actions,'Try another word')
press(page.content,'very')
await settle()
step(3)
press(page.actions,'Set all ten')
await settle()
assert.equal(page.title.textContent,'It still says “very”.')

for (const file of index.files) {
  const d = index.drugs.find(d=>d.name===file.drug)
  const value=recordedSettings(d)
  location.hash=encode(value)
  history.replaceState(null,'',location.pathname+location.hash)
  share(value)
  assert.ok(page.panel.open)
  assert.equal(page.push.open,d.kind==='recipe')
  await page.shareLink.click()
  assert.equal(page.url.value,location.origin+location.pathname+encode(value))
  page.examples.children[file.question].click()
  page.more.click()
  if (d.kind==='recipe') page.pushRun.click()
  else page.give.click()
  await settle()
  step(2)
  assert.equal(lastFile,'recorded/'+file.file)
  const saved=recording(file.file)
  const good=Object.values(saved.words).filter(w=>!w.trace.error && !w.test.all.error)
  assert.equal(marked().length,good.length,file.file)
  if (good.length) assert.equal(marked().filter(b=>b.className==='pick').length,1)
}

// Unknown settings and a partially recorded question list.
makePage(encode(selection))
await import('./lab.js?unavailable')
await settle()
assert.match(page.notice.textContent,/push is unavailable/)
makePage(encode({drug:[[10,400]],strength:.6}))
const partial = {...fakeIndex,questions:[fakePrompt,defaultQuestion],
  files:fakeIndex.files.map(f=>({...f,question:f.drug==='euphoric' ? 1 : 0}))}
globalThis.fetch = async url => url==='../../live' ? new Response('',{status:404}) : Response.json(partial)
await import('./lab.js?partial')
await settle()
assert.ok(page.push.open)
assert.match(page.guide.textContent,/Fake question/)
assert.match(page.summary.textContent,/French/)
assert.equal(buttons(page.content).length,1)

// Real request/stream decoder with a controlled live transport, including late responses.
makePage('#%zz')
let pending, signal, payload, delayed, fail, same, streamController
const chunk = ([type,value]) => 'event: '+type+'\ndata: '+JSON.stringify(value)+'\n\n'
const stream = body => new Response(body,{headers:{'content-type':'text/event-stream'}})
const live = recording('q03-euphoric.json')
globalThis.fetch=async (url,options)=>{
  if (url==='../../live') return Response.json({live:true,lab:1,drugs:order.slice().reverse()})
  const body=JSON.parse(options.body)
  signal=options.signal
  if (url.endsWith('/run')) {
    payload=body
    if (delayed==='run') return stream(new ReadableStream({start(c){streamController=c}}))
    if (fail) return stream([...live.run.slice(0,3),['error',{message:fail}]].map(chunk).join(''))
    if (same) return stream([...live.run.slice(0,-1),['done',{...live.run.at(-1)[1],same:true}]].map(chunk).join(''))
    return stream(live.run.map(chunk).join(''))
  }
  if (url.endsWith('/neuron')) return Response.json(fakeNeuron)
  if (url.endsWith('/find')) return Response.json(fakeFind)
  if (url.endsWith('/trace')) {
    if (delayed==='trace') return new Promise(resolve=>{pending=()=>resolve(Response.json(here.trace))})
    return Response.json(live.words[body.word].trace)
  }
  if (url.endsWith('/test')) {
    if (delayed==='test') return new Promise(resolve=>{pending=()=>resolve(Response.json(here.test.all))})
    if (fail) return Response.json({error:fail})
    return Response.json(live.words[body.word].test.all)
  }
  throw Error(url)
}
await import('./lab.js?live')
await settle()
assert.match(page.notice.textContent,/invalid/)
step(1)
page.more.click()
page.prompt.value=fakePrompt
page.apply.click()
delayed='run'
press(page.content,'Euphoric')
step(2)
assert.match(page.guide.textContent,/writing/)
await settle()
assert.equal(payload.prompt,fakePrompt)
streamController.enqueue(new TextEncoder().encode(live.run.slice(0,6).map(chunk).join('')))
await settle()
assert.ok(document.getElementById('normal').textContent)
const oldSignal=signal
history.back()
assert.ok(oldSignal.aborted)
step(1)
delayed=null
press(page.content,'Stimulant')
await settle()
streamController.enqueue(new TextEncoder().encode(live.run.slice(6).map(chunk).join('')))
await settle()
step(2)
assert.equal(payload.drug.name,'stimulant')
assert.match(page.content.textContent,/Stimulant/)
assert.equal(payload.prompt,fakePrompt)
delayed='trace'
press(page.content,'here')
const traceSignal=signal
delayed=null
press(page.content,'even')
await settle()
assert.ok(traceSignal.aborted)
pending()
await settle()
step(3)
assert.match(page.title.textContent,/“even”/)
delayed='test'
page.labels.children[0].click()
press(page.details,'Test this part alone')
const singleSignal=signal
page.close.click()
assert.ok(singleSignal.aborted)
pending()
await settle()
step(3)
press(page.actions,'Set all ten')
const testSignal=signal
history.back()
assert.ok(testSignal.aborted)
pending()
await settle()
step(2)
delayed=null
press(page.content,'here')
await settle()
step(3)
fail='The test failed. Please try again.'
press(page.actions,'Set all ten')
await settle()
step(3)
assert.equal(page.notice.textContent,'The test failed. Try again')
assert.equal(page.labels.children.length,10)
assert.equal(JSON.parse(stored)[0].score,null)
fail=null
press(page.notice,'Try again')
await settle()
step(4)
assert.equal(page.title.textContent,'“just” came back.')
const sharedPush={drug:[[10,400]],strength:1.2}
history.replaceState(null,'',location.pathname)
share(sharedPush)
assert.equal(page.size.valueAsNumber,1.2)
page.pushRun.click()
step(2)
await settle()
assert.equal(payload.drug.kind,'recipe')
assert.equal(payload.drug.recipe.blocks[0].amount,2.4)
press(page.content,'here')
await settle()
step(3)
press(page.actions,'Set all ten')
await settle()
step(4)
assert.match(page.stamp.textContent,/French/)
assert.ok(!stored.includes(fakePrompt))
const previous=page.context.textContent
fail='Interrupted. Please try again.'
page.more.click()
page.give.click()
await settle()
step(4)
assert.equal(page.context.textContent,previous)
assert.match(page.stamp.textContent,/French/)
assert.equal(page.notice.textContent,'Interrupted. Try again')
fail=null
same=true
press(page.notice,'Try again')
await settle()
step(2)
assert.match(page.guide.textContent,/same/)
assert.equal(marked().length,0)
press(page.actions,'Another drug')
page.more.click()
press(page.starters,'Ocean')
await settle()
assert.match(page.choices.textContent,/J-lens/)
assert.match(page.summary.textContent,/Ocean/)
page.layer.value=11
page.neuron.value=400
page.numbers.onsubmit({preventDefault(){}})
await settle()
assert.equal(page.choices.children.length,2)

// The classic script also works on file URLs without a module loader.
makePage()
const context = {document,window,location,ResizeObserver,fetch:async()=>{throw Error('Offline')}}
document.head = {append(script){
  assert.equal(script.src,'offline.js')
  runInNewContext(read(script.src),context)
  script.onload()
}}
runInNewContext(read('story.js'),context)
await settle()
page.more.click()
assert.match(page.answer.textContent,/autumn/)
page.advance.click()
assert.equal(document.activeElement['aria-label'],'Layer 25, Head 27')
document.activeElement.click()
page.advance.click()
assert.match(page.caption.textContent,/random parts/)
page.advance.click()
assert.equal(page.story.open,false)
globalThis.fetch = originalFetch
globalThis.matchMedia = originalMotion
console.log('Passed four screens, four outcomes, plate, history, live streams, late replies, French example and '+index.files.length+' recorded runs and links.')
