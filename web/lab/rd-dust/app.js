import {model, camera, neurons, heads, smooth} from './model.js'
import {renderer, fallback, layerColor} from './light.js'

const $ = selector => document.querySelector(selector)
const text = (selector, value) => { $(selector).textContent=value }
const show = (selector, visible) => { $(selector).hidden=!visible }
const make = (tag, parent, content) => {
  const element=document.createElement(tag)
  if (content!==undefined) element.textContent=content
  parent.append(element)
  return element
}
const reduced=matchMedia('(prefers-reduced-motion: reduce)')
const canvas=$('canvas')
const count = test => Math.round(test.answers*test.french/100)+' of '+test.answers+' answers in French'
const format = n => n.toLocaleString('en-US')
const excerpt = test => test.examples[0].text.replaceAll('**','').match(/^.*?[.!?]/)[0]

async function start() {
  const response=await fetch('../french.json')
  if (!response.ok) throw Error('Recording unavailable')
  const graph=model(await response.json())
  const {tests, sourceNode, layers, later}=graph
  let paint
  try {
    paint=renderer(canvas,graph)
  } catch (error) {
    console.error(error)
    // A canvas with an allocated GL context cannot switch to 2D.
    const replacement=canvas.cloneNode()
    canvas.replaceWith(replacement)
    paint=fallback(replacement,graph)
  }
  const still=()=>reduced.matches || !paint.animated
  const duration=7.65
  let w,h,dpi,phone,now=0,time=0,hold=0,held=false,frame,previous
  let dirty=true
  let mode='intro', trail=[], branches=null
  const current=()=>trail.at(-1)
  const holds=document.querySelectorAll('.hold')
  const dot = (element,n,d) => {
    element.classList.toggle('head',n.kind==='head')
    element.style.setProperty('--size',d+'px')
    element.style.setProperty('--light',layerColor(n.layer,layers))
  }
  for (const n of graph.active) {
    n.el=make('i',$('#parts'))
    n.el.className='part '+n.role
    dot(n.el,n,8+10*Math.sqrt(n.weight))
  }

  text('#model span',graph.model.split('/').at(-1))
  text('#intro h1 span',format(layers*neurons))
  function outcome() {
    const test=held ? tests.held : tests.neuron
    const title=$('#outcome h1')
    title.textContent=excerpt(test)
    title.lang=held?'en':'fr'
    $('#outcome').classList.toggle('long',held)
    text('#outcome p',count(test))
    for (const button of holds) {
      button.textContent=(held?'Release ':'Hold ')+later+' parts'
      button.setAttribute('aria-pressed',String(held))
    }
  }

  function setMode(next) {
    dirty=true
    mode=next
    for (const id of ['intro','flight','result','explore']) show('#'+id,id===mode)
    show('#model',mode==='intro')
    show('#reset',mode!=='intro')
    show('#sampling',mode==='intro')
    show('#parts',mode==='result'||mode==='flight')
    branches=null
    if (mode==='explore') explore()
    if (mode==='result') outcome()
    if (mode==='flight') {
      show('#intro',true)
      $('#intro').inert=true
      text('#flight p',sourceNode.label)
      $('#flight p').style.opacity=0
    }
    if (mode==='intro') {
      $('#intro').inert=false
      $('#intro').style.opacity=1
    }
    if (!still() && mode!=='flight') {
      $('#'+mode).animate([{opacity:0,filter:'blur(6px)'},{opacity:1,filter:'blur(0)'}],
        {duration:560,easing:'ease-out'})
    }
    request()
  }

  function explore() {
    const n=current()
    text('#readout h1',n.name)
    $('#readout h1').classList.toggle('wide',n.name.length>8)
    text('#other',n.other.join(' · '))
    text('#readout p',n.label)
    show('#lens',n.kind==='neuron'||n.out.some(e=>e.b.kind==='neuron'))
    text('#back',trail.length>1?'← Previous part':'← Answer')
    text('#hint',n===sourceNode ? 'Pick a part from the first layer that reacted.'
      : !n.out.length ? 'This trace shows no further links from here.'
      : 'Choose a part to see where its signal goes.')
    if (held) text('#hint',count(tests.held)+' with the '+later+' parts held still.')
    const x=w*(phone ? .15 : .41), y=h*(phone ? .56 : .46)
    const focus=$('#focus')
    dot(focus,n,(phone ? 34:48)+(phone ? 20:30)*Math.sqrt(n.weight))
    focus.style.left=x+'px'
    focus.style.top=y+'px'
    const links=$('#links')
    links.replaceChildren()
    const shown=n.out.slice(0,4)
    branches=shown.map((edge,i)=>{
      const b=edge.b
      const endX=w*(phone ? .58:.715)
      const endY=y+(i-(shown.length-1)/2)*h*(phone ? .114:.152)
      if (!edge.tested) {
        const dash=make('i',links)
        dash.className='dash'
        dash.style.left=x+'px'
        dash.style.top=y+'px'
        dash.style.width=Math.hypot(endX-x,endY-y)+'px'
        dash.style.transform='rotate('+Math.atan2(endY-y,endX-x)+'rad)'
      }
      const button=make('button',links)
      button.className='branch'
      button.style.left=endX+'px'
      button.style.top=endY+'px'
      const part=make('i',button)
      part.className='endpoint'
      dot(part,b,(phone ? 11:16)+(phone ? 13:24)*Math.sqrt(edge.tested?edge.weight:b.weight))
      make('strong',button,b.name+' ›')
      const loss=edge.tested ? Math.round(edge.weight*100)+'% lost' : 'not tested'
      make('small',button,'Layer '+(b.layer+1)+' · '+loss)
      button.setAttribute('aria-label',b.name+', '+b.label+', '+loss)
      button.onclick=()=>{trail.push(b);setMode('explore')}
      return {edge,xy:[x,y,endX,endY],part}
    })
  }

  function request() {
    if (frame==null && !document.hidden) frame=requestAnimationFrame(tick)
  }
  function tick(stamp) {
    frame=null
    const dt=previous==null ? 0 : Math.min((stamp-previous)/1000,.12)
    previous=stamp
    if (!still()) now+=dt
    if (mode==='flight') {
      time=still()?duration:Math.min(duration,time+dt)
      if (time<.5) $('#intro').style.opacity=1-smooth(0,.42,time)
      else show('#intro',false)
      if (time===duration) setMode('result')
      $('#flight p').style.opacity=smooth(1.7,2.1,time)*(1-smooth(2.85,3.3,time))
    }
    const target=+held
    if (hold!==target || mode==='flight') dirty=true
    hold=still()?target:hold+Math.sign(target-hold)*Math.min(Math.abs(target-hold),dt*.98)
    if (Math.abs(target-hold)<.0001) hold=target
    const cam=camera(w,h,phone,graph,time)
    if (dirty) {
      dirty=false
      const dim = n => n.role==='later'?1-.85*smooth(0,.34,hold*1.34-(n.when-11)/21):1
      $('#haze').style.opacity=1-cam.fly
      if (branches) {
        $('#focus').style.opacity=dim(current())
        for (const b of branches) b.part.style.opacity=dim(b.edge.b)
      } else if (time>0) {
        for (const n of graph.active) {
          const [x,y]=cam.project(n.xyz,n.layer)
          const source=n===sourceNode
          const size=source ? 1+2.65*(1-smooth(2.4,3.9,time)) : 1
          const lit=source ? cam.ignition : smooth(n.when-.23,n.when,cam.front)
          n.el.style.opacity=lit*dim(n)
          n.el.style.transform='translate('+x+'px,'+y+'px) scale('+size*(phone ? .7:1)+')'
          if (source) n.el.style.setProperty('--burst',1-smooth(2.14,2.84,time))
        }
      }
    }
    paint.draw({w,h,dpi,phone,cam,now,time,hold,branches})
    if (!still() && (mode==='flight'||hold!==target||(!held &&
      (mode==='result'||branches?.some(b=>b.edge.tested))))) request()
    else previous=null
  }

  function resize() {
    dirty=true
    w=$('main').clientWidth
    h=$('main').clientHeight
    dpi=Math.min(devicePixelRatio,2)
    phone=w<700
    $('canvas').width=Math.round(w*dpi)
    $('canvas').height=Math.round(h*dpi)
    if (mode==='explore') explore()
    request()
  }
  window.addEventListener('resize',resize)
  reduced.addEventListener('change',request)
  document.addEventListener('visibilitychange',()=>{
    previous=null
    if (document.hidden) {cancelAnimationFrame(frame);frame=null}
    else request()
  })
  const finish=()=>{time=duration;setMode('result')}
  $('#start').onclick=()=>still()?finish():setMode('flight')
  $('#skip').onclick=finish
  $('#trace').onclick=()=>{trail=[sourceNode];setMode('explore')}
  $('#back').onclick=()=>{trail.pop();setMode(trail.length?'explore':'result')}
  $('#reset').onclick=()=>{
    trail=[]
    time=hold=0
    held=false
    setMode('intro')
  }
  for (const button of holds) button.onclick=()=>{
    dirty=true
    held=!held
    outcome()
    if (mode==='explore') explore()
    request()
  }

  function dialog(title) {
    text('#topic',title)
    const body=$('#copy')
    body.replaceChildren()
    $('dialog').showModal()
    $('dialog').scrollTop=0
    return (words,tag='p')=>make(tag,body,words)
  }
  $('#lens').onclick=()=>{
    const add=dialog('J-lens')
    add('The J-lens translates what a neuron writes into words. They give us a hint about its role. They can’t prove what it does.')
    const n=current()
    if (n.words.length) {
      add(n.label,'h3')
      add(n.words.map(w=>w.trim()).join(' · '))
    }
    add(graph.lens.replace('; ','. '))
  }
  $('#about').onclick=()=>{
    const add=dialog('The experiment')
    add('This is a recording. The “drug” turned up '+sourceNode.label.toLowerCase()+'. Qwen switched from English to French.')
    add(tests.sober.examples[0].question,'h3')
    for (const [test,label] of [[tests.sober,'Before'],[tests.neuron,'One neuron turned up']]) {
      add(label+' · '+count(test))
      add(excerpt(test))
    }
    add('Reading the light','h3')
    add(layers+' layers each contain '+format(neurons)+' MLP neurons and '+heads+' attention heads. Dots are neurons. Squares are heads. Violet turns to mint as the layers rise. Faint dust shows positions, without any activity measurement.')
    if (phone) add('On this screen the dust shows every eighth neuron.')
    add('Five parts reacted first. Dotted links are not tested. Streams follow tested links reachable from those parts. The timing illustrates layer order.')
    add('“Lost” shows how much of the receiving part’s response disappeared when the sender’s contribution was removed. Stream density and destination size use that fraction, capped at 100%. In the overview, size follows the strongest connected link.')
    add('Each stop shows up to four of the strongest links. For the untested first step we show the four parts with the most outgoing links.')
    add('Holding '+later+' parts','h3')
    add('The hold tests used a fixed push in place of the first five reactions. Holding the later parts at their normal values tested whether the group was needed.')
    for (const [test,label] of [[tests.drug,'Fixed push'],[tests.held,'Held'],[tests.held_random,'Random parts held'],[tests.only,'Only these parts allowed to change']])
      add(label+' · '+count(test))
    add('With the group held, the answer began “'+excerpt(tests.held)+'”')
    add('The group was needed in this test. Allowing only these parts to change did not restore French, so they are only part of the circuit.')
    add(graph.source)
  }
  resize()
  show('#status',false)
  $('main').setAttribute('aria-busy','false')
  setMode('intro')
}
start().catch(error=>{
  console.error(error)
  text('#status','Couldn’t open the recording. Reload to try again.')
})
