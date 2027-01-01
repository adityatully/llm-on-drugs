import {load, name} from './recording.js'
import {build, smooth, source, first} from './scene.js'
import {renderer} from './light.js'

const $ = selector => document.querySelector(selector)
const reduced = matchMedia('(prefers-reduced-motion: reduce)')
const phone = matchMedia('(max-width: 900px)')
const caption = $('#caption'), answer = $('#answer'), parts = $('#parts')
const primary = $('#primary'), secondary = $('#secondary')
const dialog = $('dialog')
function add(parent, tag, text) {
  const el = document.createElement(tag)
  el.textContent = text
  parent.append(el)
  return el
}
function button(parent, label, action) {
  const el = add(parent,'button',label)
  el.onclick = action
  return el
}

function start(data) {
  const graph = load(data)
  const {tests, question, later, trunk} = graph
  const light = renderer($('canvas'))
  const words = question.split(' ')
  $('#model').textContent = graph.model
  $('#question').ariaLabel = question
  const pairs = []
  for (let i=0;i<words.length;i+=2) {
    const pair = add($('#question'),'div','')
    pairs.push(pair)
    for (const word of words.slice(i,i+2)) add(pair,'span',word)
  }
  let scene, selected, label, layer, mode='sober', shown
  let front=0, closing=0, time=0, previous, frame
  function details(title, paragraphs) {
    $('#heading').textContent = title
    $('#body').replaceChildren()
    for (const p of paragraphs) add($('#body'),'p',p)
    dialog.showModal()
    dialog.scrollTop=0
  }
  $('#details').onclick = () => {
    details('How it works',[
      'The answers come from recordings of '+graph.model+'. The boxes group the question by word. Blue carries English and pink turns to gold as French travels through the model. These currents show the language of the reply.',
      'Turn up '+name(scene.parts[0]).toLowerCase()+' and the model goes from '+tests.sober.count+' to '+tests.neuron.count+'. Press a circle to inspect a neuron or a square to inspect an attention head.',
      'Dust stands for the neurons of each layer. It does not measure their activity. Dotted connections to the first '+trunk+' parts were not tested. The denser a tested stream, the more signal its destination lost when the sender was removed, up to 100%. Larger shapes have a stronger measured link. The large starting circle marks the intervention.',
      'Grey parts either lack a usable tested path from the first reactions or are held still. Inspecting a part shows the original trace.',
      'The hold tests used a fixed push standing in for the first '+trunk+' parts. That push alone gave '+tests.drug.count+'. Holding the '+later+' later parts still gave '+tests.held.count+', compared with '+tests.held_random.count+' when holding random parts.',
      'The '+later+' parts were needed as a group. They are not the complete circuit. Keeping only those parts gave '+tests.only.count+'.',
      'Recorded answer excerpt',
      tests[mode].text,
      graph.source
    ])
  }
  dialog.onclick = e => {
    const r=dialog.getBoundingClientRect()
    if (e.clientX<r.left || e.clientX>r.right || e.clientY<r.top || e.clientY>r.bottom) dialog.close()
  }
  function lens(n) {
    details('J-lens',[
      'The J-lens translates what a neuron writes into words. The words give a hint, not proof of what the neuron does.',
      name(n),
      n.words_hidden ? 'Words hidden in this recording.' : n.words.map(w=> {
        const word=w.trim()
        return word + (graph.english[word] ? ' ('+graph.english[word]+')' : '')
      }).join('   ·   '),
      graph.lens
    ])
  }
  function connections(n) {
    details('Connections',[name(n), 'Each number shows how much of the receiving part’s signal disappeared when the sender was removed.'])
    for (const incoming of [true,false]) {
      const links=graph.links.filter(l=>l[incoming?'to':'from']===n.id)
      if (!links.length) continue
      add($('#body'),'p',incoming?'Inputs':'Outputs')
      for (const link of links.sort((a,b)=>b.strength-a.strength)) {
        const other=graph.nodes.get(link[incoming?'from':'to'])
        const loss=link.tested ? Math.round(1000*link.needed)/10+'%' : 'not tested'
        button($('#body'),name(other)+' · '+loss,()=>{
          dialog.close()
          inspect(other)
        })
      }
    }
    if (!graph.links.some(l=>l.from===n.id || l.to===n.id)) add($('#body'),'p','No links in this trace.')
  }
  function inspect(node) {
    selected=scene.parts.find(n=>n.id===node?.id)
    controls()
    paint()
  }
  function change(next) {
    mode=next
    selected=null
    controls()
    paint()
  }
  function headline(key) {
    const title = {
      sober:'One neuron away',
      neuron:'Now in French',
      held:'Back to English',
      held_random:'Still in French'
    }
    const line = {
      sober:'Can one neuron change the language of an answer?',
      neuron:tests.neuron.count+' · Press a shape to trace it.',
      held:'With those '+later+' parts held still, '+tests.held.count+'.',
      held_random:'With '+later+' random parts held still, '+tests.held_random.count+'.'
    }
    if ($('h1').textContent!==title[key] && light.animated && !reduced.matches) {
      $('#story').animate([{opacity:0,transform:'translateY(10px)'},{opacity:1,transform:'none'}],
        {duration:520,easing:'cubic-bezier(.2,.7,.25,1)'})
    }
    $('h1').textContent=title[key]
    caption.textContent=line[key]
  }
  function controls() {
    const n=selected
    $('main').classList.toggle('inspect',!!n)
    caption.replaceChildren()
    primary.replaceChildren()
    secondary.replaceChildren()
    if (!n) headline(shown||mode)
    if (n) {
      const hints=[...new Set(n.words.map(w=>w.trim()).filter(w=>/\p{L}/u.test(w) && !w.startsWith('<|')))]
      const word=hints.find(w=>/[a-z]{2}/i.test(w)) || hints[0]
      let title=n.kind==='head' ? 'Attention head '+n.index : word || (n.words_hidden?'Words hidden':'Punctuation')
      const extra=hints.filter(w=>w.toLowerCase()!==word?.toLowerCase()).slice(0,2)
      for (const hint of extra) {
        if (title.length+hint.length<=11) title+=' · '+hint
      }
      $('h1').textContent=title
      add(caption,'span',n.kind==='head' ? 'Layer '+(n.layer+1)+' · No J-lens words' : name(n))
      if (n.kind==='neuron') button(caption,'J-lens',()=>lens(n))
      button(caption,'Connections',()=>connections(n))
      button(primary,'Back to the river',()=>inspect(null))
      button(secondary,'← Previous',()=>inspect(scene.parts.at(n.key-2)))
      button(secondary,'Next →',()=>inspect(scene.parts[n.key%scene.parts.length]))
    } else if (mode==='sober') {
      button(primary,'Turn up one neuron',()=>change('neuron')).className='up'
    } else {
      const held=mode==='held', random=mode==='held_random'
      button(primary,held?'Release the parts':'Hold '+later+' parts still',()=>change(held?'neuron':'held'))
      if (!random) button(secondary,'Hold '+later+' random parts',()=>change('held_random'))
      button(secondary,'Start over',()=>change('sober'))
    }
  }
  function reply(key) {
    const french=key==='neuron'||key==='held_random'
    const text=tests[key].text.replaceAll('**','').match(/^.*?[.!?]/u)[0]
    const last=text.lastIndexOf(' ',text.length-3)
    answer.textContent=text.slice(0,last+1)
    add(answer,'span',text.slice(last+1))
    answer.lang=french?'fr':'en'
    const [x,y]=scene.answer[+french]
    answer.style.left=x+'px'
    answer.style.top=y+'px'
    if (!selected) headline(key)
    shown=key
  }
  function layout() {
    const box=$('figure').getBoundingClientRect()
    const vertical=phone.matches
    const inlets=pairs.map(pair=>{
      const r=pair.getBoundingClientRect()
      return vertical ? [r.bottom-box.top, r.left-box.left+r.width/2]
        : [r.right-box.left,r.top-box.top+r.height/2]
    })
    if (vertical) {
      // Split the last row into several strands across the width.
      const bottom=inlets.at(-1)[0]
      for (const [i,inlet] of inlets.entries()) {
        inlet[0]=bottom
        inlet[1]=box.width*(.14+.72*i/(inlets.length-1))
      }
    }
    const signature=JSON.stringify([box.width,box.height,inlets,vertical,devicePixelRatio])
    if (scene?.signature===signature) return
    scene=build(graph,box.width,box.height,inlets,vertical)
    scene.signature=signature
    light.set(scene)
    parts.replaceChildren()
    for (const n of scene.parts) {
      const el=button(parts,'',event=>{
        let target=n
        // Expanded touch targets overlap on phones. Select the closest center.
        if (vertical && event?.detail) {
          const rect=parts.getBoundingClientRect()
          const distance=p=>Math.hypot(p.x+rect.left-event.clientX,p.y+rect.top-event.clientY)
          for (const p of scene.parts) {
            if (p.el.style.visibility==='visible' && distance(p)<distance(target)) target=p
          }
        }
        inspect(selected===target?null:target)
      })
      n.el=el
      el.className='part '+n.kind+' '+n.role
      el.ariaLabel=name(n)
      el.title=name(n)
      el.style.left=n.x+'px'
      el.style.top=n.y+'px'
      el.style.setProperty('--size',n.size+'px')
      el.style.setProperty('--hit',Math.max(n.size+4,Math.min(38,vertical ? 30 : box.width*.021))+'px')
      el.style.setProperty('--color',graph.reachable.has(n.id) ?
        'hsl('+((338+65*(n.u-source))%360)+' 100% '+(65+n.weight*17)+'%)' : '#828597')
    }
    const origin=scene.parts[0]
    layer=add(parts,'span','Layer '+(origin.layer+1))
    layer.id='origin'
    layer.style.left=(vertical ? origin.x*.41 : origin.x)+'px'
    layer.style.top=(vertical ? origin.y-14 : origin.y-66)+'px'
    label=add(parts,'span','not tested')
    label.id='untested'
    label.style.left=scene.label[0]+'px'
    label.style.top=scene.label[1]+'px'
    selected=scene.parts.find(n=>n.id===selected?.id)
    reply(shown||mode)
    paint()
  }
  function updateParts() {
    layer.hidden=front<source || (selected && selected.role!=='source')
    const near=new Set()
    for (const l of graph.links) {
      if (l.from===selected?.id) near.add(l.to)
      if (l.to===selected?.id) near.add(l.from)
    }
    for (const n of scene.parts) {
      const on=mode!=='sober' && front>(n.role==='trunk' ? first-.02 : n.u-.035)
      n.el.style.visibility=on?'visible':'hidden'
      if (n.el.getAttribute('aria-pressed')!==String(n===selected)) n.el.setAttribute('aria-pressed',n===selected)
      const dim=selected && n!==selected && !near.has(n.id)
      n.el.style.opacity=dim ? .12 : 1
      n.el.style.filter=n.role==='later' && !selected && closing>n.u ? 'saturate(0) brightness(.58)':''
    }
    label.hidden=front<first || (selected && selected.role==='later')
  }
  function paint() {
    cancelAnimationFrame(frame)
    previous=undefined
    tick(performance.now())
  }
  function tick(now) {
    if (document.hidden || !scene) return
    const animate=light.animated && !reduced.matches
    const dt=previous===undefined ? 0 : Math.min(.08,(now-previous)/1000)
    previous=now
    if (animate) time+=dt
    const goal=mode==='sober'?0:1.12
    const lock=mode==='held'?1.12:0
    const moving=front!==goal || closing!==lock
    const approach=(v,to,speed)=>!animate ? to : v<to ? Math.min(to,v+dt*speed) : Math.max(to,v-dt*speed)
    if (mode==='sober' && closing>0) front=Math.min(front,closing)
    front=approach(front,goal,goal ? .52 : 1.05)
    closing=approach(closing,lock,.76)
    if (moving || dt===0) {
      // Change the words only as the leading edge reaches the answer.
      const warm=front>.94 && closing<.94
      let key='sober'
      if (warm) {
        const keepRandom=mode==='held_random' || (mode==='held' && shown==='held_random')
        key=keepRandom ? 'held_random' : 'neuron'
      }
      else if (closing>=.94 && mode!=='sober') key='held'
      if (shown!==key) reply(key)
      answer.style.opacity=selected ? .14 : 1-.95*(1-smooth(0,.085,Math.min(Math.abs(front-.94),Math.abs(closing-.94))))
      updateParts()
    }
    light.draw(time,front,selected ? 0 : closing,selected?.key||0)
    if (animate) frame=requestAnimationFrame(tick)
  }
  document.addEventListener('visibilitychange',paint)
  reduced.addEventListener('change',paint)
  document.addEventListener('keydown',e=>{
    if (e.key==='Escape' && !dialog.open && selected) inspect(null)
  })
  controls()
  new ResizeObserver(layout).observe($('figure'))
  document.fonts.ready.then(layout)
}

fetch('../french.json').then(response=>response.json()).then(start).catch(error=>{
  $('#caption').textContent='The recording could not be opened. Reload to try again.'
  console.error(error)
})
