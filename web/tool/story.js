// The recording also runs as a classic script where file URLs block module imports.
;(() => {
  function element(tag, text, cls) {
    const el = document.createElement(tag)
    if (text != null) el.textContent = text
    if (cls) el.className = cls
    return el
  }
  function place(parent, el, x, y) {
    el.style.left = x + 'px'
    el.style.top = y + 'px'
    parent.append(el)
    return el
  }
  function svg(parent, tag, attrs = {}) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag)
    for (const [name, value] of Object.entries(attrs)) el.setAttribute(name, value)
    parent.append(el)
    return el
  }
  // Trace the two sides of a shrinking ribbon along the normal of a cubic.
  function ribbon(a, b, [cx, cy, dx, dy], share) {
    const left = [], right = []
    for (let i = 0; i <= 40; i++) {
      const t = i / 40, u = 1 - t
      const axis = (p,c,d,q) => [
        u**3*p + 3*u*u*t*c + 3*u*t*t*d + t**3*q,
        u*u*(c-p) + 2*u*t*(d-c) + t*t*(q-d)
      ]
      const [x, vx] = axis(a.x, cx, dx, b.x)
      const [y, vy] = axis(a.y, cy, dy, b.y)
      const h = (1 + 5 * share * u) / (Math.hypot(vx,vy) || 1)
      left.push([x-vy*h, y+vx*h])
      right.unshift([x+vy*h, y-vx*h])
    }
    return 'M' + left.concat(right).map(p => p.map(v => v.toFixed(1)).join(',')).join('L') + 'Z'
  }

  function draw(box, layout) {
    const {height, vertical, nodes, edges} = layout
    box.replaceChildren()
    box.style.height = height + 'px'
    box.classList.toggle('vertical', vertical)
    const canvas = svg(box, 'svg', {'aria-hidden': true})
    nodes.forEach((n, i) => {
      const tick = (i ? '' : 'Layer ') + (n.layer+1)
      if (vertical) {
        svg(canvas, 'line', {x1: '50%', x2:'100%', y1:n.y, y2:n.y, stroke:'var(--rule)'})
        place(box, element('span', tick, 'number'), 27, n.y)
      } else {
        svg(canvas, 'line', {x1:n.x, x2:n.x, y1:28, y2:height-10, stroke:'var(--rule)'})
        place(box, element('span', tick, 'number'), n.x, 14)
      }
    })
    const lines = svg(canvas, 'g')
    for (const {a,b,share,controls,dim} of edges) {
      if (share == null) {
        svg(lines, 'path', {d:'M'+[a.x,a.y]+'C'+controls+' '+[b.x,b.y], fill:'none',
          stroke:'var(--soft)', 'stroke-width':2, 'stroke-dasharray':'2 6'})
      } else {
        svg(lines, 'path', {d:ribbon(a,b,controls,share), fill:dim ? 'var(--rest)' : 'var(--push)'})
      }
    }
    for (const n of nodes) {
      const node = element(n.action ? 'button' : 'div', null, 'node ' + n.shape)
      const mark = element('i')
      if (n.color) mark.style.background = mark.style.borderColor = n.color
      if (n.ask) node.classList.add('ask')
      node.setAttribute('aria-label', 'Layer ' + (n.layer+1) + ', ' + n.name)
      if (!n.action) node.setAttribute('role','img')
      else node.onclick = n.action
      if (n.selected) node.classList.add('selected')
      node.append(mark)
      place(box,node,n.x,n.y)
      const label = element('span', n.label, 'label')
      if (n.clue) label.append(element('span','“' + n.clue + '”','clue'))
      place(box,label,vertical ? 61 : n.x + (n.dx || 0), vertical ? n.y : n.y + n.dy)
    }
  }
  const $ = id => document.getElementById(id)
  const ids = ['b10 n400','b11 n7347','b19 head 4','b20 n1112','b24 head 27','b26 n3381','b30 n12111']
  const coords = [[70,196],[250,146],[490,180],[640,253],[800,140],[960,225],[1130,92]]
  const curves = [
    [0,1,160,196,160,146],[1,4,380,-10,640,10],[1,2,330,160,400,184],
    [1,3,330,280,500,296],[2,3,560,180,560,253],[2,4,600,178,700,146],
    [4,5,880,142,880,225],[4,6,920,140,1000,92]
  ]
  let data, step = 4, lastWidth
  function recording(force) {
    if (!data || step === 4) return
    const width = $('recording').clientWidth, vertical = width < 800
    if (!force && lastWidth === width) return
    lastWidth = width
    const nodes = ids.map((id,i) => {
      const part = data.nodes.find(n => n.id === id)
      const head = part.kind === 'head'
      const name = (head ? 'Head ' : 'Neuron ') + part.index
      const [x,y] = coords[i]
      const lit = step === 1 || step === 2 || (step === 3 && i < 2)
      const ask = step === 1 && i === 4
      return {
        layer:part.layer, name, label:head || !i ? name : '',
        clue:part.words[i === 0 ? 2 : 0]?.trim(),
        x:vertical ? width * (.73 + (y - 100) / 1100) : x * width / 1200,
        y:vertical ? 35 + i * 61 : y, dx:i === 1 ? -44 : i === 4 ? 42 : 0,
        dy:[53,-40,-39,41,-43,41,41][i],
        shape:head ? 'head' : !i ? 'source' : '', color:lit ? 'var(--push)' : null,
        dim:step === 2 && (i === 0 || i === 3), selected:step === 2 && i === 4,
        ask, action:ask ? () => go(2) : null
      }
    })
    const edges = curves.map(([i,j,...control]) => {
      const link = data.links.find(l => l.from === ids[i] && l.to === ids[j])
      const a = nodes[i], b = nodes[j], mid = (a.y + b.y)/2
      const lane = width * (i === 1 && j === 4 ? .97 : .48)
      const mobile = j-i === 1 ? [a.x,mid,b.x,mid] : [lane,a.y+20,lane,b.y-20]
      return {a,b,share:link.tested ? Math.min(1,link.needed) : null,
        controls:vertical ? mobile : control.map((v,k) => k%2 ? v : v*width/1200),
        dim:step === 2 && i !== 4 && j !== 4}
    })
    draw($('recording'), {nodes,edges,vertical,height:vertical ? 438 : 324})
  }

  function render() {
    const {nodes, tests, links} = data
    const later = nodes.filter(n => n.role === 'later').length
    const trunk = nodes.filter(n => n.role === 'trunk').length
    const q = tests.sober.examples[0].question
    const sentence = test => test.examples.find(e => e.question === q).text.replaceAll('**','').match(/^[^.!?]+[.!?]/u)[0]
    const count = t => Math.round(t.answers*t.french/100) + ' of ' + t.answers
    const test = [tests.sober, tests.neuron, tests.neuron, tests.held][step]
    const french = test === tests.neuron
    $('question').textContent = q
    $('answer').textContent = sentence(test)
    $('answer').classList.toggle('fr', french)
    $('answer').lang = french ? 'fr' : 'en'
    $('count').replaceChildren()
    if (french) $('count').append('Normally ',element('q',sentence(tests.sober)),'  ·  ')
    if (step === 3) $('count').append(later + ' later parts held still  ·  ')
    $('count').append(element('b',count(test)), ' answers in French')
    $('next').hidden = false
    $('instruction').hidden = !step
    $('instruction').replaceChildren(['','Something inside carried this. ','Head 27 ','The French is gone. '][step],
      element('span',['','Press Head 27.','carries information between words.','Is that special to these parts?'][step]))
    $('advance').hidden = step === 1
    $('advance').textContent = ['Turn up neuron 400','','Can we stop the French?','Back to the lab'][step]
    recording(true)
    const caption = $('caption')
    caption.replaceChildren()
    if (step === 1) {
      caption.append(element('p','Words in quotes are J-lens clues. They hint at what a neuron pushes the model to say.','small'),
        element('p',ids.length + ' of the ' + nodes.length + ' parts we measured. A thicker line means restoring the earlier part removed more of the push’s effect on the next one. Dotted means untested.','small'))
    } else if (step === 2) {
      const loss = links.find(l => l.from === ids[1] && l.to === ids[4]).needed
      const left = element('p'), right = element('p')
      left.append(element('strong','When we restore neuron 7347, '),'Head 27 loses ' + Math.round(loss*100) + '% of the change the push caused.')
      const clues = [5,6].map(i => element('q',nodes.find(n => n.id === ids[i]).words[0].trim()))
      right.append(element('strong','Restoring Head 27 reduces the change in two later neurons. '),'Their J-lens clues are ',clues[0],' and ',clues[1],'.')
      caption.append(left,right)
    } else if (step === 3) {
      for (const [t,title] of [[tests.held,'Hold the '+later+' later parts'],[tests.held_random,'Hold '+later+' random parts']]) {
        const col = element('div')
        col.append(title + '　',element('b',count(t)+' in French'),element('div',sentence(t),'say result' + (t.french ? ' fr' : '')))
        caption.append(col)
      }
      caption.append(element('p','In both tests a fixed push stood in for the first '+trunk+' parts after neuron 400.','small note'))
    }
    if (step !== 1) caption.append(element('p','Quoted words in the circuit are J-lens hints.','small note'))
  }
  function go(n) {
    step = n
    if (step === 4) {
      $('story').close()
      if ($('panel').open) $('panel').close()
      return
    }
    if (!$('story').open) $('story').showModal()
    $('previous').hidden = !n
    if (data) render()
    const focus = !n || !data ? $('lead') : n === 1 ? $('recording').querySelector('button') : $('advance')
    focus.focus()
    if (!n) $('story').scrollTop = 0
  }
  // File URLs can block modules. Keep the measured walkthrough accessible there.
  $('more').onclick = () => go(0)
  $('example').onclick = () => go(0)
  $('advance').onclick = () => go(step+1)
  $('previous').onclick = () => go(step-1)
  $('back').onclick = () => go(4)
  $('theme').onclick = e => e.target.textContent = document.documentElement.classList.toggle('paper') ? 'Evening' : 'Paper'
  $('story').onclose = () => { step = 4 }
  new ResizeObserver(() => recording(false)).observe($('recording'))
  window.addEventListener('hashchange', () => { if (location.hash && step !== 4) go(4) })

  async function recorded() {
    for (const url of ['french.json','../lab/french.json']) {
      try {
        const response = await fetch(url)
        if (response.ok) return await response.json()
      } catch { /* Try the next location on static hosts. */ }
    }
    // File URLs and standalone copies can use the same measured subset.
    return new Promise((resolve, reject) => {
      const script = document.createElement('script')
      script.src = 'offline.js'
      script.onload = () => resolve(window.offlineFrench)
      script.onerror = reject
      document.head.append(script)
    })
  }
  recorded().then(value => {
    data = value
    if ($('story').open) render()
  }).catch(() => { $('question').textContent = 'The recording could not load.' })
})()
