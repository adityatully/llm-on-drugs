// The recording also runs as a classic script where file URLs block module imports.
const figure = (() => {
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
  function ink(t) {
    return t < .5 ? 'color-mix(in oklab,var(--d2) ' + t*200 + '%,var(--d1))'
      : 'color-mix(in oklab,var(--d3) ' + (t*200-100) + '%,var(--d2))'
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

  function draw(box, layout, animate) {
    const {height, vertical, nodes, edges} = layout
    box.replaceChildren()
    box.style.height = height + 'px'
    box.classList.toggle('vertical', vertical)
    const canvas = svg(box, 'svg', {'aria-hidden': true})
    nodes.forEach((n, i) => {
      if (n.layers) return
      const tick = (i && !nodes[i-1].layers ? '' : 'Layer ') + (n.layer+1)
      if (vertical) {
        svg(canvas, 'line', {x1: '50%', x2:'100%', y1:n.y, y2:n.y, stroke:'var(--line)'})
        place(box, element('span', tick, 'number'), 27, n.y)
      } else {
        svg(canvas, 'line', {x1:n.x, x2:n.x, y1:28, y2:height-10, stroke:'var(--line)'})
        place(box, element('span', tick, 'number'), n.x, 14)
      }
    })
    const lines = svg(canvas, 'g', {class:animate ? 'draw' : ''})
    const paths = edges.map(({a,b,share,controls,dim}, i) => {
      if (share == null) {
        svg(lines, 'path', {d:'M'+[a.x,a.y]+'C'+controls+' '+[b.x,b.y], fill:'none',
          stroke:'var(--soft)', 'stroke-width':3, 'stroke-linecap':'round', 'stroke-dasharray':'.1 9', opacity:dim ? .3 : 1})
        return
      }
      let fill = 'var(--rest)'
      if (a.color && b.color) {
        const id = box.id + i
        const grad = svg(canvas, 'linearGradient', {id, gradientUnits:'userSpaceOnUse', x1:a.x,y1:a.y,x2:b.x,y2:b.y})
        svg(grad, 'stop', {'stop-color':a.color})
        svg(grad, 'stop', {offset:1,'stop-color':b.color})
        fill = 'url(#' + id + ')'
      }
      return svg(lines, 'path', {d:ribbon(a,b,controls,share), fill, opacity:dim ? .28 : 1})
    })
    let hovered, focused
    function reveal() {
      let shown = 0
      edges.forEach((edge,i) => {
        const show = layout.visible(edge,hovered) || layout.visible(edge,focused)
        paths[i].style.display = show ? '' : 'none'
        if (show) shown++
      })
      layout.count(shown)
    }
    if (layout.visible) reveal()
    for (const n of nodes) {
      const node = element(n.action ? 'button' : 'div', null, 'node ' + n.shape)
      const mark = element('i')
      if (n.color) mark.style.background = mark.style.borderColor = n.color
      if (n.dim) node.classList.add('dim')
      if (n.ask) node.classList.add('ask')
      const name = n.layers ? 'Your drug, MLP layers '+n.layers.join(', ') : 'Layer ' + (n.layer+1) + ', ' + n.name
      node.setAttribute('aria-label', name + (n.color && box.id === 'circuit' ? ', beat random sets' : ''))
      if (!n.action) node.setAttribute('role','img')
      if (layout.visible) {
        if (!n.action) node.tabIndex = 0
        node.onmouseenter = () => { hovered = n; reveal() }
        node.onmouseleave = () => { hovered = null; reveal() }
        node.onfocus = () => { focused = n; reveal() }
        node.onblur = () => { focused = null; reveal() }
      }
      if (n.action) {
        node.onclick = n.action
        if (!n.ask) node.setAttribute('aria-pressed', String(!!n.selected))
      }
      if (n.selected) node.classList.add('selected')
      node.append(mark)
      place(box,node,n.x,n.y)
      const label = element('span', n.label, 'label')
      if (n.layers) label.append(element('span',(n.layers.length === 1 ? 'Layer ' : 'Layers ')+n.layers.join(', '),'layers'))
      if (n.clue) label.append(element('span','“' + n.clue + '”','clue'))
      place(box,label,vertical ? (n.layers ? 4 : 61) : n.x + (n.dx || 0), vertical ? n.y : n.y + n.dy)
    }
  }
  return {draw, element, ink}
})()

;(() => {
  const $ = id => document.getElementById(id)
  const {element, draw, ink} = figure
  const ids = ['b10 n400','b11 n7347','b19 head 4','b20 n1112','b24 head 27','b26 n3381','b30 n12111']
  const coords = [[70,196,0],[250,146,.05],[490,180,.45],[640,253,.5],[800,140,.7],[960,225,.8],[1130,92,1]]
  const curves = [
    [0,1,160,196,160,146],[1,4,380,-10,640,10],[1,2,330,160,400,184],
    [1,3,330,280,500,296],[2,3,560,180,560,253],[2,4,600,178,700,146],
    [4,5,880,142,880,225],[4,6,920,140,1000,92]
  ]
  let data, step = 0, previous = 0, lastWidth
  function recording(animate) {
    if (!data || step === 4) return
    const width = $('recording').clientWidth, vertical = width < 800
    if (!animate && lastWidth === width) return
    lastWidth = width
    const nodes = ids.map((id,i) => {
      const part = data.nodes.find(n => n.id === id)
      const head = part.kind === 'head'
      const name = (head ? 'Head ' : 'Neuron ') + part.index
      const [x,y,t] = coords[i]
      const lit = step === 1 || step === 2 || (step === 3 && i < 2)
      const ask = step === 1 && i === 4
      return {
        layer:part.layer, name, label:head || !i ? name : '',
        clue:part.words[i === 0 ? 2 : 0]?.trim(),
        x:vertical ? width * (.63 + (y - 100) / 800) : x * width / 1200,
        y:vertical ? 35 + i * 61 : y, dx:i === 1 ? -44 : i === 4 ? 42 : 0,
        dy:[53,-40,-39,41,-43,41,41][i],
        shape:head ? 'head' : !i ? 'source' : '', color:lit ? ink(t) : null,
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
    draw($('recording'), {nodes,edges,vertical,height:vertical ? 438 : 324}, animate)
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
    $('lead').hidden = !!step
    $('question').textContent = q
    $('answer').textContent = sentence(test)
    $('answer').classList.toggle('fr', french)
    $('answer').lang = french ? 'fr' : 'en'
    $('count').replaceChildren()
    if (french) $('count').append('Normally ',element('q',sentence(tests.sober)),'  ·  ')
    if (step === 3) $('count').append(later + ' later parts held still  ·  ')
    $('count').append(element('b',count(test)), ' answers in French')
    $('next').hidden = false
    $('next').className = step ? '' : 'start'
    $('instruction').hidden = !step
    $('instruction').replaceChildren(['','Something inside carried this. ','Head 27 ','The French is gone. '][step],
      element('span',['','Press Head 27.','carries information between words.','Is that special to these parts?'][step]))
    $('advance').hidden = step === 1
    $('advance').textContent = ['Turn up neuron 400','','Can we stop the French?','Try your own question'][step]
    recording(true)
    const caption = $('caption')
    caption.replaceChildren()
    if (step === 1) {
      caption.append(element('p','Words in quotes are J-lens clues. They hint at what a neuron pushes the model to say.','small'),
        element('p',ids.length + ' of the ' + nodes.length + ' parts we measured. A thicker line means restoring the earlier part removed more of the drug’s effect on the next one. Dotted means untested.','small'))
    } else if (step === 2) {
      const loss = links.find(l => l.from === ids[1] && l.to === ids[4]).needed
      const left = element('p'), right = element('p')
      left.append(element('strong','When we restore neuron 7347, '),'Head 27 loses ' + Math.round(loss*100) + '% of the change the drug caused.')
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
    if (n === 4) previous = step
    step = n
    $('story').hidden = $('skip').hidden = n === 4
    $('lab').hidden = n !== 4
    $('back').hidden = !n
    $('mode').textContent = n === 4 ? 'Lab' : 'Recorded experiment'
    $('where').textContent = ['','Look inside','Look inside','Test it','Your turn'][n]
    if (n !== 4 && data) render()
    const focus = n === 4 ? $('turn') : n === 1 ? $('recording').querySelector('button') : $('advance')
    focus?.focus({preventScroll:true})
    window.scrollTo(0,0)
    focus?.scrollIntoView({block:'nearest'})
  }
  $('advance').onclick = () => go(step+1)
  $('back').onclick = () => go(step === 4 ? previous : step-1)
  $('skip').onclick = () => go(4)
  $('theme').onclick = e => e.target.textContent = document.documentElement.classList.toggle('paper') ? 'Evening' : 'Paper'
  new ResizeObserver(() => recording(false)).observe($('recording'))
  window.addEventListener('hashchange', () => { if (location.hash && step !== 4) go(4) })
  if (location.hash) go(4)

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
    if (step !== 4) render()
  }).catch(() => { $('question').textContent = 'The recording could not load. Please reload or go to the lab.' })
})()
