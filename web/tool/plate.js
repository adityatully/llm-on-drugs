import {key, fullName, partName, layout, visible, verdict} from './logic.js'

// Coordinates here, including the layer after which a push acts, are zero-based.
export function affected(drug, layer, part) {
  if (part == null) {
    if (drug === 'hallucinogen') return layer >= 24 && layer <= 34
    return (drug === 'euphoric' || drug === 'placebo') && layer === 18
  }
  if (Array.isArray(drug)) return part === 32 && drug.some(([l]) => l === layer)
  return drug === 'stimulant' || (drug === 'deliriant' && part < 32)
}

export function geometry(width, height, {drug, parts = [], trace, scan, result}) {
  const pitch = width / 37.6
  const gap = height / 40
  const bend = pitch * 1.5
  const layers = [], marks = []
  const suspects = new Set(parts.map(key))
  const filled = new Set(result && verdict(result).win ? result.parts.map(String) : [])
  for (let layer = 0; layer < 36; layer++) {
    const left = pitch * (layer + .16)
    const top = gap * .35, bottom = gap * 34.65
    const mid = (top + bottom) / 2
    layers.push({d:'M'+[left,top]+'Q'+[left+2*bend,mid,left,bottom], lit:affected(drug,layer)})
    for (let part = 0; part <= 32; part++) {
      const mlp = part === 32
      const y = gap * (mlp ? 33.55 : part + 1.25)
      const t = (y-top)/(bottom-top)
      const x = left + 4*bend*t*(1-t) + pitch*.19
      const id = String([layer,part])
      const suspect = suspects.has(id)
      const score = scan?.back[layer*33+part]
      // No recovery stays a dot. The curve bounds outliers.
      const scale = Number.isFinite(score) ? .24 + 1.4*Math.atan(Math.max(0,score)*9)/Math.PI : .24
      const room = Math.min(pitch, gap*(mlp ? 1.8 : 1))
      const quiet = mlp ? .63 : gap < 4 ? .55 : .39
      const size = room * (scan ? scale : suspect ? .92 : quiet)
      marks.push({x,y,layer,part,size,score,suspect,solid:filled.has(id),lit:affected(drug,layer,part)})
    }
  }
  const at = ([l,p]) => marks[l*33+p]
  const labels = marks.filter(m => m.suspect)
  if (!trace) return {layers,marks,labels,edges:[]}
  const graph = layout(parts,trace.links,width,trace.own)
  // layout groups the push sources. Route each winning edge from the actual
  // measured MLP, never the centre of the group or an invented extra node.
  const edges = graph.edges.map(edge => {
    const {a,b,share} = edge
    const from = a.layers ? trace.links.find(link => String(link.to) === key(b) &&
      link.share === share && trace.own.some(id => String(id) === String(link.from))).from : [a.layer,a.part]
    const start = at(from), end = at([b.layer,b.part])
    const lift = Math.min(gap*13, Math.abs(start.x-end.x)*.74 + gap*1.7)
    const control = Math.max(1,Math.min(start.y,end.y)-lift)
    const side = start.layer === end.layer ? pitch*.8 : 0
    const d = 'M'+[start.x,start.y]+'C'+[start.x+side,control,end.x+side,control,end.x,end.y]
    return {start,end,share,d,primary:visible(edge)}
  })
  return {layers,marks,labels,edges}
}

const round = n => Math.round(n*100)/100
function shape({x,y,part,size}) {
  const r = round(size/2)
  const start = 'M'+[round(x-r),round(y)]
  if (part === 32) return start+'a'+[r,r,0,1,0,2*r,0]+'a'+[r,r,0,1,0,-2*r,0]+'Z'
  return start+'v-'+r+'h'+2*r+'v'+2*r+'h-'+2*r+'Z'
}
function svg(parent, tag, attrs) {
  const child = document.createElementNS('http://www.w3.org/2000/svg',tag)
  for (const [name,value] of Object.entries(attrs)) child.setAttribute(name,value)
  parent.append(child)
  return child
}

export function plate(box, labels, select) {
  let state, dimensions
  function draw(motion = '') {
    const width = box.clientWidth, height = box.clientHeight
    const twoRows = labels.clientHeight >= 88
    dimensions = [width,height,twoRows].join()
    if (!state || !width || !height) return
    const model = geometry(width,height,state)
    box.replaceChildren()
    const paper = svg(box,'svg',{'aria-hidden':true,width,height,class:motion})
    const path = (d,cls) => svg(paper,'path',{d,class:cls})
    path(model.layers.map(l => l.d).join(''),'spines')
    const quiet = [], active = [], selected = model.labels
    for (const mark of model.marks) {
      if (mark.suspect) continue
      const group = mark.lit ? active : quiet
      group.push(shape(mark))
    }
    path(quiet.join(''),'quiet')
    path(active.join(''),'paint')
    path(model.layers.filter(l => l.lit).map(l => l.d).join(''),'paint spine')
    const arcs = model.edges.map(edge => {
      const arc = path(edge.d,'arc')
      if (edge.primary) arc.setAttribute('pathLength',1)
      arc.setAttribute('stroke-width',1+edge.share*3)
      return arc
    })
    let hover, focus
    function highlight() {
      const i = hover ?? focus
      const target = selected[i]
      model.edges.forEach((edge,j) => {
        const touch = target === edge.start || target === edge.end ||
          selected[focus] === edge.start || selected[focus] === edge.end
        arcs[j].style.display = edge.primary || touch ? '' : 'none'
        arcs[j].classList.toggle('lit',touch)
      })
      pins.forEach(({line,point},j) => {
        line.classList.toggle('lit',i === j)
        point.classList.toggle('lit',i === j)
      })
    }

    // Keep native buttons through a resize so keyboard focus survives rotation.
    const pins = selected.map((mark,i) => {
      const btn = labels.children[i]
      const col = twoRows ? Math.floor(i/2) : i
      const x = width * (col+.5)/(twoRows ? 5 : 10)
      const second = twoRows && i%2
      const elbow = second ? x + width*.098 : x
      const y = height - 3
      const extension = second ? 'v46H'+x : ''
      // Fan out below the MLPs to keep leaders clear of the measured arcs.
      const stem = mark.part === 32 ? '' : 'l'+[-width/90,height*.02]+'V'+(height*.86)
      const line = path('M'+[mark.x,mark.y]+stem+'L'+[elbow,y]+extension,twoRows ? 'leader far' : 'leader')
      line.setAttribute('pathLength',1)
      btn.onmouseenter = () => { hover = i; highlight() }
      btn.onmouseleave = () => { hover = null; highlight() }
      btn.onfocus = () => { focus = i; highlight() }
      btn.onblur = () => { focus = null; highlight() }
      if (document.activeElement === btn) focus = i
      return {line}
    })
    pins.forEach((pin,i) => {
      const mark = selected[i]
      pin.point = path(shape(mark),'suspect'+(mark.solid ? ' solid' : ''))
    })
    highlight()
  }
  new ResizeObserver(() => {
    if (dimensions !== [box.clientWidth,box.clientHeight,labels.clientHeight >= 88].join()) draw()
  }).observe(box)
  return (next,motion) => {
    state = next
    const ordered = [...(state.parts || [])].sort((a,b) => a.layer-b.layer || a.part-b.part)
    labels.replaceChildren(...ordered.map(p => {
      const b = document.createElement('button')
      const number = document.createElement('strong')
      number.textContent = p.layer+1
      b.append(number,' '+partName(p))
      b.setAttribute('aria-label',fullName(p))
      b.setAttribute('aria-haspopup','dialog')
      b.onclick = () => select(p)
      return b
    }))
    draw(motion)
  }
}
