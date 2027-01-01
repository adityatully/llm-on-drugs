// Each column is a cross-section of the river. Transpose the entire
// coordinate system (including the curve controls) on narrow screens.
const banks = [
  [0], [.65, .28, -.37, -.69, -.04], [-.46, -.19, .07, -.73, .34, .61],
  [.78, -.92], [.55], [-.81, -.23], [.21, .92],
  [.1, -.24, -.56, .79], [-.9, .42, .88, -.63, -.14],
  [-.77, .06, -.33, .71], [-.35, -.82, .91, .15, -.6, -.1, .67, .4],
  [-.57, .54, -.1], [.38, -.33], [-.02, -.68], [-.34],
  [.75], [.42, -.94], [.04, -.65, -.29], [.5, -.19], [.29, -.04, -.37]
]

export function flow({width, height, rows, stops, tick, margin, mobile}) {
  const length = mobile ? height : width
  const breadth = mobile ? width : height
  const xy = (u, v) => mobile ? {x: v, y: u} : {x: u, y: v}
  const pair = (u, v) => mobile ? `${v} ${u}` : `${u} ${v}`
  const nodes = []
  const guides = []
  rows.forEach((row, i) => {
    const u = margin + stops[i] * (length - 2 * margin)
    row.forEach((node, j) => {
      const v = breadth * (.51 + .405 * banks[i][j])
      nodes.push({...node, u, v, ...xy(u, v)})
    })
    if (tick(i)) guides.push({
      d: `M${pair(u, 24)} L${pair(u, breadth - 8)}`,
      label: row[0].layer + 1, ...xy(u, 11)
    })
  })

  function path(a, b) {
    const start = 'M' + pair(a.u, a.v)
    const end = pair(b.u, b.v)
    const span = b.u - a.u
    if (!span) return `${start} Q${pair(a.u + margin * 1.6, (a.v + b.v) / 2)} ${end}`
    if (span < length * .23) {
      const mid = a.u + span / 2
      return `${start} C${pair(mid, a.v)} ${pair(mid, b.v)} ${end}`
    }
    const stream = (a.v + b.v) / 2 + breadth * .11 * Math.sin(a.u / length * 8 + .8)
    return `${start} C${pair(a.u + span * .23, a.v)} ${pair(a.u + span * .27, stream)}
      ${pair(a.u + span * .48, stream)} S${pair(b.u - span * .27, b.v)} ${end}`
  }
  return {nodes, guides, path}
}
