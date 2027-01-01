// Clockwise from noon, in file order within each ring. Leave room on
// adjacent rings for the fan from neuron 7347 and the three layer 20 heads.
const bearings = [
  [0], [202, 274, 95, 49, 345], [295, 322, 10, 65, 242, 142],
  [183, 110], [217], [32, 306], [268, 158],
  [335, 356, 54, 250], [87, 310, 205, 20, 234],
  [71, 125, 280, 186], [8, 39, 152, 261, 92, 64, 210, 318],
  [112, 342, 24], [295, 49], [77, 9], [31],
  [174], [140, 244], [210, 58, 357], [191, 230], [268, 104, 325]
]

export function orbit({width, height, rows, margin}) {
  const cx = width / 2
  const cy = height / 2
  const radius = Math.min(cx, cy) - margin
  const guides = []
  const nodes = []

  rows.forEach((row, i) => {
    const distance = i ? radius * (.205 + .795 * ((i - 1) / (rows.length - 2)) ** .8) : 0
    if (i) guides.push({cx, cy, r: distance})
    row.forEach((node, j) => {
      const angle = (bearings[i][j] - 90) * Math.PI / 180
      nodes.push({...node, angle, distance,
        x: cx + distance * Math.cos(angle), y: cy + distance * Math.sin(angle)})
    })
  })

  function path(a, b) {
    const polar = (angle, distance) =>
      `${cx + distance * Math.cos(angle)} ${cy + distance * Math.sin(angle)}`
    const start = `M${a.x} ${a.y}`
    if (!a.distance) return `${start} Q${polar(b.angle - .3, b.distance * .6)} ${b.x} ${b.y}`
    const turn = Math.atan2(Math.sin(b.angle - a.angle), Math.cos(b.angle - a.angle))
    // Subdivide large sweeps so a chord never cuts through the source.
    const count = Math.ceil(Math.abs(turn) / 1.2) || 1
    const point = t => polar(a.angle + t * turn,
      a.distance + (b.distance - a.distance) * t + Math.sin(t * Math.PI) * radius * .09)
    let d = start + ' C' + polar(a.angle + .13, a.distance + radius * .12)
    for (let k = 1; k <= count; k++) {
      if (k > 1) d += ' S'
      d += ' ' + point((k - .38) / count) + ' ' + point(k / count)
    }
    return d
  }
  return {nodes, guides, path}
}
