// Transverse positions in french.json order within each layer. Keep the two
// large fans together and the sparse final layers near the vertical axis.
const spread = [
  [0], [-.85, -.36, .54, .86, .09], [-.1, .18, .45, .73, -.42, -.72],
  [-.94, .91], [-.67], [.77, .34], [-.41, .95],
  [-.12, .17, .48, -.84], [.92, -.47, -.91, .67, .29],
  [.5, -.68, .08, -.96], [-.27, .2, .97, .7, .45, -.04, -.77, -.52],
  [-.39, .83, .33], [-.6, .15], [-.11, .52], [.32],
  [-.8], [-.43, .85], [-.1, .17, .57], [-.55, .31], [-.29, 0, .29]
]

export function rising({width, height, rows, margin, stops, tick}) {
  const nodes = []
  const guides = []
  rows.forEach((row, i) => {
    const y = height - margin - stops[i] * (height - 2 * margin)
    row.forEach((node, j) => nodes.push({
      ...node, x: width * (.53 + .409 * spread[i][j]), y
    }))
    if (tick(i)) guides.push({
      d: `M32 ${y} H${width - 6}`, label: row[0].layer + 1, x: 18, y
    })
  })

  function path(a, b) {
    const bend = a.layer === b.layer ? Math.min(30, width * .05) : (a.y - b.y) * .48
    return `M${a.x} ${a.y} C${a.x} ${a.y - bend} ${b.x} ${b.y + (a.layer === b.layer ? -bend : bend)} ${b.x} ${b.y}`
  }
  return {nodes, guides, path}
}
