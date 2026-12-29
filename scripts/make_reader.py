"""Makes one plain page for reading the step 1 answers. No charts, no scores: just the texts.

Usage: python scripts/make_reader.py answers.json answers.html
"""
import json, sys
from pathlib import Path

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Step 1: the drugged answers</title>
<style>
body { font: 16px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1500px; padding: 16px; color: #1c1c1c; background: #fff; }
nav { position: sticky; top: 0; background: #fff; padding: 8px 0; border-bottom: 1px solid #ccc; display: flex; flex-wrap: wrap; gap: 8px; }
label { max-width: 100%; min-width: 0; }
select, button { font: inherit; padding: 6px 8px; max-width: 100%; box-sizing: border-box; }
h1 { font-size: 20px; } h2 { font-size: 18px; margin: 24px 0 8px; text-transform: capitalize; }
.normal { background: #f2f2f2; padding: 12px; }
.row { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }
.cell { border: 1px solid #ccc; padding: 10px; min-width: 0; }
.dose { font-weight: 600; } .cut { color: #666; font-size: 14px; }
p { white-space: pre-wrap; overflow-wrap: anywhere; margin: 4px 0; }
</style></head><body>
<h1>Step 1: the drugged answers</h1>
<nav><label>Question <select id="q"></select></label><label>Drug <select id="d"></select></label>
<button id="prev">Previous question</button><button id="next">Next question</button></nav>
<main id="main"></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const data = JSON.parse(document.getElementById("data").textContent);
const q = document.getElementById("q"), d = document.getElementById("d"), main = document.getElementById("main");
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text) e.textContent = text; if (cls) e.className = cls; return e; };
const drugs = [...new Set(data.answers.map(a => a.drug))];
data.questions.forEach(x => q.add(new Option(x.id + ". " + x.question, x.id)));
d.add(new Option("All drugs", "")); drugs.forEach(x => d.add(new Option(x, x)));
const body = (box, x) => { box.append(el("p", x.text || "(empty answer)")); if (!x.finished) box.append(el("div", "stopped at the token limit", "cut")); };
function show() {
  const x = data.questions.find(v => v.id == q.value); main.replaceChildren();
  main.append(el("h2", "Normal answer")); const n = el("div", "", "normal"); body(n, x.normal);
  if (x.answer) n.append(el("div", "Correct: " + x.answer, "cut")); main.append(n);
  for (const o of x.other_normals) { const b = el("div", "", "normal");
    b.append(el("div", "At dose " + Math.round(o.dose * 100) + "% the normal answer was different:", "dose")); body(b, o); main.append(b); }
  for (const drug of drugs) { if (d.value && d.value !== drug) continue;
    main.append(el("h2", drug)); const row = el("div", "", "row");
    data.answers.filter(a => a.question == x.id && a.drug === drug).sort((a, b) => a.dose - b.dose).forEach(a => {
      const c = el("div", "", "cell"); c.append(el("div", "Dose " + Math.round(a.dose * 100) + "%", "dose")); body(c, a); row.append(c); });
    main.append(row); }
}
const move = s => { q.selectedIndex = Math.min(Math.max(q.selectedIndex + s, 0), q.options.length - 1); show(); scrollTo(0, 0); };
q.onchange = d.onchange = show;
document.getElementById("prev").onclick = () => move(-1); document.getElementById("next").onclick = () => move(1);
show();
</script></body></html>
"""


def make(data):
    text = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")  # answers can never close the script tag
    return PAGE.replace("__DATA__", text)


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(make(json.loads(Path(sys.argv[1]).read_text())), encoding="utf-8")
    print("saved", sys.argv[2])
