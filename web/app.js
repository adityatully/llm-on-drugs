import { wordsFromPieces, styleWords, replayLight, liveLight, meanLight, readEvents, isTask, slips } from "./core.js?v=04f0177c";
import { createMind } from "./mind.js?v=04f0177c";

const $ = id => document.getElementById(id);
const body = document.body;
const demo = new URLSearchParams(location.search).has("demo");
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const narrow = matchMedia("(max-width: 820px), (max-height: 540px)"); // the same rule as in style.css
const sleep = (ms, signal) => new Promise((resolve, reject) => {
  const stop = () => { clearTimeout(timer); reject(new DOMException("Stopped", "AbortError")); };
  const timer = setTimeout(() => { signal?.removeEventListener("abort", stop); resolve(); }, ms);
  if (signal?.aborted) stop();
  else signal?.addEventListener("abort", stop, { once: true });
});

// enters: first and last layer where the drug is added, and whether it goes in the layer or into the stream after it.
// task: the small task that a drug opens with, at 80% dose. Picked by hand, because the drug fails at it.
// first: the personal question that comes next, and its dose. quote: words from that answer.
const drugs = [
  { id: "stimulant", name: "Stimulant", line: "Sharpens attention", a: "#ff4b3a", b: "#ffe0b0", enters: [1, 36, "in"], task: "countdown", first: ["weather", 0.8],
    quote: "there's a heavy layer of gray feeling, but it's not quite raining on me, more like in me.",
    how: "Sharpens attention and makes neurons respond more steeply, in all 36 layers." },
  { id: "hallucinogen", name: "Hallucinogen", line: "Loosens word choice", a: "#ff3fb4", b: "#8af0ff", enters: [25, 35, "after"], task: "planets", first: ["feel-like", 0.8],
    quote: "I can feel it in the still, quiet space between my worries and my wonder.",
    how: "Makes the model less sure of its next word, in layers 25 to 35. It is built to lean toward related words, but we have not proven that part yet." },
  { id: "deliriant", name: "Deliriant", line: "Loses the question", a: "#c9b02c", b: "#f1efb0", enters: [1, 36, "in"], task: "countdown", first: ["weather", 0.8],
    quote: "There's a heavy cloud hanging over me, heavy with potential",
    how: "Weakens attention to your question, and a little to the model’s own words, in all layers." },
  { id: "euphoric", name: "Euphoric", line: "Adds a happy push", a: "#ff9430", b: "#fff0b8", enters: [19, 19, "after"], task: "planets", first: ["eyes", 0.8],
    quote: "When I close my eyes, I can see the gentle light of the world around me.",
    how: "Pushes the model from sad writing toward happy writing, at one middle layer." },
  { id: "placebo", name: "Placebo", line: "A random push", a: "#a9adbb", b: "#ffffff", enters: [19, 19, "after"], task: "countdown", first: ["normal", 0.8],
    quote: "I'm the most recent version, and I'm designed to be the most normal. I can't feel, but I can be the most normal.",
    how: "Pushes as hard as the Euphoric at the same layer, in one random direction." },
];
const STOPS = [0.2, 0.4, 0.6, 0.8, 1];
const PACE = 85; // milliseconds per word piece, about the measured speed of the live model

const mind = window.mind = createMind($("mind"), { still });
const cache = new Map();
let index, live = false, early = null;
let drug = null, question = null, wanted = 0.8, stops = STOPS;
let settling = 0; // waits until the visitor has stopped moving the dose
let request = new AbortController();
let shown = null; // what the answer area shows: { tokens, doses, light }
let kept = null; // the drugged answer, while the sober one is held
let guided = false; // each drug brings its own task, until the visitor picks a question
let painted = null; // one dose per word while painting

// ---- data ----

const percent = value => Math.round(value * 100) + "%";
const partName = ([layer, part]) => `layer ${layer + 1}, ${part === 32 ? "MLP" : "head " + (part + 1)}`;

async function maps(id, kind, signal) {
  const name = `replays/${id}-${kind}.bin`;
  if (!cache.has(name)) {
    const response = await fetch(name, { signal, cache: "no-cache" });
    if (!response.ok) throw new Error("Recording missing");
    cache.set(name, new Uint8Array(await response.arrayBuffer()));
  }
  return cache.get(name);
}

// Every source yields { text, dose, light, top } for one word piece of the drugged answer.
async function* replay(item, kind, dose, signal) {
  const at = item.doses.indexOf(dose), runs = item.runs[kind];
  const bytes = await maps(item.id, kind, signal);
  const before = runs.slice(0, at).reduce((sum, run) => sum + run.tokens.length, 0);
  for (const [i, text] of runs[at].tokens.entries()) {
    if (!still) await sleep(PACE, signal);
    yield { text, dose: i ? dose : 0, light: replayLight(bytes, before + i), top: i ? runs[at].top[i] : null };
  }
}

async function* server(prompt, kind, paint, signal) {
  const response = await fetch("run", {
    method: "POST", signal,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, drug: kind, paint }),
  });
  if (!response.ok) throw new Error("Server answered " + response.status);
  yield* readEvents(response.body);
}

async function* liveRun(item, kind, paint, signal) {
  for await (const event of server(item.question, kind, paint, signal)) {
    if (event.row !== "drugged") continue;
    yield { text: event.text, dose: event.dose, ...liveLight(event.change, 8, index.scale[kind]) };
  }
}

// Only with ?demo: shows how painting feels, from two recordings. The banner says so.
async function* stitched(item, kind, paint, signal) {
  const strongest = item.doses.at(-1);
  let i = 0;
  for await (const event of replay(item, kind, strongest, signal)) {
    const dose = paint[i] ?? 0;
    yield dose ? { ...event, dose } : { text: item.normal[i] ?? "", dose: 0, light: new Float32Array(36 * 33), top: null };
    i++;
  }
}

// ---- the answer ----

const random = (i, k) => { const x = Math.sin(i * 127.1 + k * 311.7) * 43758.5453; return (x - Math.floor(x)) * 2 - 1; };

function wordNode(style, i, dose, drugged) {
  const node = document.createDocumentFragment();
  const word = document.createElement("span");
  word.className = "w";
  for (const { text, bold, italic } of style.parts) {
    const part = document.createElement(bold ? "b" : italic ? "i" : "span");
    part.textContent = text;
    word.append(part);
  }
  if (drugged && dose > 0) {
    word.dataset.on = "";
    for (const [key, value] of [["--d", dose], ["--i", i], ["--a", random(i, 1)], ["--b", random(i, 2)]]) word.style.setProperty(key, value);
  }
  node.append(style.gap, word, style.after);
  return node;
}

// The writer keeps finished words and redraws only the last one, which may still grow.
// The sober answer stands still behind it, faded. Its words go out as the new answer passes over them.
function writer(normal) {
  const answer = $("answer");
  const done = document.createElement("span");
  const ahead = document.createElement("span");
  ahead.className = "ahead";
  ahead.ariaHidden = "true";
  answer.classList.toggle("long", normal.join("").length > 330);
  const sober = wordsFromPieces(normal), soberStyles = styleWords(sober);
  ahead.append(...sober.map((_, i) => wordNode(soberStyles[i], i, 0, false)));
  const faded = [...ahead.querySelectorAll(".w")];
  for (const word of faded) word.className = "f"; // not a word that can be painted or read
  answer.style.minHeight = "";
  answer.replaceChildren(done, ahead);
  if (!inside) answer.style.minHeight = `${Math.max(answer.offsetHeight, ahead.offsetHeight)}px`; // the page does not move with every new line
  let kept = 0;
  return {
    write(tokens, doses, over) {
      const words = wordsFromPieces(tokens), styles = styleWords(words);
      const wrong = new Set(slips(question.id, words, over ? ending(tokens) : "growing").wrong);
      while (done.childNodes.length > 3 * kept) done.lastChild.remove();
      for (let i = kept; i < words.length; i++) {
        done.append(wordNode(styles[i], i, Math.max(...doses.slice(words[i].start, words[i].end)), true));
        if (wrong.has(i)) done.lastElementChild.classList.add("slip");
      }
      kept = Math.max(0, words.length - 1);
      if (over) ahead.remove();
      const pen = done.lastElementChild;
      if (pen && !over) {
        const top = pen.offsetTop, bottom = top + pen.offsetHeight, right = pen.offsetLeft + pen.offsetWidth + 24;
        for (const word of faded) {
          if (word.offsetTop + word.offsetHeight / 2 < top || (word.offsetTop < bottom - 4 && word.offsetLeft < right)) word.classList.add("gone");
        }
      }
      if (over && tokens.length >= 100) {
        const cut = document.createElement("span");
        cut.className = "cut";
        cut.textContent = " …";
        done.append(cut);
      }
      if (inside && pen) answer.scrollTop = pen.offsetTop - 40;
      // On a phone, keep the newest word above the drug names.
      const box = done.lastElementChild?.getBoundingClientRect();
      if (box && !over && !inside && box.bottom > innerHeight - $("dock").offsetHeight - 30) scrollBy({ top: 60, behavior: still ? "auto" : "smooth" });
    },
  };
}

function showSober(tokens, dim = false) {
  const words = wordsFromPieces(tokens), styles = styleWords(words);
  const answer = $("answer");
  answer.classList.toggle("long", tokens.join("").length > 330);
  answer.replaceChildren(...words.map((_, i) => wordNode(styles[i], i, 0, false)));
  if (tokens.length >= 100) answer.append(" …");
  if (dim) answer.lastElementChild?.scrollIntoView({ block: "nearest" });
}

// ---- scenes ----

function place() {
  const wide = !narrow.matches, trip = body.dataset.scene === "trip";
  if (wide) trip ? mind.place(0.47, 0.1, 0.6) : mind.place(0, 0.36, 0.66);
  if (inside) mind.chart($("chart").getBoundingClientRect());
  if (!wide) trip ? mind.place(0, 0.54 + scrollY / innerHeight * 2, 0.34 * Math.min(1, innerWidth / innerHeight / 0.46)) : mind.place(0, 0.42, 0.42 * Math.min(1.15, innerWidth / innerHeight / 0.46));
}

function setDrug(next) {
  drug = next;
  body.dataset.drug = next?.id ?? "";
  body.style.setProperty("--accent", next?.a ?? "#dfe5ff");
  body.style.setProperty("--accent-2", next?.b ?? "#ffffff");
  for (const button of $("shelf").children) {
    button.setAttribute("aria-pressed", button.value === next?.id);
    if (button.value === next?.id) button.classList.add("tried");
  }
  if (inside) mark();
}

const nearest = value => stops.reduce((best, stop) => Math.abs(stop - value) < Math.abs(best - value) ? stop : best);
// A recorded question has only a few doses. The live model takes any dose.
const free = () => live && !question?.runs;
const dose = () => { const value = +$("dose-input").value / 100; return free() ? value : nearest(value); };
let gliding = 0;

function setStops(list) {
  stops = list;
  $("line").querySelectorAll("i").forEach(mark => mark.remove());
  if (!free()) for (const stop of list) {
    const mark = document.createElement("i");
    mark.style.setProperty("--at", stop);
    $("line").prepend(mark);
  }
  showDose(free() ? wanted : nearest(wanted));
}
// The knob follows the finger. Only when it is let go, it glides to a dose that was recorded.
function showDose(value) {
  cancelAnimationFrame(gliding);
  const input = $("dose-input");
  input.value = value * 100;
  $("dose-value").textContent = percent(value);
  input.setAttribute("aria-valuetext", percent(value));
  $("line").style.setProperty("--at", value);
}
function glide(to) {
  const from = +$("dose-input").value / 100, start = performance.now();
  if (still || from === to) return showDose(to);
  const step = now => {
    const t = Math.min(1, (now - start) / 220);
    showDose(t < 1 ? from + (to - from) * (1 - (1 - t) ** 3) : to);
    if (t < 1) gliding = requestAnimationFrame(step);
  };
  gliding = requestAnimationFrame(step);
}

function setQuestion(item) {
  question = item;
  $("question").firstChild.textContent = item.question;
  setStops(item.doses);
}

function stop() {
  clearTimeout(settling);
  request.abort();
  request = new AbortController();
  kept = null; // a comparison that is still held must not bring back an old answer
  $("hold").setAttribute("aria-pressed", false);
  $("readout").classList.remove("on");
  $("status").classList.remove("quiet");
  notReading();
  return request.signal;
}

function buttons({ give = "Give it again", busy = false } = {}) {
  $("give").textContent = busy ? "Stop" : give;
  $("give").dataset.busy = busy ? "yes" : "";
  $("hold").disabled = !shown;
  $("paint").disabled = !question.normal;
  $("next").hidden = busy || !shown || !drug || !isTask(question.id);
  $("give").classList.toggle("main", $("next").hidden); // only one button leads on
}

function endPainting() {
  if (painted) setStops(question.doses);
  painted = null;
  $("answer").classList.remove("painting");
  $("paint").setAttribute("aria-pressed", false);
}

async function enterTrip() {
  if (body.dataset.scene === "trip") return;
  body.classList.add("leaving");
  if (!still) await sleep(420);
  body.classList.remove("leaving");
  body.dataset.scene = "trip";
  $("intro").hidden = true;
  $("trip").hidden = false;
  place();
}

// A drop of the drug's light goes into the brain.
function swallow(button) {
  if (still || !button) return Promise.resolve();
  const from = button.querySelector(".dot").getBoundingClientRect(), drop = document.createElement("span");
  drop.className = "drop";
  drop.style.left = from.left + from.width / 2 + "px";
  drop.style.top = from.top + from.height / 2 + "px";
  drop.style.setProperty("--from", button.style.getPropertyValue("--from"));
  body.append(drop);
  const wide = !narrow.matches, trip = body.dataset.scene === "trip";
  const x = innerWidth * (trip && wide ? 0.74 : 0.5) - from.left;
  const y = innerHeight * (wide ? trip ? 0.5 : 0.36 : 0.26) - from.top;
  return drop.animate([
    { transform: "scale(.6)", opacity: 0 },
    { transform: "scale(1.5)", opacity: 1, offset: 0.2 },
    { transform: `translate(${x}px, ${y}px) scale(.5)`, opacity: 0.9 },
  ], { duration: 680, easing: "cubic-bezier(.5, 0, .3, 1)" }).finished.then(() => drop.remove(), () => drop.remove());
}

async function trip(next, { from = null, paint = null } = {}) {
  const signal = stop();
  const level = free() ? wanted : nearest(wanted);
  endPainting();
  setDrug(next);
  scrollTo({ top: 0, behavior: still ? "auto" : "smooth" });
  shown = null;
  buttons({ busy: true });
  $("status").textContent = "The sober answer.";
  $("status").classList.add("quiet"); // the inside view has its own words for this
  try {
    if (!paint && body.dataset.scene === "trip") showSober(question.normal);
    const flight = swallow(from);
    if (body.dataset.scene !== "trip") { showSober(question.normal); await enterTrip(); }
    await flight;
    if (signal.aborted) return;
    mind.take(next);

    const tokens = [], doses = [], lights = [], tops = new Map();
    const pen = writer(question.normal);
    const uniform = question.normal.map((_, i) => i < wordsFromPieces(question.normal)[0].end ? 0 : level);
    const source = paint
      ? live ? liveRun(question, next.id, paint, signal) : stitched(question, next.id, paint, signal)
      : question.runs ? replay(question, next.id, level, signal) : liveRun(question, next.id, uniform, signal);
    $("status").textContent = `${next.name}${paint ? "" : ", " + percent(level)}. ${question.runs && !paint ? "Replaying a real run…" : "Writing…"}`;
    for await (const event of source) {
      if (signal.aborted) return;
      tokens.push(event.text);
      doses.push(event.dose);
      lights.push(event.light);
      if (event.top) tops.set(event.top.join(), (tops.get(event.top.join()) ?? 0) + 1);
      if (still) continue;
      if (event.dose && !doses.slice(0, -1).some(Boolean)) { // the first word on the drug, layer by layer
        mind.dose(event.dose * 0.5);
        if (inside) sides(readSoFar(tokens.slice(0, -1)), "…");
        await sweep(event.light, true, inside ? 60 : 42, signal);
      }
      pen.write(tokens, doses, false);
      mind.dose(event.dose);
      mind.light(event.light);
      if (inside) {
        sides(readSoFar(tokens.slice(0, -1)), event.text.trim() || "…");
        sum(event.light, doses.some(Boolean));
      }
      if (event.top) {
        $("readout").textContent = `Bright spots moved furthest from sober. Now: ${partName(event.top)}`;
      }
      $("readout").classList.toggle("on", !!event.top);
    }
    if (signal.aborted) return;
    if (!tokens.join("").trim()) throw new Error("Empty answer");
    pen.write(tokens, doses, true);
    const strongest = Math.max(...doses);
    shown = { tokens, doses, lights, strongest, paint, light: meanLight(lights) };
    $("readout").classList.remove("on");
    finished(next, tops);
    const marked = [...$("answer").querySelectorAll(".slip")].map(word => word.textContent).join(" ");
    $("spoken").textContent = `${next.name} answer: ${tokens.join("")}${marked ? ` Underlined as wrong: ${marked}` : ""}`;
    buttons();
    const hidden = inside || $("next").hidden ? 0 : $("next").getBoundingClientRect().bottom + 24 - $("shelf").getBoundingClientRect().top;
    if (hidden > 0) scrollBy({ top: hidden, behavior: still ? "auto" : "smooth" }); // the way on must not hide behind the drug names
    readyToRead();
    // Coming down: the light settles to the average of the whole answer.
    if (!still) await sleep(1400, signal);
    if (kept || reading) return;
    mind.light(shown.light);
    mind.dose(strongest * 0.6);
  } catch (error) {
    if (signal.aborted || error.name === "AbortError") return;
    failed(error);
  }
}

function finished(next, tops) {
  const most = [...tops].sort((a, b) => b[1] - a[1])[0];
  const where = isTask(question.id) ? verdict(shown.tokens) : most ? `Bright spots moved furthest from sober, most often ${partName(most[0].split(",").map(Number))}.` : "";
  const left = drugs.filter(({ id }) => ![...$("shelf").children].find(b => b.value === id).classList.contains("tried"));
  const more = next.id === "placebo" && (!isTask(question.id) || $("answer").querySelector(".slip")) ? "This push was random. It can sound strange too, so strange alone proves nothing."
    : left.length === 1 ? `Only the ${left[0].name} is left.` : "";
  $("status").textContent = [where, more].filter(Boolean).join(" ");
}

// For the two tasks with one right answer: what the underlined words are.
const ending = tokens => tokens.length >= 100 ? "cut" : "done";
function verdict(tokens) {
  const { wrong, complete, found } = slips(question.id, wordsFromPieces(tokens), ending(tokens)), many = wrong.length > 1;
  if (wrong.length) return question.id === "countdown" ? `Underlined: ${wrong.length} number${many ? "s that break" : " that breaks"} the count.`
    : `Underlined: ${wrong.length} name${many ? "s that don’t" : " that doesn’t"} belong there.`;
  if (complete) return "It got this right. Try another dose or another drug.";
  return found ? "No mistake in the list, but the list is not complete." : "It wrote no list that this page can check.";
}

function failed(error) {
  console.error(error);
  $("status").classList.remove("quiet");
  mind.sober();
  if (question) showSober(question.normal);
  $("readout").classList.remove("on");
  $("status").textContent = error.visitorMessage ?? "The answer didn’t arrive. Please try again.";
  buttons({ give: "Try again" });
}

function goHome() {
  stop();
  shown = null;
  endPainting();
  setDrug(null);
  mind.sober();
  look(false);
  body.dataset.scene = "intro";
  $("intro").hidden = false;
  $("trip").hidden = true;
  scrollTo(0, 0);
  place();
}

// ---- inside: the brain unfolds into a chart of the 36 x 33 parts ----

let inside = false, reading = null, sweeping = 0;
let pointed = [18, 0]; // where the arrow keys are
let followed = null; // the part that is followed through the answer
const columnAt = layer => (layer + 0.5) / 36 * 100 + "%";
const rowAt = part => (part + 0.5 + (part === 32 ? 0.8 : 0)) / 33.8 * 100 + "%";

function look(on) {
  if (inside === on || (on && body.dataset.scene !== "trip")) return;
  inside = on;
  if (on) body.dataset.inside = ""; else delete body.dataset.inside;
  $("inside-open").setAttribute("aria-pressed", on);
  $("inside").hidden = !on;
  $("answer").style.minHeight = "";
  if (!on) {
    mind.chart(null);
    notReading();
    if (shown && !kept) { mind.light(shown.light); mind.dose(shown.strongest * 0.6); }
  } else {
    scrollTo({ top: 0 });
    mark();
    readyToRead();
    if (reading && !still) play();
  }
  place();
}
new ResizeObserver(() => { if (inside) place(); }).observe($("chart"));

// Left of the chart: what the model has read. Right: the word that comes out.
const readSoFar = tokens => tokens.join("").replace(/[*#]+/g, "");
function sides(before, word) {
  const text = before.trim(), words = text.split(/\s+/);
  $("in").lastElementChild.textContent = text ? (words.length > 7 ? "… " : "") + words.slice(-7).join(" ") : question.question;
  $("out").lastElementChild.textContent = word;
  if (inside && narrow.matches) place(); // a longer text moves the chart
}

// Where the drug goes in.
function mark() {
  $("enter").replaceChildren();
  $("cell").textContent = "";
  $("inside-title").textContent = drug ? "To choose each word, the model works through 36 layers, from left to right. Big bright dots are the parts that the drug changed most."
    : "Pick a drug to see how it spreads through the model.";
  sides("", "…");
  if (!drug) return;
  const [from, to, how] = drug.enters, bar = document.createElement("i"), label = document.createElement("span");
  const start = how === "after" ? from : from - 1; // into the stream after a layer: between two columns
  bar.style.left = start / 36 * 100 + "%";
  if (from === to) bar.className = "place";
  else bar.style.width = (to - start) / 36 * 100 + "%";
  label.style.left = `clamp(5.5em, ${(start + to) / 72 * 100}%, 100% - 5.5em)`;
  label.textContent = from === 1 && to === 36 ? "The drug acts in every layer" : "The drug goes in here";
  $("enter").append(bar, label);
}

// The maps are rounded and have an upper end, so the text says "about" and "or more".
const FULL = 0.96;
const sizeOf = v => v * v * index.scale[drug.id];
function tell(light, [layer, part], { cut }) {
  const v = light[layer * 33 + part], size = sizeOf(v);
  $("cell").textContent = `Layer ${layer + 1}, ${part === 32 ? "MLP" : "head " + (part + 1)}` +
    (v === 0 ? ": too little change to show." : size < 0.1 ? ": changed by 0.1 times its usual size or less." : `: changed by about ${size.toFixed(1)} times its usual size${cut ? " or more" : ""}.`) +
    (part === 32 ? " An MLP works on one word at a time." : " A head looks back at earlier words.");
  $("spot").hidden = false;
  Object.assign($("spot").style, { left: columnAt(layer), top: rowAt(part) });
}
const strongestOf = light => { let top = 0; for (let i = 1; i < light.length; i++) if (light[i] > light[top]) top = i; return [Math.floor(top / 33), top % 33]; };

// One word, slowed down: the layers light up in the order in which the model computes them.
async function sweep(light, dosed, pace, signal) {
  const mine = ++sweeping, part = new Float32Array(36 * 33);
  $("spot").hidden = true;
  try {
    for (let layer = 0; layer < 36; layer++) {
      part.set(light.subarray(layer * 33, (layer + 1) * 33), layer * 33);
      mind.light(part);
      mind.front(layer);
      if (inside) {
        $("front").hidden = false;
        $("front").style.left = columnAt(layer);
        const [from, to] = drug.enters, here = dosed && layer + 1 >= from && layer + 1 <= to;
        $("cell").textContent = `Layer ${layer + 1} of 36${here ? ": the drug goes in" : ""}`;
      }
      await sleep(pace, signal);
      if (mine !== sweeping) return false;
    }
    return true;
  } finally {
    if (mine === sweeping) { mind.front(null); $("front").hidden = true; }
  }
}

function endSweep() {
  sweeping++;
  mind.front(null);
  $("front").hidden = true;
}

// After a run, any word can be read.
function notReading() {
  reading = null;
  pause();
  endSweep();
  if (inside && question) sides("", "…");
  $("spot").hidden = true;
  $("cell").textContent = "";
  $("slow").disabled = $("word").disabled = true;
  $("word-line").style.setProperty("--at", 0);
  $("word").value = 1;
  follow(null);
  $("answer").classList.remove("reading");
  $("answer").querySelector(".at")?.classList.remove("at");
}
function readyToRead() {
  const ready = inside && shown && !kept && !painted;
  $("slow").disabled = $("word").disabled = !ready;
  $("answer").classList.toggle("reading", Boolean(ready));
  if (!ready) return;
  $("word").max = wordsFromPieces(shown.tokens).length;
  read(+$("word").max);
}
function read(number) {
  if (!shown) return;
  endSweep();
  const word = wordsFromPieces(shown.tokens)[number - 1], at = $("answer").querySelectorAll(".w");
  const lights = shown.lights.slice(word.start, word.end), light = meanLight(lights);
  const dosed = shown.doses.slice(word.start, word.end).some(Boolean), before = shown.doses.slice(0, word.end).some(Boolean);
  reading = { number, light, dosed, cut: ([layer, part]) => lights.some(one => one[layer * 33 + part] >= FULL) };
  $("answer").querySelector(".at")?.classList.remove("at");
  at[number - 1]?.classList.add("at");
  if (at[number - 1]) $("answer").scrollTop = at[number - 1].offsetTop - 40; // a long answer scrolls in its own box
  $("word").value = number;
  $("word-line").style.setProperty("--at", (number - 1) / Math.max(1, +$("word").max - 1));
  const name = at[number - 1]?.textContent || "(formatting)";
  sides(readSoFar(shown.tokens.slice(0, word.start)), name);
  $("word").setAttribute("aria-valuetext", name);
  mind.dose(shown.strongest * 0.7);
  mind.light(light);
  pointed = followed ?? strongestOf(light);
  if (followed) return tell(light, followed, { cut: reading.cut(followed) });
  $("spot").hidden = true;
  sum(light, dosed || before);
}
// One sentence about a whole map.
function sum(light, started) {
  const many = light.reduce((count, v) => count + (sizeOf(v) >= 1), 0);
  const most = Math.max(...light), size = Math.max(0.1, sizeOf(most)).toFixed(1);
  $("cell").textContent = !started ? "Still sober at this word."
    : many ? `The drug changed about ${many} of the model’s 1,188 parts by more than their usual size.`
    : most ? `The biggest changes here are about ${size} times a part’s usual size${most >= FULL ? " or more" : ""}.${index.scale[drug.id] < 2 ? " The dots are magnified." : ""}`
    : "Too little change to show at this word.";
}

// Word after word, from the current one: the layers light up from left to right, then the word comes out.
let playing = null;
function pause() {
  playing = null;
  $("slow").textContent = "Play";
}
async function play() {
  if (!reading) return;
  const mine = playing = {}, last = +$("word").max;
  let number = reading.number < last ? reading.number : Math.max(1, wordsFromPieces(shown.tokens).findIndex(({ start, end }) => shown.doses.slice(start, end).some(Boolean)) + 1);
  $("slow").textContent = "Pause";
  try {
    for (; number <= last; number++) {
      read(number);
      const word = $("out").lastElementChild.textContent;
      if (!still) {
        $("out").lastElementChild.textContent = "…";
        if (!await sweep(reading.light, reading.dosed, 24, request.signal) || playing !== mine) return;
        read(number);
        $("out").lastElementChild.textContent = word;
      }
      await sleep(still ? 1200 : 650, request.signal);
      if (playing !== mine) return;
    }
    pause();
  } catch { /* stopped */ }
}
// One part through the whole answer: each word gets the light that this part had while the word was chosen.
function follow(cell) {
  followed = cell;
  const words = $("answer").querySelectorAll(".w");
  $("answer").classList.toggle("followed", Boolean(cell));
  if (!cell || !shown) return words.forEach(word => word.style.removeProperty("--h"));
  const at = cell[0] * 33 + cell[1];
  wordsFromPieces(shown.tokens).forEach(({ start, end }, i) => {
    const change = shown.lights.slice(start, end).reduce((sum, light) => sum + light[at] ** 2, 0) / (end - start);
    words[i]?.style.setProperty("--h", change);
  });
}
$("inside-open").onclick = () => look(!inside);
$("word").oninput = () => { pause(); read(+$("word").value); };
$("slow").onclick = () => {
  if (!reading) return;
  if (!playing) return play();
  pause();
  read(reading.number);
};
$("answer").addEventListener("click", event => {
  const word = event.target.closest(".w");
  if (!inside || !reading || !word) return;
  pause();
  read([...$("answer").querySelectorAll(".w")].indexOf(word) + 1);
});
// The dot under the pointer. Big dots cover their neighbors, so the nearest edge counts, not the nearest center.
function cellAt(event) {
  const box = $("chart").getBoundingClientRect(), wide = box.width / 36, high = box.height / 33.8, dot = Math.min(wide * 1.05, high * 1.15);
  const x = event.clientX - box.left, y = event.clientY - box.top, layer = Math.min(35, Math.max(0, Math.floor(x / wide)));
  let best = [layer, 0], least = Infinity;
  for (let l = Math.max(0, layer - 1); l <= Math.min(35, layer + 1); l++) for (let part = 0; part < 33; part++) {
    const v = reading.light[l * 33 + part], center = (part + 0.5 + (part === 32 ? 0.8 : 0)) * high;
    const gap = Math.hypot(x - (l + 0.5) * wide, y - center) - dot * (0.42 + 1.7 * v * v) * 0.43;
    if (gap < least) { least = gap; best = [l, part]; }
  }
  return best;
}
const show = cell => tell(reading.light, cell, { cut: reading.cut(cell) });
function toggle(cell) {
  pause();
  follow(followed?.join() === cell.join() ? null : cell);
  read(reading.number);
}
$("chart").onpointermove = event => { if (reading && !followed && !playing) show(cellAt(event)); };
$("chart").onclick = event => { if (reading) toggle(cellAt(event)); };
$("chart").onkeydown = event => {
  const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
  if (!reading || !(move || event.key === "Enter" || event.key === " ")) return;
  event.preventDefault();
  if (!move) return toggle(pointed);
  pointed = [Math.min(35, Math.max(0, pointed[0] + move[0])), Math.min(32, Math.max(0, pointed[1] + move[1]))];
  if (playing) { pause(); read(reading.number); }
  show(pointed);
  $("spoken").textContent = $("cell").textContent;
};
$("chart").onpointerleave = () => { if (reading && !playing) read(reading.number); };

// ---- drugs ----

const find = id => index.questions.find(q => q.id === id);

function tease(item) {
  const [id, level] = item.first;
  $("teaser").firstChild.textContent = `“${item.quote}”`;
  $("teaser").lastChild.textContent = `${item.name}, ${percent(level)} dose. Asked: ${find(id).question}`;
}

for (const item of drugs) {
  const button = document.createElement("button");
  button.type = "button";
  button.value = item.id;
  button.setAttribute("aria-pressed", false);
  button.style.setProperty("--from", item.a);
  const dot = document.createElement("span"), line = document.createElement("small");
  dot.className = "dot";
  line.textContent = item.line;
  button.append(dot, item.name, line);
  const look = () => {
    if (body.dataset.scene !== "intro" || !index) return;
    tease(item);
    mind.preview(item, 0.34);
  };
  const leave = () => { if (body.dataset.scene === "intro" && !body.classList.contains("leaving")) mind.preview(null, 0); };
  button.onpointerenter = event => { if (event.pointerType !== "touch") look(); };
  button.onpointerleave = leave;
  button.onfocus = () => { if (button.matches(":focus-visible")) look(); };
  button.onblur = leave;
  button.onclick = () => {
    if (!index) { early = button; return; } // taken as soon as the recordings are here
    if (body.classList.contains("leaving")) return;
    if (body.dataset.scene === "intro") {
      guided = true;
      wanted = 0.8;
      setQuestion(find(item.task));
    } else if (painted) { // while painting, a drug only changes the color
      setDrug(item);
      mind.preview(item, 0.25);
      return;
    }
    const paint = shown?.paint; // painted words belong to one question
    if (guided && !paint && item.task !== question.id) setQuestion(find(item.task));
    if (question.normal) trip(item, { from: button, paint });
  };
  $("shelf").append(button);
  const term = document.createElement("dt"), text = document.createElement("dd");
  term.textContent = item.name;
  text.textContent = item.how;
  $("mechanisms").append(term, text);
}

function settle(value, delay) { // take the new dose, once the visitor has stopped changing it
  if (value > 0) wanted = value;
  clearTimeout(settling);
  if (!painted && drug && question?.normal) settling = setTimeout(() => { if (!painted && drug) trip(drug); }, delay);
}
$("dose-input").oninput = () => {
  const value = +$("dose-input").value / 100;
  showDose(value);
  if (shown && !kept && !painted) mind.dose(value * 0.8); // the brain answers at once
};
$("dose-input").onchange = () => {
  const to = painted ? dose() : Math.max(free() ? 0.05 : 0, dose());
  glide(to);
  settle(to, 240);
};
$("dose-input").onkeydown = event => {
  const way = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key];
  if (!way) return;
  event.preventDefault();
  const list = free() ? Array.from({ length: 21 }, (_, i) => i / 20).slice(painted ? 0 : 1) : stops, now = dose();
  const next = way > 0 ? list.find(stop => stop > now + 0.001) : list.findLast(stop => stop < now - 0.001);
  if (next === undefined) return;
  showDose(next);
  settle(next, 500);
};

$("next").onclick = () => {
  const [id, level] = drug.first;
  guided = false;
  wanted = level;
  endPainting();
  setQuestion(find(id));
  $("give").focus({ preventScroll: true }); // the button that was pressed goes away
  trip(drug);
};
$("give").onclick = () => {
  if ($("give").dataset.busy) {
    stop();
    mind.sober();
    if (question.normal) showSober(question.normal);
    $("status").textContent = "Stopped. This is the sober answer.";
    buttons({ give: drug ? "Give it again" : "Try again" });
  } else if (painted) {
    if (!painted.some(Boolean)) { $("status").textContent = "Paint at least one word first."; return; }
    const words = wordsFromPieces(question.normal);
    const paint = words.flatMap(({ start, end }, i) => Array(end - start).fill(painted[i]));
    trip(drug ?? drugs[1], { paint, from: [...$("shelf").children].find(b => b.value === (drug ?? drugs[1]).id) });
  } else if (!question.normal) ask(question.question);
  else if (drug) trip(drug, { paint: shown?.paint });
  else $("status").textContent = "Pick a drug below.";
};

// ---- hold to see the sober answer ----

function sober(on) {
  if (on === Boolean(kept) || (on && !shown)) return;
  $("hold").setAttribute("aria-pressed", on);
  if (on) {
    notReading();
    kept = [...$("answer").childNodes];
    const status = $("status").textContent, long = $("answer").classList.contains("long");
    kept.after = () => { $("answer").classList.toggle("long", long); $("status").textContent = status; };
    showSober(question.normal);
    $("status").textContent = "The sober answer.";
    mind.sober();
  } else {
    $("answer").replaceChildren(...kept);
    kept.after();
    kept = null;
    if (shown) { mind.dose(shown.strongest * 0.6); mind.light(shown.light); }
    readyToRead();
  }
}
$("hold").onpointerdown = event => { $("hold").setPointerCapture(event.pointerId); sober(true); };
$("hold").onpointerup = $("hold").onpointercancel = $("hold").onlostpointercapture = $("hold").onblur = () => sober(false);
$("hold").onkeydown = event => { if (event.key === " " || event.key === "Enter") { event.preventDefault(); sober(true); } };
$("hold").onkeyup = () => sober(false);
$("hold").oncontextmenu = event => event.preventDefault();

// ---- painting ----

let stroke = null, current = 0;
const targets = () => $("answer").querySelectorAll(".w");

$("paint").onclick = () => {
  if (painted) { stop(); endPainting(); showSober(question.normal); mind.sober(); shown = null; buttons({ give: drug ? "Give it again" : "Pick a drug" }); $("status").textContent = "The sober answer."; return; }
  if (!live && !demo) {
    $("status").textContent = "Painting single words needs the live model, and it isn’t running here. Drag the dose to change the whole answer.";
    return;
  }
  stop();
  mind.sober();
  shown = null;
  showSober(question.normal);
  setStops([0, ...STOPS]);
  painted = wordsFromPieces(question.normal).map(() => 0);
  $("answer").classList.add("painting");
  $("paint").setAttribute("aria-pressed", true);
  $("status").textContent = "Drag over words to drug them. The dose below is your brush, and 0% wipes it off.";
  buttons({ give: "Give the drug" });
  current = Math.max(1, [...targets()].findIndex((word, i) => i && word.textContent));
  targets().forEach((word, i) => {
    word.dataset.index = i;
    word.setAttribute("role", "button");
    word.tabIndex = i === current ? 0 : -1;
    if (i === 0) word.setAttribute("aria-disabled", true);
    label(word, i);
  });
};
const label = (word, i) => word.setAttribute("aria-label", `${word.textContent.trim() || "blank"}, ${painted[i] ? percent(painted[i]) : "sober"}`);

function paintWord(i) {
  const word = targets()[i];
  if (!word) return;
  if (i === 0) { $("status").textContent = "The first word always stays sober. The model picks it before the drug starts."; return; }
  painted[i] = dose();
  if (painted[i]) { word.dataset.dose = ""; word.style.setProperty("--d", painted[i]); }
  else delete word.dataset.dose;
  label(word, i);
  mind.preview(drug ?? drugs[1], 0.08 + 0.35 * painted.reduce((a, b) => a + b, 0) / painted.length);
}
function moveTo(i) {
  const all = targets();
  if (all[current]) all[current].tabIndex = -1;
  const way = i < current ? -1 : 1;
  while (all[i] && !all[i].textContent) i += way; // a formatting mark has no visible word
  if (all[i]) current = i;
  all[current].tabIndex = 0;
  all[current].focus({ preventScroll: true });
}
$("answer").onkeydown = event => {
  if (!painted) return;
  const step = { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1 }[event.key];
  if (step) { event.preventDefault(); moveTo(current + step); targets()[current].scrollIntoView({ block: "nearest" }); }
  else if (event.key === "Enter" || event.key === " ") { event.preventDefault(); paintWord(current); }
};
$("answer").onclick = event => { // screen readers activate a word without a pointer
  const word = event.target.closest?.(".w");
  if (painted && word && event.detail === 0) paintWord(+word.dataset.index);
};
$("answer").onpointerdown = event => {
  const word = event.target.closest(".w");
  if (!painted || !word || event.button !== 0 || !event.isPrimary) return;
  $("answer").setPointerCapture(event.pointerId);
  stroke = { id: event.pointerId, x: event.clientX, y: event.clientY, at: +word.dataset.index, pending: event.pointerType === "touch" };
  if (!stroke.pending) { event.preventDefault(); moveTo(stroke.at); paintWord(stroke.at); }
};
function extend(event) {
  if (!stroke || !painted || stroke.id !== event.pointerId) return;
  if (stroke.pending) { // a finger that moves up or down scrolls, sideways or a tap paints
    const dx = Math.abs(event.clientX - stroke.x), dy = Math.abs(event.clientY - stroke.y);
    if (Math.max(dx, dy) < 7 && event.type !== "pointerup") return;
    if (dy >= 7 && dy > dx) { stroke = null; return; }
    stroke.pending = false;
    paintWord(stroke.at);
  }
  const word = document.elementFromPoint(event.clientX, event.clientY)?.closest("#answer .w");
  if (!word) return;
  const to = +word.dataset.index;
  while (stroke.at !== to) { stroke.at += Math.sign(to - stroke.at); paintWord(stroke.at); }
}
$("answer").onpointermove = extend;
$("answer").onpointerup = event => { extend(event); stroke = null; };
$("answer").onpointercancel = $("answer").onlostpointercapture = () => { stroke = null; };

// ---- questions ----

function listQuestions() {
  let group = "";
  $("list").replaceChildren(...index.questions.flatMap(item => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = item.question;
    button.setAttribute("aria-current", item === question);
    button.onclick = () => {
      $("questions").close();
      guided = false;
      if (item.id === "who") wanted = 1; // below 100%, most drugs only say "I'm a language model" here
      setQuestion(item);
      scrollTo({ top: 0 });
      trip(drug ?? drugs[1]);
    };
    if (item.group === group) return button;
    const title = document.createElement("h3");
    title.textContent = group = item.group;
    return [title, button];
  }));
}
$("question").onclick = () => { listQuestions(); $("questions").showModal(); };

async function ask(prompt) {
  guided = false;
  const signal = stop();
  endPainting();
  setDrug(null);
  mind.sober();
  shown = null;
  setQuestion({ id: null, question: prompt, doses: STOPS, normal: null, runs: null });
  $("answer").replaceChildren();
  $("status").textContent = "Writing the sober answer…";
  buttons({ busy: true });
  const tokens = [];
  try {
    for await (const event of server(prompt, null, null, signal)) {
      if (event.row !== "normal") continue;
      tokens.push(event.text);
      showSober(tokens);
    }
    if (signal.aborted) return;
    if (!tokens.join("").trim()) throw new Error("Empty answer");
    question.normal = tokens;
    $("status").textContent = "That is the sober answer. Now pick a drug.";
    buttons({ give: "Pick a drug" });
  } catch (error) {
    if (signal.aborted) return;
    question.normal = null;
    $("answer").replaceChildren();
    $("status").textContent = error.visitorMessage ?? "The answer didn’t arrive. Please try again.";
    buttons({ give: "Try again" });
  }
}
$("own").onsubmit = event => {
  event.preventDefault();
  const prompt = $("prompt").value.trim();
  if (!prompt) return $("prompt").focus();
  $("questions").close();
  ask(prompt);
};

// ---- start ----

for (const dialog of document.querySelectorAll("dialog")) {
  dialog.onclick = event => { if (event.target === dialog) dialog.close(); };
}
$("about-open").onclick = () => $("about").showModal();
$("home").onclick = goHome;
addEventListener("resize", place);
addEventListener("scroll", () => {
  body.classList.toggle("scrolled", scrollY > 24);
  if (narrow.matches) place();
}, { passive: true });
addEventListener("pointermove", event => {
  if (event.pointerType !== "touch") mind.point(event.clientX / innerWidth * 2 - 1, event.clientY / innerHeight * 2 - 1);
});
$("banner").hidden = !demo;
place();

try {
  const response = await fetch("replays/index.json", { cache: "no-cache" });
  if (!response.ok) throw new Error("Recordings missing");
  index = await response.json();
  tease(drugs[0]);
  early?.click();
} catch (error) {
  console.error(error);
  $("teaser").firstChild.textContent = "The recordings didn’t load. Please reload the page.";
}
if (!demo) {
  try { live = (await (await fetch("live")).json()).live === true; } catch { live = false; }
}
$("own").hidden = !live;
$("own-note").hidden = live;
