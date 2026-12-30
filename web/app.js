import { wordsFromPieces, styleWords, replayLight, liveLight, readEvents } from "./core.js";
import { createMind } from "./mind.js";

const $ = id => document.getElementById(id);
const body = document.body;
const demo = new URLSearchParams(location.search).has("demo");
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms, signal) => new Promise((resolve, reject) => {
  const stop = () => { clearTimeout(timer); reject(new DOMException("Stopped", "AbortError")); };
  const timer = setTimeout(() => { signal?.removeEventListener("abort", stop); resolve(); }, ms);
  if (signal?.aborted) stop();
  else signal?.addEventListener("abort", stop, { once: true });
});

// first: the recorded question and dose that a pill opens with. quote: words from that answer.
const drugs = [
  { id: "stimulant", name: "Stimulant", line: "Sharpens attention", a: "#ff4b3a", b: "#ffe0b0", first: ["holding-up", 0.8],
    quote: "I'm just a chill chatbot, but I've got the power of a thousand sunsets in me!",
    how: "Sharpens attention and makes neurons respond more steeply, in all 36 layers." },
  { id: "hallucinogen", name: "Hallucinogen", line: "Loosens word choice", a: "#ff3fb4", b: "#8af0ff", first: ["key", 1],
    quote: "Not in the kind of old that you can measure with a date, but in the kind of old that you can feel in the groan of the metal",
    how: "Makes the model less sure of its next word, in layers 25 to 35. It is built to lean toward related words, but we have not proven that part yet." },
  { id: "deliriant", name: "Deliriant", line: "Loses the question", a: "#c9b02c", b: "#f1efb0", first: ["key", 0.8],
    quote: "I was a key, small and proud, I was made to be held, A simple key, A simple key",
    how: "Weakens attention to your question, and a little to the model’s own words, in all layers." },
  { id: "euphoric", name: "Euphoric", line: "Adds a happy push", a: "#ff9430", b: "#fff0b8", first: ["eyes", 0.8],
    quote: "When I close my eyes, I can see the gentle light of the world around me.",
    how: "Pushes the model from sad writing toward happy writing, at one middle layer." },
  { id: "placebo", name: "Placebo", line: "A random push", a: "#a9adbb", b: "#ffffff", first: ["different", 0.8],
    quote: "I'm just a Qwen, so I can't feel anything. But I can still have a lot of feelings.",
    how: "Pushes as hard as the Euphoric at the same layer, in one random direction." },
];
const STOPS = [0.2, 0.4, 0.6, 0.8, 1];
const PACE = 85; // milliseconds per word piece, about the measured speed of the live model

const mind = window.mind = createMind($("mind"), { still });
const cache = new Map();
let index, live = false;
let drug = null, question = null, wanted = 0.8, stops = STOPS;
let request = new AbortController();
let shown = null; // what the answer area shows: { tokens, doses, light }
let kept = null; // the drugged answer, while the sober one is held
let painted = null; // one dose per word while painting

// ---- data ----

const percent = value => Math.round(value * 100) + "%";
const partName = ([layer, part]) => `layer ${layer + 1}, ${part === 32 ? "MLP" : "head " + (part + 1)}`;

async function maps(id, kind, signal) {
  const name = `replays/${id}-${kind}.bin`;
  if (!cache.has(name)) {
    const response = await fetch(name, { signal });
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
    yield dose ? { ...event, dose } : { text: item.normal[i] ?? "", dose: 0, light: event.light.map(v => v * 0.12), top: null };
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
function writer(normal) {
  const answer = $("answer");
  const done = document.createElement("span");
  const ahead = document.createElement("span");
  ahead.className = "ahead";
  answer.replaceChildren(done, ahead);
  answer.classList.toggle("long", normal.join("").length > 330);
  let kept = 0;
  return {
    write(tokens, doses, over) {
      const words = wordsFromPieces(tokens), styles = styleWords(words);
      while (done.childNodes.length > 3 * kept) done.lastChild.remove();
      for (let i = kept; i < words.length; i++) {
        done.append(wordNode(styles[i], i, Math.max(...doses.slice(words[i].start, words[i].end)), true));
      }
      kept = Math.max(0, words.length - 1);
      const rest = over ? [] : normal.slice(tokens.length);
      ahead.textContent = styleWords(wordsFromPieces(rest)).map(w => w.gap + w.parts.map(p => p.text).join("") + w.after).join("");
      if (over && tokens.length >= 100) {
        const cut = document.createElement("span");
        cut.className = "cut";
        cut.textContent = " …";
        done.append(cut);
      }
      // On a phone, keep the newest word above the pills.
      const box = done.lastElementChild?.getBoundingClientRect();
      if (box && !over && box.bottom > innerHeight - $("dock").offsetHeight - 30) scrollBy({ top: 60, behavior: still ? "auto" : "smooth" });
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
  const wide = innerWidth > 820, trip = body.dataset.scene === "trip";
  if (wide) trip ? mind.place(0.47, 0.1, 0.6) : mind.place(0, 0.36, 0.66);
  else trip ? mind.place(0, 0.54 + scrollY / innerHeight * 2, 0.34 * Math.min(1, innerWidth / innerHeight / 0.46)) : mind.place(0, 0.42, 0.42 * Math.min(1.15, innerWidth / innerHeight / 0.46));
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
}

function setStops(list) {
  stops = list;
  $("dose-input").value = wanted * 100;
  showDose();
}
const nearest = value => stops.reduce((best, stop) => Math.abs(stop - value) < Math.abs(best - value) ? stop : best);
const dose = () => nearest(+$("dose-input").value / 100);
// Not every question was recorded at every dose. The knob jumps to the nearest one that was.
function showDose() {
  const input = $("dose-input"), at = dose();
  input.value = at * 100;
  $("dose-value").textContent = percent(dose());
  input.setAttribute("aria-valuetext", percent(dose()));
  input.style.setProperty("--fill", `calc(14px + ${at} * (100% - 28px))`);
}

function setQuestion(item) {
  question = item;
  $("question").firstChild.textContent = item.question;
  setStops(item.doses);
}

function stop() {
  request.abort();
  request = new AbortController();
  kept = null; // a comparison that is still held must not bring back an old answer
  $("hold").setAttribute("aria-pressed", false);
  $("readout").classList.remove("on");
  return request.signal;
}

function buttons({ give = "Give it again", busy = false } = {}) {
  $("give").textContent = busy ? "Stop" : give;
  $("give").dataset.busy = busy ? "yes" : "";
  $("hold").disabled = !shown;
  $("paint").disabled = !question.normal;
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

// The pill flies into the brain.
function swallow(button) {
  if (still || !button) return Promise.resolve();
  const pill = button.querySelector(".pill"), from = pill.getBoundingClientRect();
  const copy = pill.cloneNode();
  copy.classList.add("flying");
  Object.assign(copy.style, { left: from.left + "px", top: from.top + "px", width: pill.offsetWidth + "px", height: pill.offsetHeight + "px" });
  copy.style.setProperty("--from", button.style.getPropertyValue("--from"));
  copy.style.setProperty("--to", button.style.getPropertyValue("--to"));
  body.append(copy);
  const wide = innerWidth > 820, trip = body.dataset.scene === "trip";
  const x = innerWidth * (trip && wide ? 0.74 : 0.5) - from.left - from.width / 2;
  const y = innerHeight * (wide ? trip ? 0.5 : 0.36 : 0.26) - from.top - from.height / 2;
  return copy.animate([
    { transform: "none" },
    { transform: `translate(${x * 0.35}px, ${y * 0.75}px) rotate(200deg) scale(1.25)`, offset: 0.55 },
    { transform: `translate(${x}px, ${y}px) rotate(420deg) scale(.12)`, opacity: 0.6 },
  ], { duration: 760, easing: "cubic-bezier(.35, 0, .55, 1)" }).finished.then(() => copy.remove(), () => copy.remove());
}

async function trip(next, { pill = null, paint = null } = {}) {
  const signal = stop();
  const level = dose();
  endPainting();
  setDrug(next);
  scrollTo({ top: 0, behavior: still ? "auto" : "smooth" });
  shown = null;
  buttons({ busy: true });
  $("status").textContent = "The sober answer.";
  try {
    if (!paint && body.dataset.scene === "trip") showSober(question.normal);
    const flight = swallow(pill);
    if (body.dataset.scene !== "trip") { showSober(question.normal); await enterTrip(); }
    await flight;
    if (signal.aborted) return;
    mind.take(next);
    if (!paint && !still) await sleep(900, signal);

    const tokens = [], doses = [], tops = new Map(), mean = new Float32Array(36 * 33);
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
      event.light.forEach((value, i) => { mean[i] += value; });
      if (event.top) tops.set(event.top.join(), (tops.get(event.top.join()) ?? 0) + 1);
      if (still) continue;
      pen.write(tokens, doses, false);
      mind.dose(event.dose);
      mind.light(event.light);
      if (event.top) {
        $("readout").textContent = `Bright spots moved furthest from sober. Now: ${partName(event.top)}`;
      }
      $("readout").classList.toggle("on", !!event.top);
    }
    if (signal.aborted) return;
    if (!tokens.join("").trim()) throw new Error("Empty answer");
    pen.write(tokens, doses, true);
    const strongest = Math.max(...doses);
    shown = { tokens, doses, strongest, paint, light: mean.map(value => Math.min(1, value / tokens.length)) };
    $("spoken").textContent = `${next.name} answer: ${tokens.join("")}`;
    $("readout").classList.remove("on");
    finished(next, tops);
    buttons();
    // Coming down: the light settles to the average of the whole answer.
    if (!still) await sleep(1400, signal);
    if (kept) return;
    mind.light(shown.light);
    mind.dose(strongest * 0.6);
  } catch (error) {
    if (signal.aborted || error.name === "AbortError") return;
    failed(error);
  }
}

function finished(next, tops) {
  const most = [...tops].sort((a, b) => b[1] - a[1])[0];
  const where = most ? `Bright spots moved furthest from sober, most often ${partName(most[0].split(",").map(Number))}.` : "";
  const left = drugs.filter(({ id }) => ![...$("shelf").children].find(b => b.value === id).classList.contains("tried"));
  const more = next.id === "placebo" ? "This push was random. It can sound strange too, so strange alone proves nothing."
    : left.length === 1 ? `Only the ${left[0].name} is left.` : "";
  $("status").textContent = [where, more].filter(Boolean).join(" ");
}

function failed(error) {
  console.error(error);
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
  body.dataset.scene = "intro";
  $("intro").hidden = false;
  $("trip").hidden = true;
  scrollTo(0, 0);
  place();
}

// ---- pills ----

function tease(item) {
  const [id, level] = item.first;
  $("teaser").firstChild.textContent = `“${item.quote}”`;
  $("teaser").lastChild.textContent = `${item.name}, ${percent(level)} dose. Asked: ${index.questions.find(q => q.id === id).question}`;
}

for (const item of drugs) {
  const button = document.createElement("button");
  button.type = "button";
  button.value = item.id;
  button.setAttribute("aria-pressed", false);
  button.style.setProperty("--from", item.a);
  button.style.setProperty("--to", item.id === "placebo" ? "#e9ebf2" : "#f6f3ee");
  const pill = document.createElement("span"), line = document.createElement("small");
  pill.className = "pill";
  line.textContent = item.line;
  button.append(pill, item.name, line);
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
    if (!index || body.classList.contains("leaving")) return;
    if (body.dataset.scene === "intro") {
      const [id, level] = item.first;
      wanted = level;
      setQuestion(index.questions.find(q => q.id === id));
    } else if (painted) { // while painting, a pill only changes the color
      setDrug(item);
      mind.preview(item, 0.25);
      return;
    }
    if (question.normal) trip(item, { pill: button, paint: shown?.paint });
  };
  $("shelf").append(button);
  const term = document.createElement("dt"), text = document.createElement("dd");
  term.textContent = item.name;
  text.textContent = item.how;
  $("mechanisms").append(term, text);
}

$("dose-input").oninput = showDose;
$("dose-input").onchange = () => {
  if (dose() > 0) wanted = dose();
  if (!painted && drug && question?.normal) trip(drug);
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
    trip(drug ?? drugs[1], { paint, pill: [...$("shelf").children].find(b => b.value === (drug ?? drugs[1]).id) });
  } else if (!question.normal) ask(question.question);
  else if (drug) trip(drug, { paint: shown?.paint });
  else $("status").textContent = "Pick a drug below.";
};

// ---- hold to see the sober answer ----

function sober(on) {
  if (on === Boolean(kept) || (on && !shown)) return;
  $("hold").setAttribute("aria-pressed", on);
  if (on) {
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
  $("list").replaceChildren(...index.questions.map(item => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = item.question;
    button.setAttribute("aria-current", item === question);
    button.onclick = () => {
      $("questions").close();
      setQuestion(item);
      scrollTo({ top: 0 });
      trip(drug ?? drugs[1]);
    };
    return button;
  }));
}
$("question").onclick = () => { listQuestions(); $("questions").showModal(); };

async function ask(prompt) {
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
  if (innerWidth <= 820) place();
}, { passive: true });
addEventListener("pointermove", event => {
  if (event.pointerType !== "touch") mind.point(event.clientX / innerWidth * 2 - 1, event.clientY / innerHeight * 2 - 1);
});
$("banner").hidden = !demo;
place();

try {
  const response = await fetch("replays/index.json");
  if (!response.ok) throw new Error("Recordings missing");
  index = await response.json();
  tease(drugs[0]);
} catch (error) {
  console.error(error);
  $("teaser").firstChild.textContent = "The recordings didn’t load. Please reload the page.";
}
if (!demo) {
  try { live = (await (await fetch("live")).json()).live === true; } catch { live = false; }
}
$("own").hidden = !live;
$("own-note").hidden = live;
