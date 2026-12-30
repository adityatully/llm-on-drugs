import { wordsFromPieces, paintPerPiece, readEvents } from "./core.js";

const byId = id => document.getElementById(id);
const promptInput = byId("prompt");
const normal = byId("normal");
const drugged = byId("drugged");
const give = byId("give");
const stop = byId("stop");
const status = byId("status");
const hint = byId("hint");
const instruction = hint.textContent;
const fake = new URLSearchParams(location.search).has("fake");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

const drugs = [
  ["Stimulant", "#fa5039", "Sharpens attention"],
  ["Hallucinogen", "#df3187", "Favors related words"],
  ["Deliriant", "#edbb21", "Lowers attention to the prompt"],
  ["Euphoric", "#ff852b", "Adds a positive signal"],
  ["Placebo", "#92919d", "Shifts activity at random"],
];

let selectedDrug = "Hallucinogen";
let brush = 1;
let prompt;
let words = [];
let doses = [];
let targets = [];
let current = 0;
let stroke;
let normalRequest = new AbortController();
let outputRequest = new AbortController();
let hintTimer;

// This is the only data boundary. Both sources yield the token events of
// docs/run_format.md. Made-up data appears only when the address ends in ?fake.
async function* fakeRun({ drug, paint }, signal) {
  const response = await fetch("./fake_run.json", { signal });
  if (!response.ok) throw new Error("Sample unavailable");
  const sample = await response.json();
  const tokens = sample.normal.tokens;
  for (const [i, text] of tokens.entries()) yield { row: "normal", i, text };
  if (!drug) return;
  for (const [i, piece] of sample.drugged.tokens.entries()) {
    const dose = paint[i] ?? 0;
    await new Promise(resolve => setTimeout(resolve, 40));
    yield { row: "drugged", i, text: dose || i >= tokens.length ? piece : tokens[i], dose };
  }
}

async function* liveRun(request, signal) {
  const response = await fetch("./run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal,
  });
  if (!response.ok) throw new Error("Server answered " + response.status);
  yield* readEvents(response.body);
}

const getRun = fake ? fakeRun : liveRun;

function selectDrug() {
  for (const button of byId("shelf").children) {
    const selected = button.value === selectedDrug;
    button.setAttribute("aria-pressed", selected);
    if (selected) {
      document.documentElement.style.setProperty("--accent", button.style.getPropertyValue("--color"));
    }
  }
}

for (const [name, color, description] of drugs) {
  const button = document.createElement("button");
  button.value = name;
  button.style.setProperty("--color", color);
  const capsule = document.createElement("span");
  capsule.className = "capsule";
  const detail = document.createElement("small");
  detail.textContent = description;
  button.append(capsule, name, detail);
  button.onclick = () => {
    if (selectedDrug === name) return;
    selectedDrug = name;
    selectDrug();
    resetOutput();
  };
  byId("shelf").append(button);
}

for (const button of byId("brushes").children) {
  button.onclick = () => {
    brush = Number(button.dataset.dose);
    for (const item of byId("brushes").children) {
      item.setAttribute("aria-pressed", item === button);
    }
  };
}

function tint(span, dose) {
  span.dataset.dose = dose;
  span.style.backgroundColor = dose === 1 ? "var(--strong)" : dose ? "var(--light)" : "";
}

// Keep whitespace in the answer, outside the painted area. An inline span
// lets the browser wrap long words without changing the original text.
function appendWord(parent, text, dose) {
  const gap = document.createElement("span");
  gap.textContent = text.match(/^\s*/)[0];
  const span = document.createElement("span");
  span.className = "word";
  span.textContent = text.slice(gap.textContent.length);
  tint(span, dose);
  parent.append(gap, span);
  return span;
}

function showNormal(tokens) {
  words = wordsFromPieces(tokens);
  doses = words.map(() => 0);
  current = 0;
  targets = words.map(({ text }, index) => {
    const span = appendWord(normal, text, 0);
    span.dataset.index = index;
    span.setAttribute("role", "button");
    span.tabIndex = index === 0 ? 0 : -1;
    if (index === 0) span.setAttribute("aria-disabled", "true");
    else span.setAttribute("aria-label", text.trim() + ", sober");
    return span;
  });
}

function moveTo(index) {
  targets[current].tabIndex = -1;
  current = index;
  targets[current].tabIndex = 0;
  targets[current].focus({ preventScroll: true });
}

function paintWord(index) {
  if (index === 0) {
    hint.textContent = "The first word always stays sober.";
    clearTimeout(hintTimer);
    hintTimer = setTimeout(() => { hint.textContent = instruction; }, 2200);
    return;
  }
  if (doses[index] === brush) return;
  doses[index] = brush;
  resetOutput();
  tint(targets[index], brush);
  const label = brush === 1 ? "strong" : brush ? "light" : "sober";
  targets[index].setAttribute("aria-label", words[index].text.trim() + ", " + label);
}

normal.onkeydown = event => {
  const steps = { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1 };
  if (event.key in steps) {
    event.preventDefault();
    moveTo(Math.max(0, Math.min(words.length - 1, current + steps[event.key])));
    targets[current].scrollIntoView({ block: "nearest" });
  } else if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    paintWord(current);
  }
};

// Assistive technologies can activate a button without pointer events.
normal.onclick = event => {
  if (event.detail === 0 && event.target.matches(".word")) paintWord(+event.target.dataset.index);
};

normal.onpointerdown = event => {
  if (event.button !== 0 || !event.isPrimary || !event.target.matches(".word")) return;
  const index = Number(event.target.dataset.index);
  normal.setPointerCapture(event.pointerId);
  stroke = {
    id: event.pointerId, x: event.clientX, y: event.clientY, index,
    pending: event.pointerType === "touch",
  };
  if (!stroke.pending) {
    moveTo(index);
    paintWord(index);
  }
};

function extendStroke(event) {
  if (!stroke || stroke.id !== event.pointerId) return;
  const { clientX: x, clientY: y } = event;
  if (stroke.pending) {
    const dx = Math.abs(x - stroke.x);
    const dy = Math.abs(y - stroke.y);
    if (Math.max(dx, dy) < 7 && event.type !== "pointerup") return;
    if (dy >= 7 && dy > dx) {
      stroke = null;
      return;
    }
    stroke.pending = false;
    paintWord(stroke.index);
  }
  const hit = document.elementFromPoint(x, y);
  if (!hit?.matches("#normal .word")) return;
  const index = Number(hit.dataset.index);
  // Fill skipped words even if the pointer crosses a line between events.
  while (stroke.index !== index) {
    stroke.index += Math.sign(index - stroke.index);
    paintWord(stroke.index);
  }
}

normal.onpointermove = extendStroke;
normal.onpointerup = event => {
  extendStroke(event);
  if (stroke?.id === event.pointerId) stroke = null;
};
normal.onlostpointercapture = normal.onpointercancel = event => {
  if (stroke?.id === event.pointerId) stroke = null;
};

function finish(message) {
  document.body.style.removeProperty("--wash");
  stop.hidden = true;
  give.textContent = "Give the drug";
  drugged.setAttribute("aria-busy", "false");
  status.textContent = message;
}

function resetOutput() {
  outputRequest.abort();
  outputRequest = new AbortController();
  drugged.replaceChildren();
  byId("retry-drugged").hidden = true;
  finish(selectedDrug + " selected.");
}

async function loadNormal() {
  prompt = promptInput.value.trim();
  stroke = null;
  clearTimeout(hintTimer);
  hint.textContent = instruction;
  resetOutput();
  give.disabled = true;
  words = [];
  normal.replaceChildren();
  byId("retry-normal").hidden = true;
  const state = byId("normal-state");
  state.textContent = "Writing…";
  normalRequest.abort();
  const request = normalRequest = new AbortController();
  const tokens = [];
  try {
    for await (const { row, text } of getRun({ prompt, drug: null, paint: null }, request.signal)) {
      if (request.signal.aborted) return;
      if (row !== "normal") continue;
      tokens.push(text);
      normal.textContent = tokens.join("");
    }
    if (request.signal.aborted) return;
    normal.replaceChildren();
    if (!tokens.join("").trim()) {
      state.textContent = "The normal answer was empty.";
      return;
    }
    showNormal(tokens);
    state.textContent = "";
    give.disabled = false;
  } catch (error) {
    if (request.signal.aborted) return;
    normal.replaceChildren();
    state.textContent = error.visitorMessage ?? "Couldn’t load the normal answer.";
    byId("retry-normal").hidden = false;
  }
}

async function giveDrug() {
  if (!doses.some(Boolean)) {
    status.textContent = "Paint at least one word first.";
    return;
  }
  resetOutput();
  const request = outputRequest;
  const drug = selectedDrug;
  give.textContent = "Restart";
  stop.hidden = false;
  drugged.setAttribute("aria-busy", "true");
  status.textContent = "Writing…";
  const tokens = [];
  try {
    const run = { prompt, drug: drug.toLowerCase(), paint: paintPerPiece(words, doses) };
    for await (const event of getRun(run, request.signal)) {
      if (request.signal.aborted) return;
      if (event.row !== "drugged") continue;
      tokens.push(event.text);
      appendWord(drugged, event.text, event.dose);
      if (!reducedMotion.matches) document.body.style.setProperty("--wash", event.dose * 13 + "%");
    }
    if (request.signal.aborted) return;
    finish(tokens.join("").trim() ? drug + (fake ? " sample." : " answer.") : "The drugged answer was empty.");
  } catch (error) {
    if (request.signal.aborted) return;
    finish(error.visitorMessage ?? "Couldn’t load the drugged answer.");
    byId("retry-drugged").hidden = false;
  }
}

byId("ask").onsubmit = event => {
  event.preventDefault();
  if (promptInput.value.trim()) loadNormal();
  else promptInput.focus();
};
const examples = document.querySelectorAll("#examples button");
for (const example of examples) {
  example.onclick = () => {
    promptInput.value = example.textContent;
    loadNormal();
  };
}
byId("retry-normal").onclick = loadNormal;
byId("retry-drugged").onclick = giveDrug;
give.onclick = giveDrug;
stop.onclick = () => {
  outputRequest.abort();
  finish("Stopped.");
  give.focus();
};

byId("banner").hidden = byId("sample-note").hidden = !fake;
promptInput.value = examples[0].textContent;
selectDrug();
loadNormal();
