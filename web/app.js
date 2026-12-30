import { wordsFromPieces, paintPerPiece } from "./core.js";

const byId = id => document.getElementById(id);
const promptInput = byId("prompt");
const normal = byId("normal");
const drugged = byId("drugged");
const give = byId("give");
const stop = byId("stop");
const status = byId("status");
const hint = byId("hint");
const instruction = hint.textContent;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

const drugs = [
  ["Stimulant", "#fa5039", "Sharpens attention"],
  ["Depressant", "#4890ef", "Dampens neuron activity"],
  ["Hallucinogen", "#df3187", "Favors related words"],
  ["Dissociative", "#8456e1", "Adds noise to memory"],
  ["Deliriant", "#edbb21", "Lowers attention to the prompt"],
  ["Anaesthetic", "#12afa1", "Weakens links to earlier words"],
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
let normalRequest = 0;
let outputRequest = 0;
let timer;
let hintTimer;

// This is the only data boundary. The fixture has aligned alternatives so
// each painted token can be replaced independently, including subwords.
async function getRun({ prompt, drug, paint }) {
  const response = await fetch("./fake_run.json");
  if (!response.ok) throw new Error("Sample unavailable");
  const sample = await response.json();
  const tokens = sample.normal.tokens;
  const normal = { tokens, paint: paint ?? tokens.map(() => 0) };
  if (!drug) return { format: sample.format, prompt, drug: null, normal };

  const dose = sample.drugged.tokens.map((_, i) => paint[i] ?? 0);
  const drugged = {
    tokens: sample.drugged.tokens.map((piece, i) =>
      dose[i] || i >= tokens.length ? piece : tokens[i]),
    dose,
  };
  // Keep the synthetic change rows aligned with the selected pieces.
  const bytes = atob(sample.change.data);
  const rowSize = 36 * 33;
  const data = dose.map((value, i) => value
    ? bytes.slice(i * rowSize, (i + 1) * rowSize)
    : "\0".repeat(rowSize)).join("");
  return { ...sample, prompt, drug, normal, drugged, change: { ...sample.change, data: btoa(data) } };
}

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
  clearTimeout(timer);
  document.body.style.removeProperty("--wash");
  stop.hidden = true;
  give.textContent = "Give the drug";
  drugged.setAttribute("aria-busy", "false");
  status.textContent = message;
}

function resetOutput() {
  outputRequest++;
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
  normal.replaceChildren();
  byId("retry-normal").hidden = true;
  const state = byId("normal-state");
  state.textContent = "Loading answer…";
  const id = ++normalRequest;
  try {
    const run = await getRun({ prompt, drug: null, paint: null });
    if (id !== normalRequest) return;
    if (!run.normal.tokens.join("").trim()) {
      state.textContent = "The normal answer was empty.";
      return;
    }
    showNormal(run.normal.tokens);
    state.textContent = "";
    give.disabled = false;
  } catch {
    if (id !== normalRequest) return;
    state.textContent = "Couldn’t load the normal answer.";
    byId("retry-normal").hidden = false;
  }
}

function write({ tokens, dose }) {
  const output = wordsFromPieces(tokens);
  if (!tokens.join("").trim()) {
    finish("The drugged answer was empty.");
    return;
  }
  status.textContent = "Writing…";
  let i = 0;
  function next() {
    do {
      const word = output[i++];
      const amount = dose[word.start] ?? 0;
      appendWord(drugged, word.text, amount);
      if (!reducedMotion.matches) document.body.style.setProperty("--wash", amount * 13 + "%");
    } while (reducedMotion.matches && i < output.length);
    if (i < output.length) timer = setTimeout(next, 60);
    else finish(selectedDrug + " sample.");
  }
  next();
}

async function giveDrug() {
  if (!doses.some(Boolean)) {
    status.textContent = "Paint at least one word first.";
    return;
  }
  resetOutput();
  const id = outputRequest;
  give.textContent = "Restart";
  stop.hidden = false;
  drugged.setAttribute("aria-busy", "true");
  status.textContent = "Loading answer…";
  try {
    const run = await getRun({
      prompt, drug: selectedDrug.toLowerCase(), paint: paintPerPiece(words, doses),
    });
    if (id === outputRequest) write(run.drugged);
  } catch {
    if (id !== outputRequest) return;
    finish("Couldn’t load the drugged answer.");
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
  outputRequest++;
  finish("Stopped.");
  give.focus();
};

promptInput.value = examples[0].textContent;
selectDrug();
loadNormal();
