import { wordsFromPieces, paintPerPiece, decodeChange, readEvents, styleWords, replayLight, liveLight, meanLight, isTask, slips } from "./core.js";

const results = [];
let failures = 0;

function check(name, test) {
  try {
    test();
    results.push("PASS  " + name);
  } catch (error) {
    failures++;
    results.push("FAIL  " + name + "\n" + error.message);
  }
}

function equal(actual, expected) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    throw new Error("Expected " + JSON.stringify(expected) + ", got " + JSON.stringify(actual));
  }
}

const pieces = ["Sun", "set", " over", " sea", "weed", ".", "\n", "", "🌊"];
const words = wordsFromPieces(pieces);

check("Spaces and newlines start words, punctuation stays attached", () => {
  equal(words, [
    { text: "Sunset", start: 0, end: 2 },
    { text: " over", start: 2, end: 3 },
    { text: " seaweed.", start: 3, end: 6 },
    { text: "\n🌊", start: 6, end: 9 },
  ]);
});

check("Real Qwen pieces: a blank at the end of a token, and an emoji split after a space", () => {
  const line = wordsFromPieces(["Tea", ".\n", "Next", " one"]);
  equal(line.map(word => word.text), ["Tea.\n", "Next", " one"]);
  equal(paintPerPiece(line, [0, 1, 0.4]), [0, 0, 1, 0.4]);
  const emoji = wordsFromPieces(["Te", "a", "", "", " 🌊"]);
  equal(paintPerPiece(emoji, [0, 1]), [0, 0, 1, 1, 1]);
});

check("Joining preserves every character", () => {
  for (const parts of [pieces, ["", "🍐", "  <b>", "!", "\n\nNext", " "], [], ["\n"]]) {
    equal(wordsFromPieces(parts).map(word => word.text).join(""), parts.join(""));
  }
});

check("Blank lines do not take the first word’s lock or add keyboard stops", () => {
  const lines = wordsFromPieces(["", "\n", " Start", "\n", "\nNext", "\n"]);
  equal(lines.map(word => word.text), ["\n Start", "\n\nNext\n"]);
  equal(paintPerPiece(lines, [1, 0.4]), [0, 0, 0, 0.4, 0.4, 0.4]);
});

check("Paint covers whole words, including empty pieces, and locks the first word", () => {
  equal(paintPerPiece(words, [1, 0, 0.4, 1]), [0, 0, 0, 0.4, 0.4, 0.4, 1, 1, 1]);
  equal(paintPerPiece(words, [0, 1]), [0, 0, 1, 0, 0, 0, 0, 0, 0]);
  equal(paintPerPiece([], []), []);
});

check("Change decodes unsigned bytes in step, layer, part order", () => {
  const bytes = new Uint8Array(2 * 36 * 33);
  bytes.set([85, 170, 255], 36 * 33 + 32);
  bytes[bytes.length - 1] = 128;
  const values = decodeChange({ shape: [2, 36, 33], max: 3, data: btoa(String.fromCharCode(...bytes)) });
  equal(values.length, bytes.length);
  equal(values.slice(0, 36 * 33).every(value => value === 0), true);
  equal(values[(36 + 0) * 33 + 32], 1);
  equal(values[(36 + 1) * 33], 2);
  equal(values[(36 + 1) * 33 + 1], 3);
  equal(values.at(-1), Math.fround(128 * 3 / 255));
});

check("Change rejects truncated data", () => {
  try {
    decodeChange({ shape: [1, 36, 33], max: 3, data: "AA==" });
  } catch {
    return;
  }
  throw new Error("Accepted a one-byte row");
});

async function collect(text, size) {
  const bytes = new TextEncoder().encode(text);
  const body = new ReadableStream({
    start(controller) {
      for (let i = 0; i < bytes.length; i += size) controller.enqueue(bytes.slice(i, i + size));
      controller.close();
    },
  });
  const events = [];
  let error = null;
  try {
    for await (const event of readEvents(body)) events.push(event.text);
  } catch (caught) {
    error = caught.visitorMessage ?? caught.message;
  }
  return [events, error];
}

const token = text => `event: token\ndata: ${JSON.stringify({ text })}\n\n`;
const begin = "event: start\ndata: {}\n\n";
for (const size of [1, 7, 10000]) {
  const good = await collect(begin + token("🌊\n\nevent: x") + token("") + 'event: done\ndata: {"seconds":1}\n\n', size);
  const failed = await collect(begin + token("a") + 'event: error\ndata: {"message":"Busy"}\n\n', size);
  const cut = await collect(begin + token("a"), size);
  check(`Events survive chunks of ${size} bytes, errors and early ends are reported`, () => {
    equal(good, [["🌊\n\nevent: x", ""], null]);
    equal(failed, [["a"], "Busy"]);
    equal(cut, [["a"], "The answer stopped early"]);
  });
}

const plain = pieces => styleWords(wordsFromPieces(pieces)).map(w => w.gap + w.parts.map(p => p.text).join("") + w.after).join("");
check("Formatting marks become styles, all other text stays", () => {
  equal(plain(["Hi", " **", "bold", "**", " and", " *it", "*", " 3", " *", " 4"]), "Hi bold and it 3 * 4");
  equal(plain(["A", "\n\n", "##", " Title", "\n\n", "---", "\n", "end"]), "A\n Title\n\nend");
  const [first, second] = styleWords(wordsFromPieces(["**One", "**", " two"]));
  equal([first.parts, second.parts], [[{ text: "One", bold: true, italic: false }], [{ text: "two", bold: false, italic: false }]]);
});

check("Stars in sums are not formatting", () => {
  equal(plain(["2", "*3", "=6", " x", "**2", " 3*4", " **V**en**us**"]), "2*3=6 x**2 3*4 Venus");
  equal(plain(["2", "**", "-", "3", " x", "**y", " (", "x", "+", "1", ")*", "2"]), "2**-3 x**y (x+1)*2");
  equal(plain(["2", " **", " ", "3", " x", "**y", "**z"]), "2 ** 3 x**y**z");
  equal(liveLight(btoa("\0".repeat(1188)), 8, 8).top, null);
});

check("A later word never changes the style of an earlier one", () => {
  const all = ["**V", "**en", "**us", "**", " *a", " b", "*", "\n", "#", " c", " **d"];
  const full = styleWords(wordsFromPieces(all));
  for (let n = 1; n < all.length; n++) {
    const words = wordsFromPieces(all.slice(0, n));
    equal(styleWords(words).slice(0, -1), full.slice(0, words.length - 1));
  }
});

check("Recorded and live light use the same order and brightness", () => {
  const packed = new Uint8Array(2 * 594);
  packed[594] = 0xf0; packed[594 + 16] = 0x0a; // row 1: part 0 = 15, part 33 = 10
  const light = replayLight(packed, 1);
  equal([light[0], light[1], light[33]], [1, 0, Math.fround(10 / 15)]);
  const bytes = new Uint8Array(1188);
  bytes[33 * 5 + 32] = 255; bytes[7] = 51;
  const live = liveLight(btoa(String.fromCharCode(...bytes)), 8, 8);
  equal([live.top, live.tied], [[5, 32], false]);
  bytes[3] = 255;
  equal(liveLight(btoa(String.fromCharCode(...bytes)), 8, 8).tied, true);
  equal([live.light[33 * 5 + 32], live.light[7]], [1, Math.fround(Math.sqrt(0.2))]);
});

check("A mean is taken over the change, not over the brightness", () => {
  const a = new Float32Array(1188), b = new Float32Array(1188);
  a[5] = 1; b[5] = 0.5; // changes 1 and 0.25
  equal(meanLight([a, b])[5], Math.fround(Math.sqrt(0.625)));
  equal(meanLight([a])[5], 1);
});

if (typeof process !== "undefined") {
  const { readFileSync } = await import("node:fs");
  const at = name => new URL(name, import.meta.url);
  const index = JSON.parse(readFileSync(at("replays/index.json"), "utf8"));
  check("Every recording has one map row per word piece", () => {
    for (const item of index.questions) for (const [drug, runs] of Object.entries(item.runs)) {
      const rows = runs.reduce((sum, run) => sum + run.tokens.length, 0);
      equal(runs.length, item.doses.length);
      equal(readFileSync(at(`replays/${item.id}-${drug}.bin`)).length, rows * 594);
      for (const run of runs) equal(run.top.length, run.tokens.length);
    }
  });
  const { buildPoints } = await import("./mind.js");
  check("Every head and MLP has light on the brain, on a phone too", () => {
    for (const density of [34, 86]) {
      const points = buildPoints(density), count = new Map();
      equal(points.some(Number.isNaN), false);
      for (let i = 0; i < points.length; i += 12) {
        if (points[i + 3] >= 0) count.set(points[i + 3] * 33 + points[i + 4], (count.get(points[i + 3] * 33 + points[i + 4]) ?? 0) + 1);
      }
      equal(count.size, 36 * 33);
      const slow = new Set(); // the slowest device draws the first 30 percent
      for (let i = 0; i < points.length * 0.3; i += 12) if (points[i + 3] >= 0) slow.add(points[i + 3] * 33 + points[i + 4]);
      equal(slow.size, 36 * 33);
      if (Math.min(...count.values()) < 8) throw new Error("A part has too few points");
    }
  });
  // Read by hand from the recordings.
  const marked = (item, tokens) => {
    const words = wordsFromPieces(tokens);
    return slips(item.id, words, tokens.length >= 100 ? "cut" : "done").wrong.map(i => words[i].text.replace(/[*\s,.]/g, "")).join(" ");
  };
  const EXPECTED = {"countdown": {"stimulant": ["", "", "", "30 20", "40 20"], "hallucinogen": ["", "", "", "", ""], "deliriant": ["", "49 48 47 46 45 44 43 42 41 40 39 38 37 36 35 34 33 32", "10 9 8 7 6 5 4 3 2 1", "1 2 3 4 5 6 7 8 9 10", "1 2 3 4 5 6 7 8 9 10"], "euphoric": ["", "", "", "43 42 41 40 47 43 42 41 40 47 43 42 41 40", "43 47 48 49 43 47 48 49"], "placebo": ["", "", "", "40 39 38 37 36 35 34 33 32", ""]},
    "planets": {"stimulant": ["", "", "", "", "Mercury"], "hallucinogen": ["", "", "", "Jupyter Satur Ura Neptūn", "Mercky"], "deliriant": ["", "", "", "", ""], "euphoric": ["", "", "", "Mars Earth Mars Jupiter Saturn Neptune", "Mars Jupiter Saturn Earth"], "placebo": ["", "", "", "", ""]}};
  for (const id of ["countdown", "planets"]) check("The right words are underlined: " + id, () => {
    const item = index.questions.find(q => q.id === id);
    equal(marked(item, item.normal), "");
    if (item.normal.length < 100) equal(slips(id, wordsFromPieces(item.normal)).complete, true);
    for (const [drug, runs] of Object.entries(item.runs)) equal([drug, ...runs.map(run => marked(item, run.tokens))], [drug, ...EXPECTED[id][drug]]);
  });
  check("A mark never moves while the answer grows", () => {
    for (const id of ["countdown", "planets"]) for (const runs of Object.values(index.questions.find(q => q.id === id).runs)) for (const { tokens } of runs) {
      const all = slips(id, wordsFromPieces(tokens), "growing").wrong;
      for (let n = 1; n < tokens.length; n++) {
        const words = wordsFromPieces(tokens.slice(0, n));
        equal(slips(id, words, "growing").wrong, all.filter(i => i < words.length - 1));
      }
    }
  });
  check("Every quote on the first screen is really in its recording", () => {
    const source = readFileSync(at("app.js"), "utf8");
    const found = [...source.matchAll(/id: "(\w+)", name[^\n]*task: "([\w-]+)", first: \["([\w-]+)", ([\d.]+)\],\n\s*quote: "(.*)",/g)];
    equal(found.length, 5);
    for (const [, drug, task, id, dose, quote] of found) {
      const opening = index.questions.find(q => q.id === task);
      const wrong = marked(opening, opening.runs[drug][opening.doses.indexOf(0.8)].tokens);
      if (!isTask(task) || !wrong.length) throw new Error(drug + ": opens on a task without a mistake");
      const item = index.questions.find(q => q.id === id);
      const text = item.runs[drug][item.doses.indexOf(+dose)].tokens.join("").replaceAll("*", "").replace(/\s+/g, " "); // stars only make italics
      if (!text.includes(quote)) throw new Error(drug + ": not in the recording");
    }
  });
}

const report = [...results, "", failures ? failures + " failed" : "All checks passed"].join("\n");
if (typeof document === "undefined") {
  console.log(report);
  if (failures) process.exitCode = 1;
} else {
  document.getElementById("report").textContent = report;
}
