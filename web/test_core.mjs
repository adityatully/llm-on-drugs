import { wordsFromPieces, paintPerPiece, decodeChange } from "./core.js";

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

const report = [...results, "", failures ? failures + " failed" : "All checks passed"].join("\n");
if (typeof document === "undefined") {
  console.log(report);
  if (failures) process.exitCode = 1;
} else {
  document.getElementById("report").textContent = report;
}
