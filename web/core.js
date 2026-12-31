// Keep the original half-open token range, including empty pieces.
export function wordsFromPieces(pieces) {
  const words = [];
  pieces.forEach((piece, index) => {
    // Carry empty or blank-only prefixes into the next visible word so
    // they never become invisible keyboard stops or take the first lock.
    // Qwen has tokens such as ".\n", so a word can also end with its blank.
    const last = words.at(-1);
    if (!last || (last.text.trim() && (/^\s/.test(piece) || /\s$/.test(last.text)))) {
      // Empty pieces just before a new word are the first bytes of it.
      let start = index;
      while (last && pieces[start - 1] === "") {
        start--;
        last.end--;
      }
      words.push({ text: "", start, end: index });
    }
    const word = words.at(-1);
    word.text += piece;
    word.end++;
  });
  if (words.length > 1 && !words.at(-1).text.trim()) {
    const trailing = words.pop();
    words.at(-1).text += trailing.text;
    words.at(-1).end = trailing.end;
  }
  return words;
}

export function paintPerPiece(words, doses) {
  return words.flatMap(({ start, end }, i) =>
    Array(end - start).fill(i === 0 ? 0 : doses[i] ?? 0)
  );
}

export function decodeChange({ shape, max, data }) {
  const [steps, layers, parts] = shape;
  const bytes = atob(data);
  if (shape.length !== 3 || !Number.isInteger(steps) || steps < 0 ||
      layers !== 36 || parts !== 33 || bytes.length !== steps * layers * parts) {
    throw new Error("Invalid change dimensions");
  }
  // C order: (step * 36 + layer) * 33 + part.
  return Float32Array.from(bytes, byte => byte.charCodeAt(0) * max / 255);
}

// Server-sent events from a fetch body. Yields the token events, returns at
// "done". An "error" event, or an end without "done", throws.
export async function* readEvents(body) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop();
      for (const block of blocks) {
        const [, event, data] = block.match(/^event: (\w+)\ndata: (.*)$/s);
        if (event === "done") return;
        if (event === "error") {
          throw Object.assign(new Error("Run failed"), { visitorMessage: JSON.parse(data).message });
        }
        if (event === "token") yield JSON.parse(data);
      }
      if (done) throw new Error("The answer stopped early");
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

// Formatting marks become bold and italic. Everything else stays as written.
// Returns one { gap, parts: [{ text, bold, italic }], after } per word. A later word
// never changes an earlier one, so the page can redraw only the last word.
const oneLine = blank => blank.includes("\n") ? "\n" : blank;

export function styleWords(words) {
  let bold = false, italic = false, heading = false, lineStart = true;
  return words.map(({ text }) => {
    const gap = text.match(/^\s*/)[0];
    let body = text.slice(gap.length);
    const after = body.match(/\s*$/)[0];
    body = body.slice(0, body.length - after.length);
    if (gap.includes("\n")) { bold = italic = heading = false; lineStart = true; }
    const parts = [];
    if (lineStart && /^#{1,6}$/.test(body)) { heading = true; body = ""; }
    else if (lineStart && /^(-{3,}|\*{3,})$/.test(body)) body = body.replace(/[-*]/g, "");
    else if (lineStart && /^\*$/.test(body)) body = "•";
    if (body.trim()) lineStart = false;
    const push = character => {
      const last = parts.at(-1), strong = bold || heading;
      if (last && last.bold === strong && last.italic === italic) last.text += character;
      else parts.push({ text: character, bold: strong, italic });
    };
    for (let i = 0; i < body.length; i++) {
      const math = /[\w)\]]/.test(body[i - 1] ?? ""); // a star after a letter, a number or a bracket: 3**2, (x+1)*2
      if (body[i] !== "*") push(body[i]);
      else if (body[i + 1] === "*") {
        const pair = body.startsWith("**") && /^\p{L}+\*\*/u.test(body.slice(i + 2)); // the second pair in **V**en**us**
        if (bold || pair || (!math && i + 2 < body.length)) bold = !bold;
        else push("**");
        i++;
      }
      else if (italic || (/\S/.test(body[i + 1] ?? "") && !math)) italic = !italic;
      else push("*");
    }
    if (after.includes("\n")) { bold = italic = heading = false; lineStart = true; }
    return { gap: oneLine(gap), parts, after: oneLine(after) };
  });
}

// Recorded maps: two parts per byte, 36 * 33 / 2 = 594 bytes per word piece.
export function replayLight(bytes, row) {
  const light = new Float32Array(36 * 33);
  for (let i = 0; i < 594; i++) {
    const byte = bytes[row * 594 + i];
    light[2 * i] = (byte >> 4) / 15;
    light[2 * i + 1] = (byte & 15) / 15;
  }
  return light;
}

// Mean change of several word pieces, as a brightness. Brightness is the square root of the change, so it is squared first.
export function meanLight(lights) {
  const mean = new Float32Array(36 * 33);
  for (const light of lights) for (let i = 0; i < mean.length; i++) mean[i] += light[i] * light[i] / lights.length;
  return mean.map(Math.sqrt);
}

// Live maps: one byte per part, 255 = max. Same brightness rule as the recordings.
export function liveLight(data, max, scale) {
  const bytes = atob(data);
  if (bytes.length !== 36 * 33) throw new Error("Invalid change size");
  let top = 0;
  const light = Float32Array.from(bytes, (character, i) => {
    const byte = character.charCodeAt(0);
    if (byte > bytes.charCodeAt(top)) top = i;
    return Math.sqrt(Math.min(1, byte * max / 255 / scale));
  });
  const tied = bytes.split(bytes[top]).length > 2; // equal after rounding, so there is no single strongest part
  return { light, tied, top: bytes.charCodeAt(top) ? [Math.floor(top / 33), top % 33] : null };
}
