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
