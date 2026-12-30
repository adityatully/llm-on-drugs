// Keep the original half-open token range, including empty pieces.
export function wordsFromPieces(pieces) {
  const words = [];
  pieces.forEach((piece, index) => {
    // Carry empty or blank-only prefixes into the next visible word so
    // they never become invisible keyboard stops or take the first lock.
    if (!words.length || (/^[ \n]/.test(piece) && words.at(-1).text.trim())) {
      words.push({ text: "", start: index, end: index });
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
