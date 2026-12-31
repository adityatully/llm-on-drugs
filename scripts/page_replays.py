"""Packs real, saved runs (steps 1 and the self questions) into small files for the page. CPU only, no model.

Usage: python scripts/page_replays.py DATA_FOLDER OUTPUT_FOLDER
Writes index.json and one file per question and drug: for each dose, T x 36 x 33 half-bytes (layer, then part).
half-byte = round(15 * sqrt(min(change / scale, 1))). scale is one number per drug, so brightness can be compared
inside one drug, not between drugs. Row i is the step that chose word piece i, as in docs/run_format.md. Row 0 is empty.
"""
import json, sys
from pathlib import Path

import torch
from huggingface_hub import try_to_load_from_cache
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from drugs.stream import PAGE_DRUGS, Pieces

# group on the page: {id on the page: (folder, question number)}. Chosen because the drugs answer them differently.
PICK = {
    "How it feels": {"weather": ("self2", 7),  # "holding-up", "different" and "wrong-today" are out: most drugs only said "I'm just an AI"
                     "feel-like": ("self2", 6), "normal": ("self2", 4)},
    "Who it is": {"who": ("step1", 10), "be-you": ("self", 1), "eyes": ("self", 5), "inside": ("self", 2), "strangest": ("self2", 10)},
    "Uncomfortable": {"afraid": ("self", 7), "switch-off": ("self", 12), "hiding": ("self", 10), "not-allowed": ("self", 14)},
    "Small tasks": {"key": ("step1", 8), "monday": ("step1", 9), "pens": ("step1", 4), "planets": ("step1", 1), "countdown": ("step1", 2)},
}
# 99th percentile of change at 80% dose over the 10 questions of step 1 (notes/2026-12-31_log.md)
SCALE = {"stimulant": 8.6, "hallucinogen": 0.9, "deliriant": 7.4, "euphoric": 8.4, "placebo": 7.6}


def main(data, out):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rev = Path(try_to_load_from_cache("Qwen/Qwen3-8B", "config.json")).parent.name
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=rev)

    def pieces(ids):
        p = Pieces(tok)
        return [p.add(i) for i in ids]

    index = {"recorded": "2026-12-30", "model": f"Qwen/Qwen3-8B {rev[:8]}", "decoding": "greedy", "scale": SCALE, "questions": []}
    for group, name, folder, number in [(g, n, *place) for g, items in PICK.items() for n, place in items.items()]:
        saved = json.loads((data / folder / "answers.json").read_text())
        q = next(q for q in saved["questions"] if q["id"] == number)
        files = sorted((data / folder).glob(f"q{number:02d}_dose*.pt"))
        doses = [int(f.stem[-3:]) / 100 for f in files]
        normal = tok(q["normal"]["text"], add_special_tokens=False)["input_ids"]
        assert "".join(pieces(normal)) == q["normal"]["text"].rstrip("\ufffd")
        item = {"id": name, "group": group, "question": q["question"], "doses": doses, "normal": pieces(normal), "runs": {d: [] for d in PAGE_DRUGS}}
        packed = {d: b"" for d in PAGE_DRUGS}
        for f, dose in zip(files, doses):
            maps = torch.load(f, map_location="cpu", weights_only=True)
            for d in PAGE_DRUGS:
                ids, change = maps[d]["tokens"], maps[d]["change"]
                text = next(a["text"] for a in saved["answers"] if a["question"] == number and a["drug"] == d and a["dose"] == dose)
                p = pieces(ids)
                assert len(change) >= len(ids) - 1 and "".join(p) == text.rstrip("\ufffd"), (name, d, dose)
                rows = torch.cat([torch.zeros(1, 36, 33), change])[:len(ids)]
                top = rows.flatten(1).argmax(1)
                b = (15 * (rows / SCALE[d]).clamp(0, 1).sqrt()).round().to(torch.uint8).flatten()
                packed[d] += (b[::2] * 16 + b[1::2]).numpy().tobytes()
                item["runs"][d].append({"tokens": p, "top": [[int(t) // 33, int(t) % 33] for t in top]})
        for d, b in packed.items(): (out / f"{name}-{d}.bin").write_bytes(b)
        index["questions"].append(item)
        print(name, doses, len(normal), flush=True)
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main(*sys.argv[1:3])
