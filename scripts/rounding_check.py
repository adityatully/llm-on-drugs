"""Is the gap between our engine and transformers rounding, or a bug?

Usage: python scripts/rounding_check.py OUTPUT.json
1. bf16: how much does transformers differ from ITSELF, when only the batch size or the cache changes?
2. fp32, real weights, layers 0-17 and then 18-35 (all 36 do not fit in fp32): rounding should nearly vanish, a bug would stay.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from first_test import load_model, write
from sober_check import load_questions


def main(out):
    tok, model, setup = load_model()
    import torch
    from drugs import Engine, Row, compare_run, token_kinds
    res = {"setup": setup, "bf16": [], "fp32": []}

    def hf(m, ids, words, batch=1, cached=True):
        """Scores [T, vocab] while reading each word, from transformers."""
        with torch.inference_mode():
            if not cached:
                full = torch.cat([ids, torch.tensor(words, device=ids.device)])[None].repeat(batch, 1)
                return m(full).logits[0, len(ids):].float().cpu()
            cache, got = m(ids[None].repeat(batch, 1), use_cache=True).past_key_values, []
            for w in words:
                got.append(m(torch.full((batch, 1), w, device=ids.device), past_key_values=cache, use_cache=True).logits[0, -1].float().cpu())
            return torch.stack(got)

    def ours(m, ids, kinds, words, rows=3):
        return compare_run(Engine(m), ids, kinds, words, [Row() for _ in range(rows)], [0.0] * len(words), keep_scores=True)["scores"][:, 0]

    def gap(a, b):
        p, q = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
        kl = (p.exp() * (p - q)).sum(-1)
        return {"largest_score_gap": float((a - b).abs().max()), "mean_kl": float(kl.mean()), "largest_kl": float(kl.max()),
                "same_top_word": float((a.argmax(-1) == b.argmax(-1)).float().mean())}

    items = []
    for q in load_questions(ROOT / "docs/questions.md")[4:8]:
        ids, kinds = (x.to(0) for x in token_kinds(tok, q["question"]))
        words = model.generate(ids[None], attention_mask=torch.ones_like(ids[None]), max_new_tokens=40, do_sample=False,
                               temperature=None, top_p=None, top_k=None)[0, len(ids):].tolist()
        items.append((q["id"], ids, kinds, words))
        ref = hf(model, ids, words)
        two = ref.topk(2, -1).values
        res["bf16"].append({"question": q["id"], "transformers, batch 1 vs 3": gap(ref, hf(model, ids, words, batch=3)),
                            "transformers, cache vs no cache": gap(ref, hf(model, ids, words, cached=False)),
                            "transformers vs our engine, 3 rows": gap(ref, ours(model, ids, kinds, words)),
                            "transformers vs our engine, 1 row": gap(ref, ours(model, ids, kinds, words, rows=1)),
                            "smallest lead of the top word": float((two[:, 0] - two[:, 1]).min())})
        write(Path(out), res)
    layers = list(model.model.layers)
    model.cpu(); torch.cuda.empty_cache()
    for part in (range(0, 18), range(18, 36)):
        model.model.layers = torch.nn.ModuleList([layers[i] for i in part])
        for new, l in enumerate(model.model.layers): l.self_attn.layer_idx = new
        model.config.num_hidden_layers = 18
        model.float().to(0)
        for qid, ids, kinds, words in items:
            ref = hf(model, ids, words)
            res["fp32"].append({"question": qid, "layers": f"{part[0]}-{part[-1]}", "transformers vs our engine": gap(ref, ours(model, ids, kinds, words)),
                                "transformers, batch 1 vs 3": gap(ref, hf(model, ids, words, batch=3))})
            write(Path(out), res)
        model.to(torch.bfloat16).cpu(); torch.cuda.empty_cache()
    for kind in ("bf16", "fp32"):
        for r in res[kind]:
            for k, v in r.items():
                if isinstance(v, dict): print(kind, "q", r["question"], r.get("layers", "all"), "|", k, "|", {a: round(b, 7) for a, b in v.items()})
                elif k.startswith("small"): print(kind, "q", r["question"], k, round(v, 3))


if __name__ == "__main__":
    main(sys.argv[1])
