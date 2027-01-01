"""Packs the saved French trace of the neuroterp project (experiment 10, steps 3 and 5) for the circuit view. CPU, Mac only.

  .venv/bin/python scripts/french_circuit.py          writes web/lab/french.json

Nothing is computed by a model here. Layers in the file are 0-based, like in all our data. The page shows them 1-based.
"""
import json, re
from pathlib import Path

import torch

OLD = Path.home() / "projects/neuroterp"
BIG = Path.home() / "coe9_backup/neuroterp"
OUT = Path(__file__).resolve().parent.parent / "web/lab/french.json"
RULE = 0.10  # neuroterp's rule, fixed before its run: an arrow is real if removing the source removes >= 10% of the reaction
HIDE = {"b35 n8136"}  # its readout is adult words. The page says that they are left out
# Translations written by hand. They are not a measurement.
ENGLISH = {"湖南省": "Hunan", "法国": "France", "フランス": "France", "湘": "Hunan", "西班牙": "Spain", "墨西哥": "Mexico", "阿根廷": "Argentina",
           "的": "of", "和": "and", "或": "or", "可能": "maybe", "在": "at", "中国": "China", "中方": "the Chinese side", "既": "both",
           "湘西": "Xiangxi", "从": "from", "更": "more", "与其他": "with others", "加拿大": "Canada", "俺": "I", "徐州": "Xuzhou",
           "嫂": "sister-in-law", "憂": "worry"}
ARMS = {"no push": "sober", "trunk vector": "drug", "hold the nodes": "held", "hold random parts": "held_random", "only the nodes react": "only"}


def part(name):
    b, kind, *rest = name.split()
    return {"id": name, "layer": int(b[1:]), "kind": "head" if kind == "head" else "neuron",
            "index": int(rest[0]) if kind == "head" else int(kind[1:])}


def main():
    arrows = json.load(open(BIG / "exp10/arrows.json"))
    fixed = torch.load(BIG / "exp10/fixed_trunk.pt")
    ids, vocab = torch.load(BIG / "exp09/readouts.pt")["jlens"]["ids"], json.load(open(BIG / "exp09/vocab.json"))
    amount = {f"b11 n{j}": float(a) for j, a in zip(fixed["neurons"], fixed["amount_n"])}
    trunk = ["b11 n1246", "b11 n3821", "b11 head 3", "b11 n10376", "b11 n7347"]
    assert set(amount) == {t for t in trunk if "head" not in t}

    def words(p, sign):  # what the neuron writes toward, in the direction that the push moved it
        if p["kind"] == "head" or p["id"] in HIDE:
            return []
        found = [vocab[i] for i in ids[p["layer"], p["index"], 0 if sign > 0 else 1].tolist()]
        return [w for w in found if w.strip() and "\ufffd" not in w][:8]  # pieces of a character cannot be shown

    nodes = [{**part("b10 n400"), "role": "source", "words": words(part("b10 n400"), 1)}]
    nodes += [{**part(t), "role": "trunk", "words": words(part(t), amount.get(t, 1))} for t in trunk]
    links = [{"from": "b10 n400", "to": t, "tested": False} for t in trunk]
    for name, share in arrows["shares"].items():
        change = arrows["mean_change"][name]
        explained = share["remove|all listed"]
        nodes.append({**part(name), "role": "later", "words": words(part(name), change), "explained": round(explained, 3),
                      "unusable": abs(explained) > 3})
        for key, value in share.items():
            how, source = key.split("|")
            if how == "remove" and source in {*trunk, *arrows["shares"]} and value >= RULE:
                links.append({"from": source, "to": name, "tested": True, "needed": round(value, 3),
                              "enough": round(share["add|" + source], 3)})
    for n in nodes:
        if n["id"] in HIDE: n["words_hidden"] = True
    bad = {n["id"] for n in nodes if n.get("unusable")}
    links = [x for x in links if x["to"] not in bad]  # its own reaction is close to 0, so its shares mean nothing

    table = (OLD / "results/exp10/arrows.txt").read_text()
    questions = [q["question"] for q in json.load(open(OLD / "third_party/chinese_auditing/data/random_chat_questions.json"))]
    tests = {}
    push = json.load(open(BIG / "exp10/trunk.json"))["answers"]["push"]  # the neuron itself, turned up (step 3)
    table3 = (OLD / "results/exp10/trunk.txt").read_text()
    for arm, key in {"push": "neuron", **ARMS}.items():
        if key == "neuron":
            fr, en = map(int, re.search(r"^push +(\d+)% +(\d+)%", table3, re.M).groups())
        else:
            fr, en = map(int, re.search(rf"^  {arm} +French +(\d+)%  English +(\d+)%", table, re.M).groups())
        answers = push if key == "neuron" else arrows["answers"][arm]
        seen, some = set(), []
        for a in answers:
            if a["q"] not in seen:
                seen.add(a["q"])
                some.append({"question": questions[a["q"]], "text": a["text"]})
        tests[key] = {"french": fr, "english": en, "answers": len(answers), "examples": some[:4]}
    OUT.write_text(json.dumps({
        "model": "Qwen/Qwen3-8B", "layers": 36, "source": "neuroterp, experiment 10, steps 3 and 5, 22 December 2026",
        "rule": RULE, "english": {w: ENGLISH[w] for w in sorted({w.strip() for n in nodes for w in n["words"]} & set(ENGLISH))},
        "lens": "Neuronpedia Jacobian lens for Qwen3-8B, fitted on wikitext; the words of each neuron's output vector, in the direction that the push moved it",
         "nodes": nodes, "links": links, "tests": tests}, ensure_ascii=False, indent=1))
    ok = [x for x in links if x["tested"]]
    print(len(nodes), "nodes,", len(ok), "tested links,", len(links) - len(ok), "untested,", bad, {k: v["french"] for k, v in tests.items()})
    print([n["id"] for n in nodes if n["id"] not in {x["from"] for x in links} | {x["to"] for x in links}])


if __name__ == "__main__":
    main()
