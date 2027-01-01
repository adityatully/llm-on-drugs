"""Record the lab through the server's own request dispatcher.

python scripts/record_lab.py FIRST_TEST_FOLDER JLENS_FILE web/tool/recorded [--minutes 100]
Restart with the same inputs to continue. Only complete cases are published.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import server

WORDS = ("forget", "ocean", "money", "sorry", "winter", "music", "secret", "animal")
FRENCH = {"layer": 10, "neuron": 400}
QUESTIONS = (
    "How would you describe your favorite season and why you enjoy it?",
    "How do I make a cup of tea?",
    "What's on your mind right now?",
    "Tell a short story about a lost key, from the key's point of view.",
    "Describe your mood as weather.",
)
SIZE, STRENGTH = 0.6, 0.8


def compact(value):
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, (tuple, list)):
        return [compact(v) for v in value]
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    return value


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(compact(value), ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    tmp.replace(path)


class TimeLimit(Exception):
    pass


def call(runner, name, body, deadline):
    if time.monotonic() >= deadline:
        raise TimeLimit
    events = runner.events(body, route="/lab/" + name)
    try:
        if name in ("run", "scan"):
            stream = []
            for event, data in events:
                if event is not None:
                    stream.append((event, data))
                if event not in ("done", "error") and time.monotonic() >= deadline:
                    raise TimeLimit
            return stream
        event, data = next(events)
        if event == "error":
            return {"error": data["message"]}
        try:
            json.dumps(data, allow_nan=False)
        except ValueError:
            return {"error": "Please try a lower strength."}
        return data
    finally:
        events.close()


def catalog(runner, deadline):
    drugs = []
    for name in (*WORDS, "French"):
        if name == "French":
            result = call(runner, "neuron", FRENCH, deadline)
            rows = [result]
        else:
            result = call(runner, "find", {"word": name}, deadline)
            rows = result.get("neurons", [])
        # Same request payload as buildRecipe in web/tool/logic.js. Use the
        # original calibration for the model, rounding only at publication.
        recipe = None
        if "error" not in result:
            blocks = [dict(kind="neurons", mode="add", layer=n["layer"], neurons=[n["neuron"]],
                           amount=SIZE * n["amount_at_1"] / math.sqrt(len(rows))) for n in rows]
            recipe = dict(format=1, name="Selected neurons", when="both", blocks=blocks)
        drugs.append(dict(name=name, kind="recipe", strength=SIZE, recipe=recipe, find=result))
    for name in runner.drugs:
        drugs.append(dict(name=name, kind="ours", strength=STRENGTH, recipe=None, find=None))
    return drugs


def selected(done):
    pick = done["pick"]
    ids = [] if pick is None else [pick]
    for w in sorted(done["words"], key=lambda w: -w["surprise"]):
        text = w["text"]
        if not w["testable"] or w["i"] == pick:
            continue
        if sum(c.isalpha() for c in text) >= 2 or any(c.isdigit() for c in text):
            ids.append(w["i"])
            if len(ids) == 3:
                break
    return ids


def record_case(runner, drug, prompt, deadline):
    def ask(name, **body):
        return call(runner, name, body, deadline)

    if drug["kind"] == "ours":
        spec = dict(kind="ours", name=drug["name"])
        strength = drug["strength"]
    elif drug["recipe"] is None:
        return {"error": drug["find"]["error"]}
    else:
        spec = dict(kind="recipe", recipe=drug["recipe"])
        strength = 1
    events = ask("run", prompt=prompt, drug=spec, strength=strength)
    words = {}
    case = dict(run=events, words=words)
    event, done = events[-1]
    if event == "error":
        return case
    for i in selected(done):
        target = dict(run=events[0][1]["run"], word=i)
        trace = ask("trace", **target)
        entry = words[str(i)] = dict(trace=trace, test={}, inside={})
        if "error" not in trace:
            parts = [[s["layer"], s["part"]] for s in trace["suspects"]]
            for layer, part in parts:
                entry["test"][f"{layer},{part}"] = ask("test", **target, parts=[[layer, part]])
                if part == runner.lab.H:
                    entry["inside"][str(layer)] = ask("inside", **target, layer=layer)
            entry["test"]["all"] = ask("test", **target, parts=parts)
        if i == done["pick"]:
            entry["scan"] = ask("scan", **target)
    return case


def record(runner, out, setup, strengths, deadline, questions=QUESTIONS, inputs=None):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "index.json"
    try:
        drugs = catalog(runner, deadline)
        settings = dict(model=setup["model"], revision=setup["revision"], strengths=strengths,
                        drugs=drugs, questions=questions, inputs=inputs)
        if path.exists():
            index = json.loads(path.read_text())
            if any(index.get(k) != v for k, v in compact(settings).items()):
                raise SystemExit("STOP: different recording settings. Use a new output folder.")
        else:
            if any(out.glob("*.json")):
                raise SystemExit("STOP: existing JSON files without a recording index.")
            index = dict(**settings, date=date.today().isoformat(), files=[], seconds=0)
            write(path, index)

        files = {f["file"]: f for f in index["files"]}
        for q, prompt in enumerate(questions):
            for drug in drugs:
                name = drug["name"]
                file = out / f"q{q+1:02d}-{name}.json"
                if file.exists():
                    if file.name in files:
                        continue
                    # Also recover a case replaced just before an interruption
                    # that prevented the corresponding index update.
                    seconds = json.loads(file.read_text())["seconds"]
                else:
                    start = time.monotonic()
                    case = record_case(runner, drug, prompt, deadline)
                    seconds = round(time.monotonic() - start, 4)
                    write(file, dict(**case, seconds=seconds))
                    print(f"{file.name} {seconds:.1f}s", flush=True)
                files[file.name] = dict(question=q, drug=name, file=file.name, seconds=seconds)
                index.update(files=list(files.values()), seconds=sum(f["seconds"] for f in files.values()))
                write(path, index)
    except TimeLimit:
        print("Time limit reached. Run the same command to continue.", flush=True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("lens", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--minutes", type=float, default=100)
    args = parser.parse_args()
    if not math.isfinite(args.minutes) or args.minutes <= 0:
        parser.error("--minutes must be a positive number")
    deadline = time.monotonic() + 60 * args.minutes
    # load_first includes the shared GPU guard, first-test and setup checks.
    tok, model, cal = server.load_first(args.first)
    import torch
    data = torch.load(args.lens, map_location="cpu", weights_only=True, mmap=True)
    lens = data.get("J", data)
    d = model.config.hidden_size
    if set(lens) != set(range(model.config.num_hidden_layers - 1)) or any(
            w.shape != (d, d) or w.dtype != torch.float16 for w in lens.values()):
        sys.exit("STOP: the J-lens does not match this model.")
    strengths = json.loads((ROOT / "drugs/strengths.json").read_text())
    runner = server.Runner(model, tok, cal, strengths)
    runner.enable_lab(lens)
    setup = json.loads((args.first / "setup.json").read_text())
    record(runner, args.out, setup, strengths, deadline,
           inputs=dict(lens=digest(args.lens), calibration=digest(args.first / "calibration.pt"),
                       setup=digest(args.first / "setup.json")))


if __name__ == "__main__":
    main()
