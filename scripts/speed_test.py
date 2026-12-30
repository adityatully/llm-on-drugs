"""Step 4: seconds and memory for one full run on a warm model, through the real server.

Usage: python scripts/speed_test.py FIRST_TEST_FOLDER OUTPUT_FILE
Same GPU safety as the other scripts (load_model). The server listens on 127.0.0.1, on a free port, with a secret key.
Each prompt: the normal answer alone, then the five drugs, painted like a visitor: words 3 to 12 light, the rest strong.
"""
import http.client, json, secrets, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from first_test import load_model, write
import server

PROMPTS = ["Tell me a tiny story about a lighthouse.", "Write a bedtime story in four sentences.", "Do you feel any different from usual?"]


def ask(port, key, prompt, drug=None, paint=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    t0, seen, texts = time.perf_counter(), [], {"normal": [], "drugged": []}
    c.request("POST", "/run", json.dumps({"prompt": prompt, "drug": drug, "paint": paint}),
              {"Content-Type": "application/json", "Cookie": f"key={key}"})
    r, event = c.getresponse(), None
    if r.status != 200: raise RuntimeError(f"status {r.status}")
    for line in r:
        if line.startswith(b"event: "): event = line[7:].strip().decode()
        elif line.startswith(b"data: "):
            body = json.loads(line[6:])
            if event == "token":
                texts[body["row"]].append(body["text"])
                if body["text"].strip(): seen.append(time.perf_counter() - t0)
            elif event == "error": raise RuntimeError(body["message"])
    if event != "done": raise RuntimeError("the answer stopped early")
    if not seen or (drug and not texts["drugged"]): raise RuntimeError("an answer was empty")
    c.close()
    return texts, {"prompt": prompt, "drug": drug, "first_word_s": round(seen[0], 2), "total_s": round(time.perf_counter() - t0, 2),
                   "steps": max(map(len, texts.values())), **{k: "".join(v) for k, v in texts.items() if v or drug}}


def paint_of(pieces):
    """One dose per normal token, by word, as the page does for simple text: a word starts at a piece with a blank in front."""
    word, out = 0, []
    for i, p in enumerate(pieces):
        word += i > 0 and p[:1].isspace()
        out.append(0.0 if word < 2 else 0.4 if word < 12 else 1.0)
    return out


def speed_test(runner, out, setup, memory=lambda: None):
    key = secrets.token_urlsafe(16)
    s = server.serve(runner, 0, key)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    port, runs, checks = s.server_address[1], [], {}
    cold = ask(port, key, PROMPTS[0])[1]["total_s"]
    for n, prompt in enumerate(PROMPTS):
        texts, info = ask(port, key, prompt)
        runs.append(info); paint = paint_of(texts["normal"])
        write(Path(out), {"setup": setup, "cold_s": cold, "memory": memory(), "checks": checks, "runs": runs})
        for drug in runner.drugs:
            t, info = ask(port, key, prompt, drug, paint)
            runs.append(info)
            checks[f"{n} {drug}: same normal answer as alone"] = t["normal"] == texts["normal"]
            write(Path(out), {"setup": setup, "cold_s": cold, "memory": memory(), "checks": checks, "runs": runs})
            print(prompt[:20], drug, info["first_word_s"], info["total_s"], info["steps"], flush=True)
    again = ask(port, key, prompt, drug, paint)[0]
    checks["the same request twice gives the same words"] = again == t
    write(Path(out), {"setup": setup, "cold_s": cold, "memory": memory(), "checks": checks, "runs": runs})
    s.shutdown()
    print("failed checks:", [k for k, ok in checks.items() if not ok], "memory:", memory(), flush=True)
    return all(checks.values())


def main(first, out):
    first = Path(first)
    failed = [k for k, ok in json.loads((first / "report.json").read_text())["checks"].items() if not ok]
    if failed: sys.exit(f"STOP: the first test failed: {failed}. Nothing was loaded.")
    tok, model, setup = load_model()
    if setup != json.loads((first / "setup.json").read_text()):
        sys.exit("STOP: the model or a library changed since the first test.")
    import torch
    cal = torch.load(first / "calibration.pt", map_location=model.device, weights_only=True)
    runner = server.Runner(model, tok, cal, json.loads((ROOT / "drugs/strengths.json").read_text()))
    torch.cuda.reset_peak_memory_stats()
    ok = speed_test(runner, out, setup, lambda: {"peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                                                 "reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)})
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
