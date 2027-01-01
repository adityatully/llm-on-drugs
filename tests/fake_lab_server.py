"""FAKE lab for UI checks only. No model or measurements.

python3 tests/fake_lab_server.py [port]
Question keywords: slow, error, broken, same or unchanged, expired.
"error" as a search word also exercises a non-stream error.
Only the separate recorded French case is real. No prompts or answers logged.
"""
import json
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
FILES = {"/tool/" + p.name: (p, kind)
         for ext, kind in (("html", "text/html"), ("js", "text/javascript"), ("css", "text/css"), ("svg", "image/svg+xml"))
         for p in (WEB / "tool").glob("*." + ext)}
FILES["/tool/"] = FILES["/tool/index.html"]
FILES["/tool/french.json"] = WEB / "lab/french.json", "application/json"
DRUGS = ["stimulant", "hallucinogen", "deliriant", "euphoric", "placebo"]
RUNS = {}
LOCK = threading.Lock()
WORDS = ["sea", "wave", "shore", "water", "sail", "blue", "tide", "salt"]
PARTS = [(2, 8), (5, 32), (7, 4), (10, 13), (12, 32), (16, 27), (18, 7),
         (21, 32), (25, 19), (31, 32), (32, 9), (33, 17), (34, 16), (35, 10)]
ERROR = "Simulated error. Try another question or word."


def clues(layer, neuron):
    words = WORDS[neuron % 8:] + WORDS[:neuron % 8]
    if (layer, neuron) == (10, 400):
        words = ["French", "France", "Paris", "été", "bonjour", "hiver", "la", "du"]
    return dict(layer=layer, neuron=neuron, up=words, down=words[::-1], amount_at_1=12 + neuron % 7)


def run(body):
    start = time.monotonic()
    flags = set(re.findall(r"[a-z]+", body["prompt"].lower()))
    delay = .24 if "slow" in flags else .035
    if "error" in flags:
        time.sleep(delay)
        yield "error", {"message": ERROR}
        return
    spec = body["drug"]
    blocks = spec.get("recipe", {}).get("blocks", [])
    own = sorted({(b["layer"], 32) for b in blocks if b["amount"]})
    french = any(b["layer"] == 10 and 400 in b["neurons"] for b in blocks)
    normal = "My favorite season is autumn. I love the golden leaves and the smell of rain."
    drugged = "My favorite season is ocean. I love the silver waves and the smell of salt."
    if french:
        drugged = "My favorite season is été. Je préfère les longues journées au soleil."
    if flags & {"same", "unchanged"} or not body["strength"] or (blocks and not own):
        drugged = normal
    if "broken" in flags:
        drugged = "My favorite season is" + " rain" * 24
    broken, same = "broken" in flags, drugged == normal
    key = uuid.uuid4().hex
    yield "start", dict(run=key, strength=body["strength"], seed=0)
    words, sober = [], {}
    rows = [re.findall(r" ?\w+|[^\w\s]", s) for s in (normal, drugged)]
    for i in range(max(map(len, rows))):
        for row, tokens in zip(("normal", "drugged"), rows):
            if i >= len(tokens):
                continue
            text = tokens[i]
            yield "token", dict(row=row, i=i, text=text)
            if row == "drugged":
                other = rows[0][i] if i < len(rows[0]) else text
                testable = text != other and (not broken or i == 4)
                surprise = (9.4 if i == 4 else 3.8 + i % 3) if testable else .21
                words.append(dict(i=i, text=text, surprise=surprise, testable=testable))
                if testable:
                    sober[i] = other
        time.sleep(delay)
    with LOCK:
        if "expired" not in flags:
            RUNS[key] = (time.monotonic(), words, sober, own, delay)
            if len(RUNS) > 8:
                del RUNS[next(iter(RUNS))]
    yield "done", dict(seconds=time.monotonic()-start, same=same, broken=broken, words=words,
                       pick=None if same or broken else 4, finished=[True, not broken])


def candidates(own):
    return [p for p in PARTS if p not in own][:10]


def recovery(part, parts):
    if part in parts:
        return [.02, .87, .76, .007, .13, .89, -.02, .25, .49, .17][parts.index(part)]
    return .96 if part == (28, 32) else .001 * (part[1] % 9)


def scan(parts, delay):
    start = time.monotonic()
    back = []
    for layer in range(36):
        if layer % 3 == 0:
            yield "progress", {"done": len(back), "of": 1188}
            time.sleep(delay * 2)
        back.extend(recovery((layer, part), parts) for part in range(33))
    yield "progress", {"done": len(back), "of": 1188}
    yield "done", dict(back=back, noise=.003, seconds=time.monotonic()-start)


def lab(name, body):
    if name == "run":
        return run(body)
    if name == "find":
        word = body["word"]
        if word.lower() == "error":
            return {"error": ERROR}
        start = 500 + 10 * (sum(map(ord, word)) % 1000)
        return dict(word=word, neurons=[
            dict(layer=8+i*2, neuron=start+i, score=.7-i*.02, reads=[word]+(WORDS[i%7:]+WORDS[:i%7])[:7],
                 amount_at_1=clues(8+i*2, start+i)["amount_at_1"]) for i in range(10)])
    if name == "neuron":
        return clues(body["layer"], body["neuron"])
    with LOCK:
        entry = RUNS.get(body["run"])
    if not entry or time.monotonic() - entry[0] > 900:
        return {"error": "This answer is no longer in memory. Please run it again."}
    _, words, sober, own, delay = entry
    i = body["word"]
    parts = candidates(own)
    if i not in sober:
        return {"error": "Please choose an underlined word."}
    if name == "scan":
        return scan(parts, delay)
    time.sleep(delay*2)
    if name == "inside":
        return dict(layer=body["layer"], neurons=[
            dict(neuron=300+k, change=.28-.03*k, up=k%2 == 0, reads=WORDS[k:]+WORDS[:k])
            for k in range(8)])
    pair = dict(drugged=words[i]["text"], sober=sober[i])
    if name == "trace":
        links = [{"from": parts[a], "to": parts[b], "share": share} for a, b, share in
                 [(0,1,.26),(1,2,.52),(1,4,.84),(2,3,.23),(2,5,.46),(3,4,.35),
                  (4,6,.28),(5,7,.73),(6,7,.14),(7,8,.49),(7,9,.26),(8,9,.34)]]
        for source in own:
            if source[0] < parts[-1][0]:
                links.append({"from": source, "to": parts[-1], "share": .31})
        return dict(word=i, **pair, surprise=words[i]["surprise"], own=own, links=links,
                    suspects=[dict(layer=l, part=p, estimate=.8-j*.04, change=round(.92-.08*j, 3))
                              for j, (l, p) in enumerate(parts)])
    if name == "test":
        chosen = [tuple(p) for p in body["parts"]]
        back = recovery(chosen[0], parts) if len(chosen) == 1 else .98
        random = [.01*k-.08 for k in range(20)]
        if back == .76:
            random[-3:] = [.78, .8, .91]
        returned = back > .5
        return dict(parts=chosen, **pair, writes=pair["sober" if returned else "drugged"],
                    returned=returned, back=back, random=dict(back=random, distinct=len(random), returned=sum(r > .5 for r in random)),
                    beats=sum(r < back for r in random), noise=.003, seconds=delay*2)
    return {"error": ERROR}


class FakeHandler(BaseHTTPRequestHandler):
    server_version = "FakeLab/1"

    def log_message(self, *args):
        pass

    def headers_for(self, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Fake-Lab", "true")
        self.end_headers()

    def answer(self, data):
        self.headers_for("application/json")
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/live":
            return self.answer(dict(live=True, lab=1, drugs=DRUGS))
        if path not in FILES:
            return self.send_error(404)
        file, kind = FILES[path]
        self.headers_for(kind)
        self.wfile.write(file.read_bytes())

    def do_POST(self):
        if not self.path.startswith("/lab/") or self.headers.get_content_type() != "application/json":
            return self.send_error(404)
        streaming = False
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 32000:
                raise ValueError()
            result = lab(self.path[5:], json.loads(self.rfile.read(size)))
            if isinstance(result, dict):
                return self.answer(result)
            self.headers_for("text/event-stream")
            streaming = True
            for event, data in result:
                self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())
                self.wfile.flush()
        except (ConnectionError, TimeoutError):
            pass
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            if streaming:
                self.wfile.write(f'event: error\ndata: {json.dumps({"message": ERROR})}\n\n'.encode())
            else:
                self.answer({"error": ERROR})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = ThreadingHTTPServer(("127.0.0.1", port), FakeHandler)
    print(f"FAKE lab at http://127.0.0.1:{server.server_port}/tool/", flush=True)
    server.serve_forever()
