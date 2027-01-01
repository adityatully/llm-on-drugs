"""The page and the model behind one local address. Python standard library only.

Usage on coe9: python server.py FIRST_TEST_FOLDER [PORT] [JLENS_FILE]
CPU only: python server.py --tiny [PORT]
It listens on 127.0.0.1 only, so nobody outside the machine can reach it. Never open a public port or tunnel on coe9.
GPU safety as in the scripts: starts only on an empty GPU, and quits at once if another job appears on it.

Other people work on this machine, so the page opens only with the secret key in the address that is printed at the start.

GET  /     the page (only the files in FILES)
GET  /live tells the page that a model is running here
POST /run  {"prompt", "drug", "paint"} -> the events of docs/run_format.md
POST /lab/... see docs/lab_api.md
One run at a time, because there is one GPU. The next visitor waits up to WAIT seconds.
Prompts and answers are never written to disk or to the log. The filter on prompts and answers is not built yet:
CLAUDE.md, section 11, needs it before a public launch.
"""
import json, secrets, sys, threading
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
         "/app.js": ("app.js", "text/javascript"), "/core.js": ("core.js", "text/javascript"), "/mind.js": ("mind.js", "text/javascript"),
         "/replays/index.json": ("replays/index.json", "application/json"),
         **{f"/replays/{f.name}": (f"replays/{f.name}", "application/octet-stream") for f in (ROOT / "web/replays").glob("*.bin")}}
MAX_BODY, WAIT, MAX_VISITS = 32_000, 25, 16
LAB = {"/lab/" + name: name for name in ("run", "trace", "test", "scan", "inside", "find", "neuron")}
TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript",
         ".json": "application/json", ".woff2": "font/woff2"}


def tool_file(path):
    name = path.removeprefix("/tool/") or "index.html"
    if name == "french.json":
        name = "lab/french.json"
    else:
        name = "tool/" + name
    file = ROOT / "web"
    for part in name.split("/"):
        if part in ("", ".", "..") or "\\" in part or "%" in part or "\x00" in part:
            return None, None
        file = file / part
        if file.is_symlink():
            return None, None
    if file.suffix in TYPES and file.is_file():
        return name, TYPES[file.suffix]
    return None, None


class Runner:
    """Holds the model. events(body) yields (event, body) and always ends with done or error."""
    def __init__(self, model, tok, cal, strengths, seed=0):
        from drugs import Engine, make_drug
        from drugs.stream import PAGE_DRUGS
        self.engine, self.tok, self.seed, self.busy = Engine(model, cal["typical_norm"]), tok, seed, threading.Lock()
        eos = model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.drugs = {n: make_drug(n, model, cal, seed, **strengths.get(n, {})) for n in PAGE_DRUGS}
        self.lab = None
        self.live = {"live": True}

    def enable_lab(self, lens=None, tiny=False):
        from drugs.lab import Lab, residual_norms
        self.lab = Lab(self.engine, self.tok, self.eos, self.drugs, lens, residual_norms(self.engine.m, self.tok))
        self.live.update(lab=1, drugs=list(self.drugs))
        if tiny:
            self.live["tiny"] = True

    def events(self, body, wait=WAIT, route="/run"):
        from drugs.stream import Refused, check_request, stream
        if route == "/run":
            try:
                prompt, name, paint = check_request(self.tok, body)
            except Refused as e:
                yield "error", {"message": str(e)}
                return
        if not self.busy.acquire(timeout=wait):
            yield "error", {"message": "The model is busy with another visitor. Please try again in a moment."}
            return
        error = None
        try:  # closing this generator, when a visitor leaves, also ends here and frees the model
            if route == "/run":
                yield from stream(self.engine, self.tok, self.eos, prompt, self.drugs.get(name), paint, name, self.seed)
            else:
                call = getattr(self.lab, LAB[route])
                if route in ("/lab/run", "/lab/scan"):
                    yield from call(body)
                else:
                    yield "done", call(body)
        except Refused as e:
            error = str(e)
        except Exception as e:
            print("run failed:", type(e).__name__, flush=True)  # the type only: a message could hold the prompt
            error = "Something broke while the model was writing. Please try again."
        finally:
            if self.lab is not None:
                # Never keep working batches. The lab owns its separate two-row prefix.
                if error is not None:
                    self.lab.clear_prefix()
                self.engine.K = self.engine.V = self.engine.final = self.engine.kinds = None
                self.engine.rows = []
            self.busy.release()
        if error is not None:
            yield "error", {"message": error}


def make_handler(runner, port, key):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        timeout = 30  # a visitor who sends or reads nothing cannot hold a thread, or the model, for ever

        def log_message(self, *a): pass

        def has_key(self):
            try:
                sent = SimpleCookie(self.headers.get("Cookie", "")).get("key")
            except CookieError:
                return False
            return sent is not None and secrets.compare_digest(sent.value.encode(), key.encode())

        def answer(self, code, kind, data, cookie=None):
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")  # no other site may embed the page
            self.send_header("Referrer-Policy", "no-referrer")
            if cookie: self.send_header("Set-Cookie", f"key={cookie}; HttpOnly; SameSite=Strict; Path=/")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?")[0]
            opened = path in ("/", "/tool/") and secrets.compare_digest(self.path.encode(), f"{path}?key={key}".encode())
            if self.headers.get("Host") not in hosts or not (opened or self.has_key()):
                return self.answer(404, "text/plain", b"Not found")
            if self.path == "/live":
                return self.answer(200, "application/json", json.dumps(runner.live).encode())
            try:
                name, kind = tool_file(path) if path.startswith("/tool/") else FILES.get(path, (None, None))
                if name is None:
                    return self.answer(404, "text/plain", b"Not found")
                data = (ROOT / "web" / name).read_bytes()
            except OSError:
                return self.answer(404, "text/plain", b"Not found")
            self.answer(200, kind, data, key if opened else None)

        def do_POST(self):
            # Host and the JSON type together keep other websites in the same browser from using the model.
            lab = self.path in LAB and runner.lab is not None
            if (self.path != "/run" and not lab) or self.headers.get("Host") not in hosts or not self.has_key():
                return self.answer(404, "text/plain", b"Not found")
            if self.headers.get_content_type() != "application/json":
                return self.answer(415, "text/plain", b"Send JSON")
            size = self.headers.get("Content-Length", "")
            if not (size.isascii() and size.isdigit() and len(size) < 9) or int(size) > MAX_BODY:
                return self.answer(413, "text/plain", b"Too large")
            try:
                body = json.loads(self.rfile.read(int(size)))
            except (ValueError, RecursionError):
                return self.answer(400, "text/plain", b"Not JSON")
            events = runner.events(body, route=self.path)
            if lab and self.path not in ("/lab/run", "/lab/scan"):
                try:
                    event, result = next(events)
                finally:
                    events.close()
                if event == "error":
                    result = {"error": result["message"]}
                try:
                    data = json.dumps(result, allow_nan=False).encode()
                except ValueError:
                    data = b'{"error":"Please try a lower strength."}'
                return self.answer(200, "application/json", data)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                for event, data in events:
                    if event is None:
                        self.wfile.write(b": keep-alive\n\n")
                        continue
                    self.wfile.write(f"event: {event}\ndata: {json.dumps(data, allow_nan=False)}\n\n".encode())
            except OSError:
                pass  # the visitor left
            finally:
                events.close()  # stop writing and free the model now

    return Handler


class Server(ThreadingHTTPServer):
    """At most MAX_VISITS connections at once. More are closed before a thread is made."""
    daemon_threads = True
    runner = None

    def service_actions(self):
        # Also forget old answers when there are no more visitors.
        r = self.runner
        if r and r.lab and r.busy.acquire(blocking=False):
            try:
                r.lab.expire()
            finally:
                r.busy.release()

    def __init__(self, *a):
        self.free = threading.BoundedSemaphore(MAX_VISITS)
        super().__init__(*a)

    def process_request(self, request, address):
        if not self.free.acquire(blocking=False):
            return self.shutdown_request(request)
        try:
            super().process_request(request, address)
        except BaseException:
            self.free.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.free.release()

    def handle_error(self, request, address): pass  # a broken connection is not worth a traceback


def serve(runner, port, key):
    server = Server(("127.0.0.1", port), BaseHTTPRequestHandler)
    server.runner = runner
    server.RequestHandlerClass = make_handler(runner, server.server_address[1], key)
    return server


def load_first(first):
    first = Path(first)
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    from first_test import load_model
    failed = [k for k, ok in json.loads((first / "report.json").read_text())["checks"].items() if not ok]
    if failed: sys.exit(f"STOP: the first test failed: {failed}. Nothing was loaded.")
    tok, model, setup = load_model()
    if setup != json.loads((first / "setup.json").read_text()):
        sys.exit("STOP: the model or a library changed since the first test.")
    import torch
    cal = torch.load(first / "calibration.pt", map_location=model.device, weights_only=True)
    return tok, model, cal


def main(first, port="8000", lens_file=None):
    tiny = first == "--tiny"
    if tiny:
        from drugs.tiny import load_tiny
        tok, model, cal = load_tiny()
    else:
        tok, model, cal = load_first(first)
    lens = None
    if lens_file:
        import torch
        data = torch.load(lens_file, map_location="cpu", weights_only=True, mmap=True)
        lens = data.get("J", data)
        d = model.config.hidden_size
        if set(lens) != set(range(model.config.num_hidden_layers - 1)) or any(
                w.shape != (d, d) or w.dtype != torch.float16 for w in lens.values()):
            sys.exit("STOP: the J-lens does not match this model.")
    runner = Runner(model, tok, cal, json.loads((ROOT / "drugs/strengths.json").read_text()))
    runner.enable_lab(lens, tiny)
    key = secrets.token_urlsafe(16)
    server = serve(runner, int(port), key)
    print(f"ready on http://127.0.0.1:{port}/?key={key}", flush=True)
    print(f"lab at http://127.0.0.1:{port}/tool/?key={key}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main(*sys.argv[1:])
