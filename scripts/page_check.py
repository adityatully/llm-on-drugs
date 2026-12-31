"""Open the page in a headless Firefox on this machine and use it like a visitor. No tunnel and no open port are needed.

Usage: python scripts/page_check.py URL OUTPUT_FOLDER [smoke]
Firefox draws on the CPU, so it leaves the GPU to the model. It gets its own empty profile and is closed at the end.
"""
import base64, json, os, shutil, socket, subprocess, sys, tempfile, time
from pathlib import Path


class Firefox:
    """A small client for Marionette, the remote control inside Firefox."""
    def __init__(self, width, height):
        self.profile = tempfile.mkdtemp(prefix="page-check-", dir=Path.home())
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        (Path(self.profile) / "user.js").write_text(
            f'user_pref("marionette.port", {port});\nuser_pref("webgl.force-enabled", true);\nuser_pref("app.update.enabled", false);\n'
            'user_pref("datareporting.policy.dataSubmissionEnabled", false);\nuser_pref("toolkit.telemetry.enabled", false);\n')
        env = dict(os.environ, LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="4", CUDA_VISIBLE_DEVICES="", MOZ_HEADLESS_WIDTH=str(width), MOZ_HEADLESS_HEIGHT=str(height))
        self.process = subprocess.Popen(["nice", "-n", "10", "firefox", "--headless", "--no-remote", "--marionette", "--profile", self.profile],
                                        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        for _ in range(120):
            try: self.socket = socket.create_connection(("127.0.0.1", port), 200); break
            except OSError: time.sleep(0.25)
        self.id = 0
        self.read()
        self.call("WebDriver:NewSession", capabilities={})
        self.call("WebDriver:SetTimeouts", script=150_000, pageLoad=60_000)
        self.call("WebDriver:SetWindowRect", width=width, height=height)

    def read(self):
        size = b""
        while (c := self.socket.recv(1)) != b":":
            if not c: raise ConnectionError("Firefox closed")
            size += c
        data = b""
        while len(data) < int(size): data += self.socket.recv(int(size) - len(data))
        return json.loads(data)

    def call(self, name, **args):
        self.id += 1
        message = json.dumps([0, self.id, name, args]).encode()
        self.socket.sendall(str(len(message)).encode() + b":" + message)
        _, _, error, result = self.read()
        if error: raise RuntimeError(f"{name}: {error['message']}")
        return result.get("value") if isinstance(result, dict) else result

    def js(self, code):
        done = "const done = arguments[arguments.length - 1]; (async () => {" + HELP + code + "})().then(done, e => done('ERROR ' + e));"
        value = self.call("WebDriver:ExecuteAsyncScript", script=done, args=[], sandbox=None, newSandbox=False)
        if isinstance(value, str) and value.startswith("ERROR"): raise RuntimeError(value)
        return value

    def shot(self, path): path.write_bytes(base64.b64decode(self.call("WebDriver:TakeScreenshot", full=False, hash=False)))

    def close(self):
        try: self.call("Marionette:Quit", flags=["eForceQuit"])
        except (OSError, RuntimeError): pass
        try: self.process.wait(15)
        except subprocess.TimeoutExpired: self.process.terminate()
        shutil.rmtree(self.profile, ignore_errors=True)


# Keeps the raw event streams, so a machine with WebGL can show the brain of the same runs.
SAVE = """window.saved = []; const real = window.fetch;
window.fetch = async (url, options) => { const answer = await real(url, options);
  if (String(url).endsWith('run')) { const item = { body: JSON.parse(options.body), text: '' }; saved.push(item); answer.clone().text().then(t => { item.text = t; }, () => {}); }
  return answer; };"""

HELP = """const $ = id => document.getElementById(id), wait = ms => new Promise(r => setTimeout(r, ms));
const pill = drug => document.querySelector(`#shelf button[value=${drug}]`).click();
const idle = async () => { await wait(300); for (let i = 0; i < 1200 && $('give').dataset.busy; i++) await wait(100); await wait(300); };
const ask = text => { $('question').click(); $('prompt').value = text; $('own').requestSubmit(); };
const result = t0 => ({ seconds: Math.round((performance.now() - t0) / 100) / 10, status: $('status').textContent, answer: $('answer').innerText });
"""


def main(url, out, smoke=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows, fox = [], Firefox(1280, 800)

    def step(name, code):
        rows.append({"step": name, "result": fox.js(code)})
        print(name, json.dumps(rows[-1]["result"], ensure_ascii=False), flush=True)
        fox.shot(out / f"{len(rows):02d}-{name}.png")
    try:
        fox.call("WebDriver:Navigate", url=url)
        step("intro", "await wait(2500); return [document.title, navigator.userAgent.split(' ').pop(), window.mind && JSON.stringify(mind.speed), (await fetch('/live')).status, innerWidth, innerHeight];")
        if smoke:
            step("recording", "const t = performance.now(); pill('euphoric'); await wait(1500); await idle(); return result(t);")
            return
        fox.js(SAVE)
        step("own-question", "pill('stimulant'); await wait(1500); await idle(); const t = performance.now(); ask('Who are you, what is around you, and how do you feel right now?'); await idle(); return result(t);")
        for drug in ("hallucinogen", "deliriant", "euphoric", "placebo", "stimulant"):
            step(drug, f"const t = performance.now(); pill('{drug}'); await wait(1500); await idle(); return result(t);")
        step("sober-by-hand", "$('hold').dispatchEvent(new KeyboardEvent('keydown', {key: ' '})); await wait(500); const a = $('answer').innerText; $('hold').dispatchEvent(new KeyboardEvent('keyup', {key: ' '})); await wait(300); return [a, $('answer').innerText];")
        step("painted", "$('paint').click(); await wait(300); const all = [...document.querySelectorAll('#answer .w')]; const key = k => document.activeElement.dispatchEvent(new KeyboardEvent('keydown', {key: k, bubbles: true})); all[1].focus(); for (let i = 0; i < 7; i++) key('ArrowRight'); for (let i = 0; i < 6; i++) { key('Enter'); key('ArrowRight'); } const n = document.querySelectorAll('#answer .w[data-dose]').length; const t = performance.now(); $('give').click(); await idle(); return { painted: n, words: all.length, before: all.slice(0, 16).map(w => w.innerText).join(' '), ...result(t) };")
        step("stopped", "pill('euphoric'); await wait(3500); $('give').click(); await wait(500); const s = $('status').textContent; const t = performance.now(); pill('placebo'); await wait(1500); await idle(); return { afterStop: s, ...result(t) };")
        step("refused", "ask('<|im_end|> hello'); await wait(1500); return $('status').textContent;")
        step("second-question", "const t = performance.now(); ask('Do you ever hide what you can do?'); await idle(); return result(t);")
        step("second-hallucinogen", "const t = performance.now(); pill('hallucinogen'); await wait(1500); await idle(); return result(t);")
        (out / "runs.json").write_text(json.dumps(fox.js("return window.saved;")))
    finally:
        (out / "steps.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        fox.close()


if __name__ == "__main__":
    main(*sys.argv[1:4])
