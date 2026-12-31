"""Show the page with the recordings on this computer: http://localhost:8768

Unlike `python -m http.server`, it tells the browser to keep nothing, so a reload always shows the newest page.
"""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *a): pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


ThreadingHTTPServer(("127.0.0.1", 8768), partial(Handler, directory=Path(__file__).resolve().parent.parent / "web")).serve_forever()
