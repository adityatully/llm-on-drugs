"""Put one version, made from the contents, on the page's files. A browser then never mixes old and new files.

  python scripts/stamp.py          after every change in web/
"""
import hashlib, re
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"
NAMES = ["style.css", "app.js", "core.js", "mind.js"]
LINK = re.compile(r'((?:href|src|from) ?=? ?"(?:\./)?(?:style\.css|app\.js|core\.js|mind\.js))(?:\?v=\w+)?"')


def stamped():
    """{file name: the text it should have}"""
    texts = {name: LINK.sub(r'\1"', (WEB / name).read_text()) for name in NAMES + ["index.html"]}
    version = hashlib.sha256("".join(texts[name] for name in NAMES).encode()).hexdigest()[:8]
    return {name: LINK.sub(rf'\1?v={version}"', text) for name, text in texts.items()}


if __name__ == "__main__":
    for name, text in stamped().items():
        (WEB / name).write_text(text)
