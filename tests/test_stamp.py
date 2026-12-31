import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import stamp


def test_page_files_carry_the_version_of_their_contents():
    for name, text in stamp.stamped().items():
        assert (stamp.WEB / name).read_text() == text, f"{name} is out of date: run python scripts/stamp.py"
    page = (stamp.WEB / "index.html").read_text()
    app = (stamp.WEB / "app.js").read_text()
    assert page.count("?v=") == 2 and app.count("?v=") == 2
