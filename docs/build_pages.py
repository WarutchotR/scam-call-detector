"""Build the static GitHub Pages replay demo from the app's own templates.

    python docs/build_pages.py            # writes ./_site
    python -m http.server -d _site 8080   # preview at http://localhost:8080

The FastAPI app serves templates/pitch.html at "/" and templates/index.html at
"/demo", with live models behind a WebSocket. GitHub Pages can only serve
static files, so this script:

  * copies both templates, rewriting absolute "/static/..." and "/demo" links
    to relative ones (Pages serves the site under /scam-call-detector/);
  * loads docs/replay/replay.js before static/js/script.js, so the demo UI
    replays a recorded real run instead of opening a WebSocket;
  * swaps the Text Check section (it needs the backend) for a short note;
  * adds a notice saying this is a recording of a real run;
  * copies static/ and docs/replay/ next to the pages.

Only the standard library is used. Every rewrite must match, so the build
fails loudly if the templates change shape.
"""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "_site"

REPO_URL = "https://github.com/WarutchotR/scam-call-detector"

NOTICE = f"""<div class="replay-notice" role="note"><div class="wrap">
        <strong>Replay</strong> of one real run of the models on an RTX 4060. Nothing runs in your browser.
        <a href="{REPO_URL}#getting-started">Run it yourself</a>
    </div></div>"""

TEXT_CHECK_NOTE = """<section id="text-check" class="text-check">
        <div class="wrap">
            <h2>Check a message</h2>
            <p class="lede">The message checker needs the Python backend (WangchanBERTa and Qwen), so it is not
                part of this static replay. Clone the repo and run the FastAPI app to try it.</p>
        </div>
    </section>"""


def rewrite(html: str, rules) -> str:
    for pattern, repl, flags in rules:
        html, n = re.subn(pattern, repl, html, flags=flags)
        if n == 0:
            sys.exit(f"build_pages: pattern not found, templates changed? -> {pattern!r}")
    return html


COMMON = [
    (r'(src|href)="/static/', r'\1="static/', 0),
    (r"<!-- replay-notice -->", NOTICE, 0),
    (r'href="/demo"', 'href="demo.html"', 0),
    (r'href="/"', 'href="index.html"', 0),
]

DEMO_RULES = COMMON + [
    (r'(<p class="lede" id="demo-lede">).*?(</p>)',
     r"\1Playback of one recorded run on a scam call (Thai). Each line appears when the pipeline produced it: "
     r"speakers split by pyannote, text from Whisper, verdict from a fine-tuned WangchanBERTa, and after three "
     r"SCAM verdicts a warning from Qwen3-1.7B.\2", re.S),
    (r'<section id="text-check".*?</section>', TEXT_CHECK_NOTE, re.S),
    (r'<script src="static/js/script.js"></script>',
     '<script src="replay/replay.js"></script>\n    <script src="static/js/script.js"></script>', 0),
]

PITCH_RULES = list(COMMON)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    pages = {
        "index.html": ("templates/pitch.html", PITCH_RULES),
        "demo.html": ("templates/index.html", DEMO_RULES),
    }
    for name, (src, rules) in pages.items():
        html = (ROOT / src).read_text(encoding="utf-8")
        (OUT / name).write_text(rewrite(html, rules), encoding="utf-8")

    for sub in ("css", "js", "flow", "audio"):
        shutil.copytree(ROOT / "static" / sub, OUT / "static" / sub)
    shutil.copytree(ROOT / "docs" / "replay", OUT / "replay")
    (OUT / ".nojekyll").touch()
    print(f"Built static replay demo in {OUT}")


if __name__ == "__main__":
    main()
