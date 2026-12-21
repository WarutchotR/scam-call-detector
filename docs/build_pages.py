"""Build the static GitHub Pages replay demo from the app's own templates.

    python docs/build_pages.py            # writes ./_site
    python -m http.server -d _site 8080   # preview at http://localhost:8080

The FastAPI app serves templates/pitch.html at "/" and templates/index.html at
"/demo", with live models behind a WebSocket. GitHub Pages can only serve
static files, so this script:

  * copies both templates, rewriting absolute "/static/..." and "/demo" links
    to relative ones (Pages serves the site under /scam-call-detector/);
  * loads docs/replay/replay.js before static/js/script.js, so the demo UI
    replays pre-computed results instead of opening a WebSocket;
  * swaps the Text Check section (it needs the backend) for a short note;
  * adds a banner saying the models are not running live;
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

BANNER = f"""
<style>
  .replay-banner {{
    position: fixed; left: 0; right: 0; bottom: 0; z-index: 2000;
    background: rgba(251, 191, 36, 0.95); color: #1f1300;
    font: 600 0.85rem/1.4 Inter, 'Noto Sans Thai', sans-serif;
    text-align: center; padding: 0.45rem 1rem;
  }}
  .replay-banner a {{ color: inherit; }}
  body {{ padding-bottom: 2.4rem; }}
</style>
<div class="replay-banner">
  <i class="fa-solid fa-circle-info"></i>
  Replay demo &mdash; pre-computed results, models not running live.
  Transcript and scam flags are the app's scripted mock-mode data.
  <a href="{REPO_URL}#readme">Run the real pipeline locally</a>
</div>
"""

TEXT_CHECK_NOTE = """<section id="text-check" class="section-container text-section">
                <div class="section-header center">
                    <span class="section-tag">TRY IT YOURSELF</span>
                    <h2>⌨️ Text Analyzer</h2>
                    <p>The text analyzer runs the fine-tuned WangchanBERTa + Qwen SLM on the server,
                    so it is not available in this static replay demo.
                    Clone the repo and run the FastAPI app to try it.</p>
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
    (r"<body>", "<body>\n" + BANNER, 0),
]

DEMO_RULES = COMMON + [
    (r'<a href="/" class="btn-demo-link">', '<a href="index.html" class="btn-demo-link">', 0),
    (r"<p>Simulate a real phone conversation with live analysis</p>",
     "<p>Replay of pre-computed results synced to the sample call. "
     "The live app runs Whisper ASR, WangchanBERTa and Qwen3-1.7B on a GPU.</p>", 0),
    (r'<section id="text-check".*?</section>', TEXT_CHECK_NOTE, re.S),
    (r'<script src="static/js/script.js"></script>',
     '<script src="replay/replay.js"></script>\n    <script src="static/js/script.js"></script>', 0),
]

PITCH_RULES = COMMON + [
    (r'href="/demo"', 'href="demo.html"', 0),
    (r"localhost:8000/demo", "warutchotr.github.io/scam-call-detector/demo.html", 0),
]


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
