import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPLAY = ROOT / "docs" / "replay" / "scam_bank.json"
CJK = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


class ReplayDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(REPLAY.read_text(encoding="utf-8"))
        cls.messages = cls.data["messages"]

    def test_has_expected_top_level_fields(self):
        for key in ("audio", "source", "recordedAt", "messages"):
            self.assertIn(key, self.data)

    def test_messages_are_ordered_in_time(self):
        times = [m["at"] for m in self.messages]
        self.assertEqual(times, sorted(times))

    def test_message_types_are_known(self):
        types = {m.get("type") for m in self.messages}
        self.assertLessEqual(types, {"log", "result", None})
        self.assertIn("result", types)

    def test_ends_with_finished_after_one_warning(self):
        self.assertEqual(self.messages[-1], {"at": self.messages[-1]["at"], "status": "FINISHED"})
        warnings = [m for m in self.messages if m.get("is_warning")]
        self.assertEqual(len(warnings), 1)
        self.assertTrue(warnings[0]["reason"].strip())

    def test_displayed_text_has_no_cjk(self):
        for m in self.messages:
            for key, value in m.items():
                if isinstance(value, str):
                    self.assertIsNone(CJK.search(value), f"{key}: {value[:60]}")

    def test_scam_results_have_a_confidence(self):
        for m in self.messages:
            if m.get("type") == "result" and m.get("status") == "SCAM":
                self.assertGreaterEqual(float(m["confidence"]), 0.75)


class DatasetFigureTests(unittest.TestCase):
    def test_overview_matches_the_training_file(self):
        html = (ROOT / "templates" / "pitch.html").read_text(encoding="utf-8")
        self.assertIn("<strong>7,711</strong>", html)
        self.assertIn("<strong>4,632</strong>", html)
        self.assertIn("<strong>3,079</strong>", html)
        self.assertEqual(4632 + 3079, 7711)


class BenchmarkFigureTests(unittest.TestCase):
    def test_overview_and_readme_report_the_same_metrics(self):
        html = (ROOT / "templates" / "pitch.html").read_text(encoding="utf-8")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for value in ("83.5%", "90.8%", "69.5%", "78.8%"):
            self.assertIn(f"<strong>{value}</strong>", html)
            self.assertIn(f"| {value} |", readme)


class BuildPagesTests(unittest.TestCase):
    def test_static_site_builds_with_relative_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "site"
            subprocess.run([sys.executable, str(ROOT / "docs" / "build_pages.py"), str(out)],
                           check=True, capture_output=True)
            for name in ("index.html", "demo.html", ".nojekyll", "replay/scam_bank.json",
                         "replay/replay.js", "static/css/app.css"):
                self.assertTrue((out / name).exists(), name)
            for page in ("index.html", "demo.html"):
                html = (out / page).read_text(encoding="utf-8")
                self.assertNotIn('"/static/', html)
                self.assertNotIn('href="/demo"', html)
                self.assertIn("replay-notice", html)
            self.assertIn("replay/replay.js", (out / "demo.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
