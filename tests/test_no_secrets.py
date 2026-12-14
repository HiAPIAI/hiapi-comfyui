"""Release check: no API key may end up in the repository or in the shipped files.

The key is not a node input anymore, so the only realistic leak paths are a
pasted key in a README/example and a live key committed by accident.
"""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Shipped files only: tests and the scratch ComfyUI install use obvious fakes.
SHIPPED = ("README.md", "pyproject.toml", "requirements.txt", "examples", "docs", "py", "web", "models_snapshot.json")
TEXT_SUFFIXES = {".md", ".json", ".py", ".js", ".toml", ".txt", ".html", ".css", ".yaml", ".yml"}
KEY_PATTERN = re.compile(r"hk-[A-Za-z0-9]{8,}")
SKIP_DIRS = {".git", ".scratch", ".cache", "__pycache__", "node_modules", ".venv"}


def shipped_files():
    for entry in SHIPPED:
        path = REPO_ROOT / entry
        if path.is_file():
            yield path
        elif path.is_dir():
            yield from (child for child in path.rglob("*") if child.is_file())


def repo_text_files():
    for path in REPO_ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix in TEXT_SUFFIXES:
            yield path


class NoSecretsTests(unittest.TestCase):
    def test_shipped_files_have_no_api_key_string(self):
        offenders = []
        for path in shipped_files():
            if path.suffix not in TEXT_SUFFIXES:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for match in KEY_PATTERN.finditer(text):
                offenders.append(f"{path.relative_to(REPO_ROOT)}: {match.group(0)[:6]}…")
        self.assertEqual(offenders, [], "a key-looking string is in a shipped file")

    def test_examples_do_not_carry_a_key_field(self):
        for path in (REPO_ROOT / "examples").glob("*.json"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn('"api_key"', text, path.name)

    def test_the_live_key_is_not_committed_anywhere(self):
        key = os.environ.get("HIAPI_API_KEY")
        if not key:  # other tests clear the variable; skip instead of failing
            self.skipTest("needs the live key in the environment")
        offenders = [str(path.relative_to(REPO_ROOT)) for path in repo_text_files()
                     if key in path.read_text(encoding="utf-8", errors="replace")]
        self.assertEqual(offenders, [], "the live HiAPI key appears in the repository")


if __name__ == "__main__":
    unittest.main()
