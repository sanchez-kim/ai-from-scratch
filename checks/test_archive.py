"""Verify saved bytes and the paths that describe them, with no network or Git dependency."""

import json
import re
from hashlib import sha256
from pathlib import Path
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]


def measurements():
    return {
        p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
        for p in sorted(ROOT.glob("[0-9][0-9]-*/results/**/*"))
        if p.is_file() and not p.name.startswith(".")
    }


class Archive(TestCase):
    def test_saved_measurements(self):
        reference = json.loads((ROOT / "checks" / "measurements.json").read_text())
        expected = reference["files"]
        actual = measurements()
        self.assertTrue(expected)
        self.assertRegex(reference["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(set(expected), set(actual), "Review added or missing measurement files")
        for filename, digest in expected.items():
            with self.subTest(filename=filename):
                self.assertEqual(digest, actual[filename], "Saved measurements changed")

    def test_all_parts_have_sources_results_tests_and_readmes(self):
        parts = sorted(p for p in ROOT.glob("[0-9][0-9]-*") if p.is_dir())
        self.assertEqual([int(p.name[:2]) for p in parts], list(range(1, len(parts) + 1)))
        readme = (ROOT / "README.md").read_text()
        self.assertEqual(
            re.findall(r"\]\(([0-9]{2}-[a-z0-9-]+)/\)", readme), [p.name for p in parts]
        )
        for part in parts:
            with self.subTest(part=part.name):
                self.assertTrue(any((part / "tests").glob("test_*.py")))
                self.assertTrue(any((part / "results").glob("*")))
                text = (part / "README.md").read_text()
                for name in re.findall(
                    r"^\| \x60([a-zA-Z0-9_./-]+\.py)\x60 \|", text, flags=re.MULTILINE
                ):
                    self.assertTrue((part / name).is_file(), name)

    def test_code_sizes_in_current_readmes(self):
        for folder, name, nonblank in (
            ("03-attention", "attention/core.py", False),
            ("04-sampling", "sampling/sampler.py", False),
            ("05-backprop", "backprop/value.py", True),
            ("08-bm25", "bm25/bm25.py", True),
        ):
            part = ROOT / folder
            lines = (part / name).read_text().splitlines()
            count = sum(bool(line.strip()) for line in lines) if nonblank else len(lines)
            unit = "non-blank lines" if nonblank else "lines"
            with self.subTest(folder=folder):
                self.assertIn(f"{count} {unit}", (part / "README.md").read_text())
