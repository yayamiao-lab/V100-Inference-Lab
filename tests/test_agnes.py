"""Portable checks for the public Agnes dataset."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Agnes(unittest.TestCase):
    def test_public_results(self):
        output = subprocess.check_output(
            [sys.executable, "-IB", str(ROOT / "agnes/verify.py")], encoding="utf8"
        )
        for claim in ("repeat 192 / 192", "aligned 658 / 1658", "all_items 6.437782 bits",
                      "58.460 -> 10.626 s", "205.266 -> 1.628 ms",
                      "mfsample 93 / 96", "mfdialog 87 / 96"):
            with self.subTest(claim=claim):
                self.assertIn(claim, output)


if __name__ == "__main__":
    unittest.main()
