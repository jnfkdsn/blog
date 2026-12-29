"""Regressions for the two distinct claims in chapter 68."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check import REF, decisions


class DecisionTest(unittest.TestCase):
    def setUp(self):
        self.rows = [line.split() for line in (REF / "decisions.txt").read_text().splitlines()]
        self.by_name = {row[0]: row for row in self.rows}

    def rejected(self, message):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "table.txt"
            path.write_text("".join(" ".join(row) + "\n" for row in self.rows))
            with self.assertRaisesRegex(ValueError, message):
                decisions(path)

    def test_safe_swap_preserving_counts(self):
        a, b = self.by_name["direct_97_99"], self.by_name["direct_97_100"]
        a[1], b[1] = b[1], a[1]
        self.rejected(r"policy mismatch: direct_97_(99|100) high-ignore")

    def test_unknown_result(self):
        self.by_name["after_97_100"][-1] = "1"
        self.rejected("unsound replacement: after_97_100 stock")

    def test_missing_row_without_replacements(self):
        self.rows.remove(self.by_name["direct_101_99"])
        self.rejected("missing sites: .*direct_101_99")
