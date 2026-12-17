"""Compare the closed programs with a count of prior calls, independent of their stores."""
from itertools import product
import json
from pathlib import Path
import unittest

from core.factories import FACTORY, VARIANTS, make, run
from core.typing_rules import synth
from relations import factory_records


class Factories(unittest.TestCase):
    def test_type_is_not_representation_independence(self):
        for variant in VARIANTS:
            self.assertEqual(synth(make(variant)), FACTORY)
        self.assertEqual(run("single", "fffgf"), ([1, 2, 3, 1, 4], [4, 1]))
        self.assertEqual(run("split", "fffgf"), ([1, 2, 3, 1, 4], [4, 0, 0, 1]))
        self.assertEqual(run("shared", "fffgf"), ([1, 2, 3, 4, 1], [1, 0, 4]))
        self.assertEqual(run("shared", "ffffg")[0], [1, 2, 3, 4, 1])
        self.assertEqual(run("shared", "fg")[0], [1, 2])

    def test_replies_and_independent_cells(self):
        for word in product("fg", repeat=4):
            calls = "".join(word)
            for alias in (False, True):
                with self.subTest(calls=calls, alias=alias):
                    ids = "ffff" if alias else calls
                    expected = [ids[:i+1].count(name) for i, name in enumerate(ids)]
                    counts = [ids.count(n) for n in ("f" if alias else "fg")]
                    self.assertEqual(run("single", calls, alias), (expected, counts))
                    parts = [v for n in counts for v in (n - n % 4, n % 4)]
                    self.assertEqual(run("split", calls, alias), (expected, parts))
                    if alias:
                        self.assertEqual(run("shared", calls, alias)[0], expected)

    def test_diagram(self):
        path = Path(__file__).resolve().parents[1] / "results" / "factories.json"
        data = factory_records()
        self.assertEqual(path.read_text(encoding="utf-8"), data)
        # The diagram displays A and B on one line. Check that this hides no difference.
        for modes in json.loads(data).values():
            for rows in modes.values():
                for row in rows:
                    self.assertEqual(row["single"][0], row["split"][0])
