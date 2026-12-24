"""No PyTorch or C compiler required."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from cases import SAMPLES

from dispatch import matrices, scores, select, split, take, window, View
from plans import Plan, choose, emit
from cost import first_gain, counts, replay


class Dispatch(TestCase):
    def test_unchecked(self):
        x, f = matrices()
        self.assertEqual(scores(x), scores(f))
        self.assertEqual(scores(View(f.data, 3, 17, 0, 17, 1))[1][2], -2)
        self.assertEqual(scores(x)[1][2], -6)

    def test_windows(self):
        for k, r, c in product(range(7), range(3), range(3)):
            left, right = split(k, r, c)
            for start in range(7):
                for width in range(7 - start):
                    self.assertEqual(
                        take(left, right, start, width), window(left, right, 0, start, width)
                    )
        with self.assertRaises(ValueError):
            take(left, right, 5, 2)
        self.assertEqual(select(*split(2), 1, 3), "general")
        self.assertEqual(select(*split(4), 1, 3), "left")
        self.assertEqual(select(*split(4, 2), 1, 3), "general")
        self.assertEqual(select(*split(4, 2), 1, 1), "left")

    def test_candidates(self):
        self.assertEqual(choose("yt", True, 17), choose("ty", True, 17))
        for sig in ("y", "yt", "ty"):
            for readable in (True, False):
                plan = choose(sig, readable)
                self.assertEqual(plan.pair, len(sig) == 2)
                self.assertEqual(plan.save, readable)
                text = emit(plan)
                self.assertEqual(text.count(" + b["), 1 if readable else 2)
        with self.assertRaises(ValueError):
            choose("yy", True)
        with self.assertRaises(ValueError):
            Plan(False, True, 0)

    def test_guard(self):
        x, f = matrices()
        b = View([0] * 17, 1, 17, 0, 0, 1)
        packed = choose("y", True, 17)
        self.assertTrue(packed.accepts(x, b))
        self.assertFalse(packed.accepts(f, b))
        self.assertFalse(packed.accepts(x, View([0], 1, 17, 0, 0, 0)))
        self.assertTrue(choose("y", True).accepts(f, b))

    def test_counts(self):
        for n in range(1, 37):
            for k in range(n + 1):
                for pair in (True, False):
                    a, r, w = counts(n, k, pair)
                    self.assertEqual(r + w, 6 * n - k if pair else 5 * n)
                    self.assertEqual(a, 2 * n - k)
        with self.assertRaises(ValueError):
            counts(2, 3, True)

    def test_gain(self):
        self.assertEqual(first_gain(10, 10, 4, 1), 3)
        self.assertIsNone(first_gain(10, 5, 4, 1))
        for p, b, s, g in product(range(8), repeat=4):
            q = first_gain(p, b, s, g)
            if q is not None:
                self.assertGreater(q * b, p + q * (s + g))
                self.assertLessEqual((q - 1) * b, p + (q - 1) * (s + g))
            else:
                self.assertLessEqual(b, s + g)

    def test_profile(self):
        from read_samples import recommend

        generic = choose("y", True)
        save, redo = (Plan(False, flag, 17) for flag in (True, False))
        builds = {save.name: 1, redo.name: 10}
        t = {
            ("rows", 8, 17): {
                "save": [7] * SAMPLES,
                "redo": [5] * SAMPLES,
                "generic": [10] * SAMPLES,
            }
        }
        self.assertEqual(recommend(builds, t, 8, 17, 0), generic)
        self.assertEqual(recommend(builds, t, 8, 17, 1), save)
        self.assertEqual(recommend(builds, t, 8, 17, 5), redo)
        self.assertEqual(recommend(builds, t, 8, 17, 5, 5), generic)
        self.assertEqual(recommend(builds, t, 8, 19, 5), generic)
        builds[save.name] = 6
        self.assertEqual(recommend(builds, t, 8, 17, 2), generic)

    def test_incomplete_log(self):
        from read_samples import load

        source = Path(__file__).with_name("results") / "samples.txt"
        lines = source.read_text().splitlines(keepends=True)
        first_end = next(
            i for i, line in enumerate(lines) if line.startswith(f"{SAMPLES-1} generic ")
        )
        final_group = max(i for i, line in enumerate(lines) if line.startswith("windows "))
        broken = {
            "one missing tail": lines[:first_end] + lines[first_end + 1 :],
            "cut at that tail": lines[:first_end],
            "final sample": lines[:-1],
            "entire final round": lines[:-2],
            "entire final group": lines[:final_group],
            "missing packed": lines[:final_group]
            + [s for s in lines[final_group:] if " packed " not in s],
            "duplicate": lines + lines[-1:],
            "missing build": lines[1:],
        }
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.txt"
            for reason, partial in broken.items():
                with self.subTest(reason=reason), self.assertRaises(ValueError):
                    path.write_text("".join(partial))
                    load(path)

    def test_cut_last_duration(self):
        from read_samples import load

        raw = (Path(__file__).with_name("results") / "samples.txt").read_text()
        self.assertTrue(raw.endswith("\n"))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.txt"
            for removed in (1, 2):
                path.write_text(raw[:-removed])
                with self.subTest(removed=removed), self.assertRaisesRegex(
                    ValueError, "missing final newline"
                ):
                    load(path)

    def test_threshold(self):
        from read_samples import load, recommend

        builds, trials = load(Path(__file__).with_name("results") / "samples.txt")
        self.assertEqual(recommend(builds, trials, 2048, 17, 4160), Plan(False, True))
        self.assertEqual(recommend(builds, trials, 2048, 17, 4176), Plan(False, False, 17))
        trials["rows", 2048, 17]["generic"].pop()
        with self.assertRaises(ValueError):
            recommend(builds, trials, 2048, 17, 4160)

    def test_serial(self):
        def end(seq, *args):
            return list(replay(seq, *args))[-1][-1]

        self.assertEqual(end("AABB"), 36)
        self.assertEqual(end("ABAB"), 52)
        self.assertEqual(end("ABAB", 2), 36)
        self.assertEqual(end("ABAB", 1, "pin"), 40)
        self.assertEqual(end("AA---"), 51)
        self.assertEqual(end("AA---", 1, "base"), 50)
        self.assertEqual(list(replay("AAB", 2))[-1][2], ("A", "B"))
        self.assertEqual(list(replay("ABBBA", 2))[-1][1], "hit")
        self.assertEqual(list(replay("ABCBA", 2))[-1][1], "build")
        for length in range(1, 6):
            for seq in product("AB-", repeat=length):
                steps = list(replay(seq))
                versions = [k for k in seq if k != "-"]
                builds = sum(a != b for a, b in zip([None] + versions, versions))
                self.assertEqual(steps[-1][-1], 5 * length + 6 * seq.count("-") + 8 * builds)
