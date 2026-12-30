import itertools
import unittest

from registry import Registry, Model, bias_only
from study import bind, classify, compact, simulate


class Versions(unittest.TestCase):
    def test_shapes(self):
        for m,n in itertools.product(range(1,10), repeat=2):
            if 2 <= m <= 8 and m == n:
                self.assertEqual(bind((m,3),(n,2)), ((m,2),8*m))
            else:
                with self.assertRaises(ValueError):
                    bind((m,3),(n,2))
        for bits in itertools.product((0,1), repeat=8):
            rank, size = compact(bits)
            self.assertEqual([p for p,b in zip(rank,bits) if b], list(range(sum(bits))))
            self.assertEqual(size, sum(bits))

    def test_coverage(self):
        for n in range(4):
            for tags in itertools.permutations("BEG", n):
                groups = classify("".join(tags))
                self.assertEqual(sum(groups.values()),28)
                self.assertEqual(groups["-"] == 0, "G" in tags)
        self.assertEqual(classify("BEG"), {"B":2,"E":3,"G":23,"-":0})

    def test_clocks(self):
        for policy, end, total in [("base",36,66), ("ahead",26,26), ("range",24,24),
                                   ("block",30,62), ("async",28,46), ("failed",36,66)]:
            _, _, visits = simulate(policy)
            self.assertEqual((visits[-1].end, sum(v.end-v.arrival for v in visits)), (end,total))
        self.assertEqual(simulate("async", build=6)[2][1].path,"E")
        self.assertEqual(simulate("async", build=7)[2][1].path,"G")

    def test_stale_completion(self):
        r = Registry(False)
        r.acquire()
        old = r.jobs[None]
        r.retire()
        r.acquire()
        new = r.jobs[None]
        self.assertEqual(r.complete(old), "obsolete")
        self.assertEqual(r.complete(new, valid=False), "invalid")
        self.assertEqual(r.acquire()[1], "budget")

    def test_bias_only(self):
        self.assertEqual(bias_only(False), ("hit", 8, 8))
        self.assertEqual(bias_only(True), ("build", 8, 3))

    def test_histories(self):
        # First request has taken a reference. Permute the update, a new
        # acquisition and the completion of the first compilation.
        for frozen in (False,True):
            for events in itertools.permutations("uba"):
                r = Registry(frozen)
                old, _ = r.acquire()
                job = r.jobs[r.key]
                for e in events:
                    if e == "u":
                        r.update(Model(8,4,10))
                    elif e == "b":
                        r.complete(job)
                    else:
                        later, _ = r.acquire()
                self.assertEqual(old.finish(old.start(1)),3)
                self.assertEqual(later.finish(later.start(1)),
                                 14 if events.index("u") < events.index("a") else 3)
                last, _ = r.acquire()
                self.assertEqual(last.finish(last.start(1)),14)


if __name__ == "__main__":
    unittest.main()
