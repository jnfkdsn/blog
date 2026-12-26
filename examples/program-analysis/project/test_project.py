import unittest
from dataclasses import replace
from itertools import product
from joins import sparse, concrete, Mask
from groups import merge, inspect, starts
from source import CASES, Contract, compile_input, summary
from optimize import lower, rewrite, Builder
from machine import dispatch, execute, model, original
from study import partition, Bits, predict, cases, transform, sound, discharge, best


class Joins(unittest.TestCase):
    def test_all_trip_counts(self):
        for initial,d in product(((7,9),(7,8),(7,),(),(254,255)), (None,0,1,2,10,32,255)):
            result,_ = sparse(initial,d)
            real = concrete(initial,d)
            if not real:
                self.assertIsNone(result["x"])
                continue
            x = result["x"]
            self.assertTrue(all(n & x.zeros == 0 and n & x.ones == x.ones for n in real))
            self.assertEqual(result["bit"],Mask(254 if any(n&1 for n in real) else 255,
                                                 int(all(n&1 for n in real))))

    def test_one_pass_inputs(self):
        for step,size in ((1,256),(2,128)):
            expected = concrete((7,9),step)
            self.assertEqual(len(expected),size)
            self.assertEqual(concrete(iter((7,9)),step),expected)
            self.assertEqual(sparse(iter((7,9)),step),sparse((7,9),step))

    def test_revisit(self):
        _,trace = sparse((7,9),1)
        self.assertEqual([v for n,v in trace if n=="bit"],["00000001","0000000?"])

    def test_start_change(self):
        self.assertEqual(merge(2,4,4,16),(2,2))
        self.assertEqual(merge(2,4,2,16),(2,4))
        self.assertEqual(starts([16,17,18,19],2),[16,18])
        with self.assertRaises(ValueError):
            starts([0,1,4,5],4)

    def test_mask_formats(self):
        def enabled(mask):
            return [g[-1] for g in inspect([16,17,18,19],2,0,20,0,20,mask)]
        for bits in product((0,1),repeat=4):
            expected = [bits[:2]==(1,1),bits[2:]==(1,1)]
            for mask in (bits,"".join(map(str,bits)),list(map(bool,bits))):
                self.assertEqual(enabled(mask),expected)
        for mask in ("10X0","111",("0","1","0","1"),[0,0,2,1]):
            with self.assertRaises(ValueError):
                enabled(mask)

    def test_independent_requirements(self):
        for n,stride,mask,expected in [
            (20,21,"1111",(False,True,True)),
            (19,20,"1110",(True,False,False)),
            (20,20,"1101",(True,True,False))]:
            row = inspect([16,17,18,19],2,0,stride,1,n,[c=="1" for c in mask])
            self.assertEqual(row[1][2:],expected)


class Edits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = [compile_input(j) for j in range(3)]

    def test_ssa_summary(self):
        for j,p in enumerate(self.inputs):
            self.assertEqual(summary(*p),j)

    def test_ranges(self):
        cfg = CASES["overlap"]
        r = Builder().build(*self.inputs[2],cfg)
        self.assertEqual(r.ranges.heads,[(0,i) for i in range(4)])
        self.assertEqual((r.site.index,r.site.previous,r.site.payload),((0,2),(0,2),(0,4)))

    def test_earlier_write_prevents_later_store(self):
        cfg = CASES["same start"]
        r = Builder().build(*self.inputs[2],cfg)
        self.assertEqual(r.plan.after,(0,4))
        failed,early = [execute(r.code,cfg,(0,0,0),3,b)[0] for b in (1,2)]
        self.assertEqual((failed.result,early.result),("bounds",2))
        self.assertEqual(failed.events,early.events)
        self.assertEqual(failed.cells,early.cells)

    def test_range_does_not_imply_reuse(self):
        for name,reuse,legal in [("overlap",False,False),("small bias",False,True),
                                 ("one trip",True,True),("separate",True,True)]:
            r = Builder().build(*self.inputs[2],CASES[name])
            self.assertEqual((r.plan.reuse,r.site.table in r.plan.omit),(reuse,legal))

    def test_independent_of_history(self):
        b = Builder()
        for j,cfg in product((2,1,0,2,0),CASES.values()):
            r = b.build(*self.inputs[j],cfg)
            fresh = Builder().build(*self.inputs[j],cfg)
            self.assertEqual(replace(r,redone=fresh.redone),fresh)

    def test_small_bias_guard(self):
        cfg = CASES["small bias"]
        p = self.inputs[2]
        r = Builder().build(*p,cfg)
        args = (CASES["overlap"],(0,0,2),2,2)
        selected,(obs,_) = dispatch(cfg,r.code,lower(p[1]),*args)
        self.assertFalse(selected)
        self.assertEqual((obs.result,obs.events),("bounds",(10,)))
        with self.assertRaisesRegex(AssertionError,"missing guard"):
            execute(r.code,*args)

    def test_stale_reuse(self):
        p = self.inputs[2]
        cfg = CASES["overlap"]
        r = Builder().build(*p,cfg)
        bad = rewrite(*p,r.site,replace(r.plan,reuse=True,omit=frozenset()))
        for bias in (1,2):
            args = (cfg,(0,0,2),2,bias)
            self.assertNotEqual(execute(bad,*args)[0],model(2,*args))

    def test_events_and_storage(self):
        for j,cfg in product(range(3),CASES.values()):
            p = self.inputs[j]
            r = Builder().build(*p,cfg)
            for indices,n,b in product(((-1,0,0),(2,0,1),(1,2,3),(0,0,2)),
                                        range(cfg.max_count+1),range(cfg.max_bias+1)):
                args = (cfg,indices,n,b)
                self.assertEqual(original(p[1],*args),model(j,*args))
                self.assertEqual(execute(r.code,*args)[0],model(j,*args))

    def test_zero_length_dst(self):
        cfg=Contract(7,0)
        r=Builder().build(*self.inputs[0],cfg)
        for n,idx,want in [(0,0,0),(1,-1,0),(1,0,"bounds")]:
            self.assertEqual(execute(r.code,cfg,(idx,0,2),n,0)[0].result,want)


class Metrics(unittest.TestCase):
    def test_next_partition(self):
        accepted = set()
        removed = {m:set() for m in ("ends","parts","best-product")}
        for a,b,goal in cases():
            key = (str(a), str(b))
            if all((x*y+1)%16 < 8 for x,y in product(a.values(),b.values())):
                accepted.add(key)
            for m,group in removed.items():
                mask = goal if m=="best-product" else predict(a,b,m)
                if discharge(transform(mask,1),8):
                    group.add(key)
        rule, representation = partition(accepted, removed)
        self.assertEqual((len(accepted),len(rule),len(representation)),(778,60,57))
        self.assertIn(("0011","0?10"),rule)
        self.assertIn(("000?","1111"),representation)
        self.assertIn(("1?1?","11?1"),representation)

    def test_missing_carry_relation(self):
        a,b=Bits(0,10),Bits(0,13)
        values = [x*y for x,y in product(a.values(),b.values())]
        prod = best(values)
        self.assertEqual(prod,Bits(0,0))
        self.assertFalse(discharge(transform(prod,1),8))
        self.assertTrue(all((z+1)%16<8 for z in values))

    def test_opportunities(self):
        totals = {}
        for m in ("old","ends","parts"):
            n = 0
            for a,b,goal in cases():
                out = predict(a,b,m)
                self.assertTrue(sound(out,goal))
                n += discharge(out,8)
            totals[m] = n
        self.assertEqual(totals,{"old":370,"ends":535,"parts":703})


if __name__=="__main__":
    unittest.main()
