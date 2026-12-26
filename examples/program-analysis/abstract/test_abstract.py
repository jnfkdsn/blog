"""Regression tests for the worked examples only."""
import unittest
from itertools import product
from math import inf
from pathlib import Path
import json

import checker as c
import domains as d
import relations as rel
import partition as p
import words as w
import loop
import compare


class Candidates(unittest.TestCase):
    def test_certificates(self):
        root = Path(__file__).with_name("inputs")
        for name,reason in [("missing","E->H"), ("true","B->H i=9 gives 13"),
                           ("interval","R->bounds"), ("top","R->bounds"), ("stride","")]:
            errors=c.check(json.loads((root/(name+".json")).read_text()))
            if reason:
                self.assertIn(reason, errors[0])
            else:
                self.assertEqual(errors, [])

    def test_formats(self):
        for a in [False,[True,None],[1,2,3],[0,1,0,0],[0,1,False,2]]:
            with self.assertRaises(ValueError):
                c.decode(a)
        self.assertIsNone(c.choose(c.decode([])))

    def test_edges_against_enumeration(self):
        sources = [c.decode([l,h,r,m]) for l,h in [(-8,7),(0,0),(3,7),(2,1)]
                   for m in range(1,6) for r in range(m)]
        for a,b,k in product(sources,sources,(-3,0,2)):
            bad = {x for x in range(-5,7) if c.member(x,a) and not c.member(x+k,b)}
            found = c.violation(a,b,k,-5,6)
            if bad:
                self.assertIn(found,bad)
            else:
                self.assertIsNone(found)

    def test_unbounded(self):
        even=c.decode([None,None,0,2])
        four=c.decode([None,None,0,4])
        self.assertIsNone(c.violation(four,even,-2))
        for lo,hi in [(None,None),(None,-4),(4,None)]:
            v=c.violation(even,four,0,lo,hi)
            self.assertTrue(c.member(v,even) and not c.member(v,four))
        self.assertGreater(c.violation(even,c.decode([None,10**60])),10**60)

    def test_solved(self):
        for product_domain in (True,False):
            answer=loop.worklist(loop.Loop(product_domain)).values
            self.assertEqual(not c.check(loop.certificate(answer,product_domain)),product_domain)
        self.assertEqual([h for _,h in loop.heads()], [0,4,8,12,13])
        self.assertEqual(loop.heads(delay=0,thresholds=[12])[-1],(0,inf))
        self.assertEqual(loop.heads(delay=0,thresholds=[12,13])[-1],(0,13))
        with self.assertRaises(RuntimeError):
            loop.heads(limit=None)
        for before,after in [((0,16),(0,16)), ((0,inf),(0,13))]:
            self.assertEqual(d.narrow(before,loop.next_head(before,10)),after)


class Comparisons(unittest.TestCase):
    def test_paths_before_and_after_join(self):
        rows = compare.layers()
        self.assertEqual(rows["C"], {"H": {0, 4, 8, 12}, "B": {0, 4, 8}, "R": {12}})
        self.assertEqual(rows["alpha(C)"], {"H": (0, 12), "B": (0, 8), "R": (12, 12)})
        self.assertEqual(rows["MOP"], rows["alpha(C)"])
        self.assertEqual(rows["MFP"], {"H": (0, 13), "B": (0, 9), "R": (10, 13)})
        self.assertEqual(rows["U"], {"H": (0, inf), "B": (0, 9), "R": (10, inf)})
        system = loop.Loop()
        self.assertEqual(system.rhs("B", rows["MOP"]), (0, 9))
        self.assertEqual(system.rhs("H", rows["U"]), (0, 13))
        for p in system.order:
            self.assertEqual(system.rhs(p, rows["MFP"]), rows["MFP"][p])

    def test_reduction_changes_the_back_edge(self):
        runs = compare.products()
        self.assertEqual(runs["interval"], {"H": (0, 16), "B": (0, 6), "R": (7, 16)})
        self.assertEqual(runs["congruence"], dict.fromkeys(loop.Loop.order, d.Class(0, 4)))
        for name in ("after", "product"):
            self.assertEqual(compare.members(runs[name]["B"]), [0, 4])
        self.assertEqual(compare.members(runs["after"]["R"]), [8, 12, 16])
        self.assertEqual(compare.members(runs["product"]["R"]), [8, 12])
        self.assertEqual(compare.members(runs["product"]["H"]), [0, 4, 8, 12])
        for name in ("interval", "congruence", "product"):
            system = compare.DoubleLoop(name)
            for p in system.order:
                self.assertEqual(system.rhs(p, runs[name]), runs[name][p])
        for p, values in compare.collect(7, 2).items():
            self.assertTrue(values <= set(compare.members(runs["product"][p])))


class Numeric(unittest.TestCase):
    def test_arbitrary_precision(self):
        m=10**400
        self.assertEqual(d.plus((0,inf),(m,m)),(m,inf))
        self.assertEqual(d.plus((-m,-m),(-inf,0)),(-inf,-m))
        s=rel.State("xy",[("O","x",m),("x","y",1)])
        self.assertEqual(s.d["O","y"],m+1)
        self.assertEqual(s.d["y","x"],inf)

    def test_reuse_thresholds(self):
        args=((-3,2),(-5,4))
        self.assertEqual(d.widen(*args,iter([-6,5])),(-6,5))
        self.assertEqual(loop.heads(delay=0,thresholds=iter([12,13])),[(0,0),(0,12),(0,13)])

    def test_intervals(self):
        self.assertEqual(d.times((-2,3),(-2,3)),(-6,9))
        self.assertIsNone(d.meet((-inf,-2),(1,inf)))
        self.assertIsNone(d.plus(None,(0,0)))
        self.assertEqual(d.widen((-3,2),(-5,4),(-6,5)),(-6,5))

    def test_congruences(self):
        classes=[d.Class(r,m) for r in range(-3,4) for m in range(7)]
        for a,b in product(classes,repeat=2):
            union=d.class_join(a,b)
            both=d.class_meet(a,b)
            for x in range(-15,16):
                if a.has(x) or b.has(x):
                    self.assertTrue(union.has(x))
                self.assertEqual(both is not None and both.has(x), a.has(x) and b.has(x))
        self.assertEqual(d.class_join(d.Class(0,0),d.Class(4,0)),d.Class(0,4))
        self.assertEqual(d.class_meet(d.Class(1,4),d.Class(3,6)),d.Class(9,12))
        self.assertEqual(d.Class(0,4).affine(4,4104),d.Class(8,16))

    def test_reduction_preserves_members(self):
        for l,h,r,m in product(range(-6,4),range(-4,8),range(-2,3),range(6)):
            a=d.Class(r,m)
            x=d.reduced(d.interval(l,h),a)
            points=[v for v in range(l,h+1) if a.has(v)]
            if not points:
                self.assertIsNone(x)
                continue
            self.assertEqual(x[0],(points[0],points[-1]))
            self.assertEqual([v for v in range(l,h+1) if x[1].has(v)],points)
            self.assertEqual(x,d.reduced(*x))


class Relations(unittest.TestCase):
    def setUp(self):
        self.a=rel.State("zyx",[("z","y",2),("y","x",3)])

    def test_cycle(self):
        self.assertEqual(self.a.d["z","x"],5)
        self.assertTrue(self.a.with_guard("x","z",-5).accepts(z=0,y=2,x=5))
        with self.assertRaises(rel.NegativeCycle) as failure:
            self.a.with_guard("x","z",-6)
        cycle=failure.exception.edges
        self.assertEqual(sum(e[2] for e in cycle),-1)
        self.assertEqual({e[:2] for e in cycle},{("z","y"),("y","x"),("x","z")})

    def test_forget_and_assign(self):
        self.assertEqual(self.a.forget("y").edges(),[("z","x",5)])
        new=self.a.assign("y","z",1)
        moved=self.a.assign("y","y",1)
        for z,y,x in product(range(-3,5),repeat=3):
            self.assertEqual(new.accepts(z=z,y=y,x=x),x-z<=5 and y==z+1)
            self.assertEqual(moved.accepts(z=z,y=y,x=x),self.a.accepts(z=z,y=y-1,x=x))
        self.assertEqual(self.a.assign("x","O",-3).d["O","x"],-3)

    def test_history(self):
        closed=rel.alternating(20,True)
        raw=rel.alternating(20,False)
        self.assertEqual([b for _,b in closed],[(k//2+1,(k+1)//2) for k in range(1,21)])
        self.assertEqual(raw[1:], [((inf,inf),(inf,inf))]*19)
        self.assertEqual(closed[0], raw[0])
        self.assertEqual(closed[1][1], (2, 1))
        self.assertEqual(raw[1][1], (inf, inf))

    def test_join(self):
        b=rel.State("zyx",[("z","y",4),("y","x",1)])
        joined=self.a.join(b)
        self.assertEqual(joined.d["z","x"],5)
        self.assertTrue(joined.accepts(z=0,y=3,x=5))
        self.assertFalse(self.a.accepts(z=0,y=3,x=5) or b.accepts(z=0,y=3,x=5))

    def test_shapes(self):
        for name,pts in p.CASES.items():
            for mode in p.MODES:
                self.assertLessEqual(set(pts),p.cover(pts,mode))
            n,total,bad=p.summary(pts,"hull",lambda i,v:0)
            self.assertEqual((total,len(bad)),{"A":(2,0),"B":(11,9),"C":(5,3)}[name])
        self.assertEqual(p.summary(p.choices(),"box",lambda i,v:i%2),(2,6,[]))
        self.assertEqual(p.summary(p.choices(),"hull",lambda i,v:i//2),(2,3,[]))


class Machine(unittest.TestCase):
    def test_loop(self):
        for model,answer in [("integer",("exit",256,64)),("checked",("overflow",252,64)),
                             ("wrap",("repeat",0,64))]:
            self.assertEqual(w.run(252,model),("exit",252,63))
            self.assertEqual(w.run(253,model),answer)

    def test_masks(self):
        all_bits=w.families(4)
        self.assertEqual(len(all_bits),81)
        for a in all_bits:
            for k in range(4):
                self.assertEqual(a.shl(k),w.best(x<<k for x in a.values()))
            with self.assertRaises(ValueError):
                a.shl(4)
        with self.assertRaises(ValueError):
            w.Bits(1,1)
        self.assertIsNone(w.Bits(1,0).meet(w.Bits(0,1)))
        self.assertEqual(str(w.best(x*x for x in range(16))),"??0?")

    def test_validation_runs_even_with_optimization(self):
        from unittest.mock import patch
        with patch.object(w, "add", return_value=w.Bits(0,0)):
            with self.assertRaisesRegex(AssertionError,"addition"):
                w.study()
        with patch.object(w,"mul_rules",return_value=(w.Bits(0,1),)*3):
            with self.assertRaisesRegex(AssertionError,"unsound"):
                w.study()

    def test_arithmetic(self):
        self.assertEqual(w.study(),([5044,796,5562,10657],[2792,1733,2973,6561],29))


if __name__=="__main__":
    unittest.main()
