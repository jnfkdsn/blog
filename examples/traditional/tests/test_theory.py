"""Small independent checks of the examples in the two proofs."""
from collections import defaultdict
from itertools import product
import unittest

from experiments.parsing.assignment import check, merge
from experiments.parsing.lr import Table, EXPR


class Theory(unittest.TestCase):
    def test_valid_items(self):
        # Enumerate rightmost derivations of a finite language (including epsilon).
        # A has two different right contexts; B is nullable.
        table = Table(["S A B", "S a A", "A x", "A", "B y", "B"], "lr0")
        witnesses = defaultdict(set)
        todo = [("Start",)]
        while todo:
            row = todo.pop()
            pos = next((i for i in reversed(range(len(row)))
                        if row[i] in table.g.variables), None)
            if pos is None:
                continue
            for rule in table.g.by_head[row[pos]]:
                body = table.g.rules[rule][1]
                for dot in range(len(body)+1):
                    witnesses[row[:pos]+body[:dot]].add((rule, dot, None))
                todo.append(row[:pos]+body+row[pos+1:])
        # Traverse the actual automaton without reading the grammar's productions.
        seen = {}
        todo = [((), 0)]
        while todo:
            prefix, state = todo.pop()
            self.assertIn(prefix, witnesses)
            seen[prefix] = table.states[state]
            for (s, sym), dest in table.goto.items():
                if s == state:
                    todo.append((prefix+(sym,), dest))
            for (s, sym), actions in table.action.items():
                if s == state:
                    todo += [(prefix+(sym,), t) for op, t in actions if op == "s"]
        self.assertEqual(witnesses, seen)

    def test_stack(self):
        table = Table(EXPR, "slr")
        self.assertEqual(table.goto[4, "T"], 6)
        self.assertEqual(table.states[6], {(1, 3, None), (3, 1, None)})
        for s in (2, 6):
            self.assertEqual(table.action[s, "*"], {("s", 5)})

    def test_must(self):
        stop, write = [("return",)], [("write", "y")]
        self.assertIsNone(merge(None, None))
        for a, b in product((stop, write, []), repeat=2):
            tail = [("if", a, b), ("read", "y")]
            if [] in (a, b):
                with self.assertRaisesRegex(ValueError, "uninitialized"):
                    check(tail)
            else:
                self.assertEqual(check(tail), None if a == b == stop else {"y"})
        with self.assertRaisesRegex(ValueError, "uninitialized"):
            check([("while", write), ("read", "y")])
        with self.assertRaisesRegex(ValueError, "uninitialized"):
            check([("while", [("read", "y")]+write)])


if __name__ == "__main__":
    unittest.main()
