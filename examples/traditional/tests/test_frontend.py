"""Independent small oracles for the first frontend. Python 3.9+, no packages."""
from itertools import product
from pathlib import Path
import re
import unittest

from toycc.frontend.automata import NFA, KEYWORDS, MARKS, RULES, seq, star, scan
from experiments.parsing.grammar import Grammar, ARGS
from experiments.parsing.lr import Table, EXPR, AMBIG, RECOVER, ASSIGN, MERGE
from toycc.frontend.syntax import Parser
from toycc.frontend.source import Source, compile_text
from experiments.control_flow import inputs
from toycc.frontend import tree
from toycc.ir import lower
from toycc.ir import paths

HERE = Path(__file__).resolve().parents[1]


def read(name):
    return (HERE / "programs" / (name + ".toy")).read_text(encoding="utf-8")


def function(body):
    return "fn f(c: bool, x: i32) -> i32 {\n" + body + "\n}"


class Lexer(unittest.TestCase):
    def test_longest(self):
        labels = [(s, re.compile(re.escape(s))) for s in KEYWORDS + MARKS]
        labels.extend([("id", re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*")),
                       ("num", re.compile("[0-9]+")), ("space", re.compile(r"[ \t\r\n]+"))])
        # Try every prefix, starting with the longest. No automaton or token loop.
        dfa = NFA(RULES).dfa()
        small = dfa.minimize()
        for text in KEYWORDS + [w+"1" for w in KEYWORDS] + MARKS + [
                "".join(s) for n in range(5) for s in product("if0->& ", repeat=n)]:
            expected = next(((i, k) for i in range(len(text), 0, -1)
                             for k, r in labels if r.fullmatch(text[:i])), None)
            self.assertEqual(dfa.match(text, 0), expected)
            self.assertEqual(small.match(text, 0), expected)

    def test_rollback_and_epsilon(self):
        dfa = NFA([("A", "a"), ("LONG", seq("a", star("b"), "c")), ("B", "b")]).dfa()
        self.assertEqual(dfa.match("abb", 0), (1, "A"))
        self.assertEqual(dfa.match("abbc", 0), (4, "LONG"))
        with self.assertRaisesRegex(ValueError, "empty token"):
            NFA([("empty", star("x"))]).dfa()

    def test_offsets(self):
        text = "\tif ifx\r\n中 & && 5"
        self.assertEqual([(t.kind, t.start, t.end) for t in scan(text)],
                         [("if", 1, 3), ("id", 4, 7), ("bad", 9, 10), ("bad", 11, 12),
                          ("&&", 13, 15), ("num", 16, 17), ("$", 17, 17)])


class Frontend(unittest.TestCase):
    def bind(self, text):
        functions, errors = compile_text(text)
        self.assertFalse(errors)
        return functions

    def check(self, text, c, x, expected):
        code = self.bind(function(text))["f"]
        self.assertEqual(tree.run(code, c, x), expected)
        self.assertEqual(paths.run(lower.lower(code), v0=c, v1=x)[:2], expected)

    def test_original_trees(self):
        for file, expected in [("shadow", inputs.source((3, "var", "x", 7))),
                               ("update", inputs.source((3, "assign", "x", 7))),
                               ("loops", inputs.SCAN)]:
            name = file if file != "loops" else "scan"
            got = self.bind(read(file))[name]
            self.assertEqual(got, tree.bind(expected))
            self.assertEqual(lower.lower(got), lower.lower(tree.bind(expected)))
        code = self.bind(read("shadow"))["shadow"]
        self.assertEqual(code[0].args[1][1].args[0].args[0].span, (86, 87))
        self.assertEqual(code[1].args[0].span, (106, 107))

    def test_precedence(self):
        funcs = self.bind(read("expressions"))
        for name, expected in {"left": (5, []), "right": (9, []), "product": (4, []),
                               "effects": (-10, [10, 2, 3, 4])}.items():
            code = funcs[name]
            self.assertEqual(tree.run(code, True, 10), expected)
            self.assertEqual(paths.run(lower.lower(code), v0=True, v1=10)[:2], expected)
        self.assertEqual(tree.run(funcs["effects"], False, 10), (0, []))
        self.check("return -x*-2+1", False, 5, (11, []))
        self.check("return 4 -\n 3 - 2", True, 10, (-1, []))
        self.check("return -2147483648", False, 0, (-2**31, []))
        self.check("return outside(3) - (x * 2)", True, 2**30, ("overflow", [3]))
        self.check("return -x", True, -2**31, ("overflow", []))

    def test_blocks_and_calls(self):
        self.check("if c { var x:i32=x+1 outside(x) } else { x=0 } return x",
                   True, 10, (10, [11]))
        self.check("var b:bool=c||false && outside(1)>0 if b {return 1} return 0",
                   False, 10, (0, []))
        self.check("var ifx:i32=1 ifx=ifx+1 return outside(outside(ifx))",
                   False, 10, (2, [2, 2]))
        src = "extern fn outside(v:i32)->i32\n" + read("branches")
        self.assertEqual(set(self.bind(src)), {"early", "choose", "count"})
        p = Parser("fn f()->bool {return g(1, h(), false)}")
        p.file()
        self.assertFalse(p.errors)
        self.assertFalse(compile_text("fn f()->bool {return true}")[1])

    def test_recovery(self):
        text = read("errors")
        parser = Parser(text)
        block = parser.file().children[0].children[-1]
        self.assertEqual([n.kind for n in block.children], ["if", "return"])
        self.assertEqual([n.kind for n in block.children[0].children[1].children], ["error"]*2)
        self.assertEqual([(d.start, d.end) for d in parser.errors], [(73, 74), (95, 96)])
        self.assertEqual(compile_text(text), ({}, parser.errors))
        more = function("if c { x = } return )")
        self.assertEqual([more[d.start:d.end] for d in compile_text(more)[1]], ["}", ")"])
        text = function("if c { x = + { if c { x=0 } } } return x")
        parser = Parser(text)
        block = parser.file().children[0].children[-1]
        self.assertEqual([n.kind for n in block.children], ["if", "return"])
        self.assertEqual(len(parser.errors), 1)

    def test_diagnostics(self):
        for src, underlined in [
            ("if x+1 {return 0}", "x+1"), ("if c { outside(c) }", "c"),
            ("x = z", "z"), ("unknown = 1", "unknown"), ("break", "break"),
            ("var x:i32=4", "x"), ("return 2147483648", "2147483648"),
            ("return 123" + "0"*5000, "123" + "0"*5000), ("return &", "&"),
            ("return 1 2", "2"), ("return outside(1,)", ")"),
            ("return outside()", "outside()"), ("return 1 < 2 < 3", "1 < 2"),
        ]:
            text = function(src)
            functions, problems = compile_text(text)
            self.assertFalse(functions)
            self.assertEqual(len(problems), 1, problems)
            d = problems[0]
            self.assertEqual(text[d.start:d.end], underlined)
        text = function("return x")[:-1]
        error = compile_text(text)[1][0]
        self.assertEqual(error.start, error.end)
        self.assertIn("3:1", Source(text).diagnostic(error))

    def test_truncated(self):
        text = read("branches")
        for n in range(len(text)+1):
            parser = Parser(text[:n])
            parser.file()
            self.assertEqual(parser.current.kind, "$")
        errors = compile_text(function("if c { return 1 }"))[1]
        self.assertIn("missing return", errors[0].message)
        with self.assertRaisesRegex(ValueError, "missing return"):
            lower.lower(tree.bind([(1, "if", "c", [(1, "return", 1)])]))


class Tables(unittest.TestCase):
    def test_ll(self):
        g = Grammar(ARGS)
        self.assertEqual(g.nullable, {"Args", "Tail"})
        self.assertEqual(g.follow["Tail"], {")"})
        self.assertEqual(g.predict()[("Args", ")")], {2})
        self.assertEqual(Grammar(["S A id", "A id", "A"]).predict()["A", "id"], {1, 2})
        g = Grammar(["S A B C", "A", "B", "C", "C x"])
        self.assertEqual(g.follow["A"], {"x", "$"})
        self.assertEqual(g.first["S"], {"x"})
        self.assertIn("S", g.nullable)

    def test_lr(self):
        for rules, counts in [(EXPR, [2, 0, 0, 0]), (ASSIGN, [1, 1, 0, 0]),
                              (MERGE, [6, 2, 0, 2]), (AMBIG, [1, 1, 1, 1])]:
            self.assertEqual([len(Table(rules, m).conflicts)
                              for m in ("lr0", "slr", "lr1", "lalr")], counts)
        table = Table(["S A B", "A", "B b", "B"], "lr1")
        for word in ("", "b"):
            self.assertEqual(list(table.trace(word))[-1][-1], "acc")
        self.assertEqual(list(Table(RECOVER, "slr").trace("i-*i;i;", True))[-1][-1], "recovered")

    def test_lalr_transitions_with_and_without_assertions(self):
        import subprocess
        import sys
        check = """from experiments.parsing.lr import Table, EXPR
t = Table(EXPR, 'lalr')
print(len(t.goto), *(list(t.trace(word))[-1][-1] for word in ('i', 'i-i*i', 'i-*i')))
"""
        for flags in ([], ["-O"]):
            out = subprocess.check_output([sys.executable, "-B", *flags, "-c", check],
                                          cwd=HERE, text=True)
            self.assertEqual(out.strip(), "3 acc acc error")

    def test_language(self):
        # All strings up to length 6, including malformed ones.
        table = Table(EXPR, "slr")
        for n in range(7):
            for symbols in product("i-*", repeat=n):
                s = "".join(symbols)
                self.assertEqual(list(table.trace(s))[-1][-1] == "acc",
                                 bool(re.fullmatch(r"i([-*]i)*", s)), s)

    def test_trees(self):
        # Reconstruct a tree from LR reductions and compare with Pratt, not just evaluation.
        table = Table(EXPR, "slr")
        for n in range(7):
            for ops in product("-*", repeat=n):
                s = "i" + "".join(op+"i" for op in ops)
                output = []
                names = iter("abcdefg")
                values = []
                for _, _, pending, action in table.trace(s):
                    if action.startswith("s"):
                        token = next(names) if pending[0] == "i" else pending[0]
                        output.append(token)
                        values.append(token)
                    elif action in ("r1", "r3"):
                        a, op, b = values[-3:]
                        values[-3:] = [(op, a, b)]
                def shape(node):
                    return node.text if node.kind == "id" else (node.kind, *map(shape, node.children))
                p = Parser("".join(output))
                self.assertEqual([shape(p.expr())], values)
                self.assertEqual(p.current.kind, "$")


if __name__ == "__main__":
    unittest.main()
