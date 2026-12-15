"""Cross-check the static rules and two executions, including calls that fail."""
import unittest

from frontend import compile_text, Source
from test_frontend import read
import tree
import lower
import paths


class Semantics(unittest.TestCase):
    def execute(self, text, entry, inputs, result, events):
        functions, errors = compile_text(text)
        self.assertFalse(errors, errors)
        graphs = {k: lower.lower(v) for k, v in functions.items()}
        args = {f"v{i}": v for i, v in enumerate(inputs)}
        for value, calls in (tree.run(functions[entry], *inputs, functions=functions),
                             paths.run(graphs[entry], functions=graphs, **args)[:2]):
            self.assertIs(type(value), type(result))
            self.assertEqual((value, calls), (result, events))

    def reject(self, src, what, span):
        functions, errors = compile_text(src)
        self.assertFalse(functions)
        self.assertEqual(len(errors), 1, errors)
        d = errors[0]
        self.assertIn(what, d.message, Source(src).diagnostic(d))
        self.assertEqual(src[d.start:d.end], span)

    def test_mutual_recursion(self):
        for n in range(20):
            calls = list(range(n, -1, -1))
            self.execute(read("parity"), "score", [n], -n if n % 2 else n, calls)
            self.execute(read("parity"), "even", [n], n % 2 == 0, calls)

    def test_frames(self):
        self.execute("""fn sum(n:i32)->i32 {
            if n < 1 {return 0}
            return sum(n-1) + outside(n)
        }""", "sum", [4], 10, [1, 2, 3, 4])
        self.execute("""fn f(x:i32)->i32 {g(x) return x}
                        fn g(x:i32)->bool {x=0 return outside(x)>0}""", "f", [8], 8, [0])

    def test_evaluation_order(self):
        src = """fn f(c:bool)->i32 {
                    return g(outside(1), c && yes(), outside(3))
                 }
                 fn g(a:i32, b:bool, d:i32)->i32 {
                    if b {return outside(a+d)} else {return a}
                 }
                 fn yes()->bool {return outside(2)>0}"""
        self.execute(src, "f", [True], 4, [1, 2, 3, 4])
        self.execute(src, "f", [False], 1, [1, 3])
        bad = src.replace("outside(2)>0", "outside(2)+2147483647>0")
        self.execute(bad, "f", [True], "overflow", [1, 2])
        self.execute(bad, "f", [False], 1, [1, 3])

    def test_namespaces(self):
        self.execute("""fn f()->i32 {var g:i32 = g() return g+g()}
                        fn g()->i32 {return 3}""", "f", [], 6, [])

    def test_signatures(self):
        self.reject("fn f(a:i32,a:bool)->i32{return 1}", "形参名", "a")
        self.reject("fn f()->bool{return true} fn f()->i32{return 1}", "函数名", "f")
        self.reject("extern fn g()->i32", "outside", "extern fn g()->i32")
        self.reject("fn outside()->bool{return true}", "宿主", "outside")
        self.reject("fn f()->i32{return nope(0)}", "unknown function", "nope")
        self.reject("fn f()->i32{return f(1)}", "expects 0", "f(1)")
        self.reject("fn f(x:i32)->i32{return f(false)}", "expected i32", "false")
        self.reject("fn f()->bool{return 0}", "expected bool", "0")
        self.reject("fn f()->i32{var x:i32=x return x}", "unknown name", "x")

    def test_fallthrough(self):
        for body in ("", "if true {return 1}", "while true {return 0}",
                     "while true {if false {continue} else {break}}"):
            self.reject("fn f()->i32{" + body + "}", "missing return", "}")
        self.reject("fn f()->i32{return 0 return true}", "expected i32", "true")
        self.execute("fn f()->bool{if true {return false} else {return true}}",
                     "f", [], False, [])


if __name__ == "__main__":
    unittest.main()
