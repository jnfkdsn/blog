"""Run with python3 -m unittest -v test_storage. Every case starts from fresh cells."""
from itertools import product
import unittest

from toycc.interpreter import View, argument, compare
from toycc.frontend.source import compile_text
from toycc.ir import lower
from tests.test_frontend import read


def compile_both(text):
    functions, errors = compile_text(text)
    if errors:
        raise ValueError(errors)
    return functions, {k: lower.lower(v) for k, v in functions.items()}


def windows(size):
    return [(start, length) for start in range(size+1) for length in range(size-start+1)]


class Storage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code, cls.graphs = compile_both(read("views"))

    def observe(self, entry, *args):
        cells = [3, 11, 9, 5]
        inputs = [View(cells, *a) if isinstance(a, tuple) else a for a in args]
        outcome = compare(self.code, self.graphs, entry, inputs, cells)
        self.assertEqual(cells, [3, 11, 9, 5])
        return outcome

    def test_all_windows(self):
        for a, b in product(windows(4), repeat=2):
            cells = [3, 11, 9, 5]
            if a[1] < 2 or b[1] < 1:
                result = "bounds"
            else:
                result = a[0]+1 == b[0] and cells[a[0]+1] > 7
                cells[b[0]] = 7
            actual = self.observe("fell", a, b)
            self.assertIs(type(actual[0]), type(result))
            self.assertEqual(actual, (result, [], cells), (a, b))

    def test_put(self):
        for view, i in product(windows(4), (-2**31, -1, 0, 1, 2, 3, 4, 2**31-1)):
            cells = [3, 11, 9, 5]
            if i in range(view[1]):
                cells[view[0]+i] = 7
                expected = 7, [i, 7], cells
            else:
                expected = "bounds", [i], cells
            self.assertEqual(self.observe("put", view, i), expected, (view, i))

    def test_nested_store(self):
        for a, b, i in product(windows(4), windows(4), range(-1, 5)):
            cells = [3, 11, 9, 5]
            result, events = "bounds", []
            if a[1]:
                cells[a[0]] = 4
                events += [4, i]
                if i in range(a[1]):
                    events.append(0)
                    if b[1]:
                        events.append(7)
                        cells[b[0]] = 7
                        cells[a[0]+i] = 8
                        result = cells[a[0]]
            self.assertEqual(self.observe("replace", a, i, b), (result, events, cells), (a, i, b))

    def test_guard(self):
        for a, c in product(windows(4), (True, False)):
            result = False if not c else True if a[1] else "bounds"
            self.assertEqual(self.observe("guarded", a, c),
                             (result, [0] if c else [], [3, 11, 9, 5]))
        empty = []
        self.assertEqual(compare(self.code, self.graphs, "guarded", [View(empty, 0, 0), False], empty),
                         (False, [], []))

    def test_must_capture_load_before_a_call(self):
        src = read("views") + """
        fn capture(a:[i32])->i32 { return first(a[0], put(a,0)) }
        fn first(x:i32,y:i32)->i32 { return x }"""
        cells = [11]
        self.assertEqual(compare(*compile_both(src), "capture", [View(cells, 0, 1)], cells),
                         (11, [0, 7], [7]))

    def test_overflow_and_errors_keep_prior_effects(self):
        for body, error, calls in [
                ("a[1] = outside(2) + 2147483647", "overflow", [1, 2]),
                ("a[outside(1) + 2147483647] = outside(3)", "overflow", [1, 1]),
                ("a[2] = outside(2) + 2147483647", "bounds", [1]),
                ("a[0] = outside(3) + a[-1]", "bounds", [1, 3])]:
            src = "fn f(a:[i32])->i32 {a[1]=outside(1) " + body + " return 0}"
            cells = [3, 11, 9, 5]
            result = compare(*compile_both(src), "f", [View(cells, 0, 2)], cells)
            self.assertEqual(result, (error, calls, [3, 1, 9, 5]))

    def test_iteration_and_recursive_view(self):
        src = """
        fn walk(a:[i32], n:i32)->i32 {
            if n < 1 { return 0 }
            a[n-1] = a[n-1]+1
            return walk(a,n-1)+a[n-1]
        }
        fn scan(a:[i32], n:i32)->i32 {
            var i:i32=0
            while i<n {
                a[i] = a[i]+outside(i)
                i=i+1
            }
            return walk(a,n)
        }"""
        cells = [3, 11, 9, 5]
        args = [View(cells, 1, 2), 2]
        self.assertEqual(compare(*compile_both(src), "scan", args, cells),
                         (23, [0, 1], [3, 12, 11, 5]))

    def test_faults_that_return_the_same_value(self):
        # Delaying the check changes only the log on an out-of-bounds assignment.
        cells = [3, 11, 9, 5]
        a = View(cells, 0, 2)
        block = self.graphs["put"]["A"].copy()
        block[1], block[2] = block[2], block[1]
        bad = {"put": {"A": block}}
        lower.check(bad["put"])
        with self.assertRaises(AssertionError):
            compare(self.code, bad, "put", [a, 3], cells)
        # Removing a write to a different cell changes only the final array.
        block = [i for i in self.graphs["fell"]["A"] if i[0] != "store"]
        bad = {"fell": {"A": block}}
        lower.check(bad["fell"])
        with self.assertRaises(AssertionError):
            compare(self.code, bad, "fell", [a, a], cells)

    def test_fault_reusing_loaded_value(self):
        block = self.graphs["fell"]["A"].copy()
        first, last = [i for i, inst in enumerate(block) if inst[0] == "load"]
        block[last] = ("set", block[last][1], block[first][1])
        bad = {"fell": {"A": block}}
        lower.check(bad["fell"])
        cells = [3, 11, 9, 5]
        a = View(cells, 0, 2)
        self.assertEqual(compare(self.code, bad, "fell", [a, a], cells),
                         (False, [], [7, 11, 9, 5]))
        with self.assertRaises(AssertionError):
            compare(self.code, bad, "fell", [a, View(cells, 1, 2)], cells)

    def test_host(self):
        for text in ("-1:1", "4:1", "0:-1", "1", "0:1:2", "1:", "0:2147483648"):
            with self.assertRaises(ValueError):
                argument("[i32]", text, [3, 11, 9, 5])
        with self.assertRaises(ValueError):
            argument("[i32]", "0:0", None)

    def test_static_errors(self):
        for body, span in [("return x[0]", "x"), ("return a[true]", "true"),
                           ("a[0]=false return 1", "false"), ("return a", "a"),
                           ("a=a return 0", "a"), ("return a[0", "}"),
                           ("return f(x,x)", "x"), ("a[0] return 1", "return")]:
            src = "fn f(a:[i32], x:i32)->i32 {" + body + "}"
            functions, errors = compile_text(src)
            self.assertFalse(functions)
            self.assertEqual(src[errors[0].start:errors[0].end], span)
        for src in ("fn f(a:[bool])->i32{return 1}", "fn f(a:[i32])->[i32]{return a}",
                    "fn f(a:[i32])->i32{var b:[i32]=a return b[0]}"):
            self.assertTrue(compile_text(src)[1])


if __name__ == "__main__":
    unittest.main()
