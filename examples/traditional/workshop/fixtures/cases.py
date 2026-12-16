"""Public, bounded examples. A case is (name, request, expected JSON value)."""


def function(body):
    return "fn f(c: bool, x: i32) -> i32 { " + body + " }"


SHADOW = function("if c { var x: i32 = 7 outside(x) } return x")
UPDATE = function("if c { x = 7 outside(x) } return x")
INITIAL = function("if c { var x: i32 = x + 1 outside(x) } return x")
LIMIT = 2147483647


def run(name, source, condition, x, result, calls):
    # Both evaluators must match an independent prediction, including on error.
    observed = {"result": result, "calls": calls}
    return (name, {"stage": "run", "source": source, "args": [condition, x]},
            {"tree": observed, "cfg": observed})


CASES = [
    ("line", {"stage": "scan", "source": "fn f2(\n x:i32)->i32"},
     [["fn", 0, 2], ["id", 3, 5], ["(", 5, 6], ["id", 8, 9], [":", 9, 10],
      ["i32", 10, 13], [")", 13, 14], ["->", 14, 16], ["i32", 16, 19]]),
    ("keyword", {"stage": "scan", "source": "returning - 17"},
     [["id", 0, 9], ["-", 10, 11], ["num", 12, 14]]),
    ("invalid", {"stage": "scan", "source": "x @ 2"}, {"error": "lex"}),
    ("left", {"stage": "parse", "source": "x - 3 - 2"}, ["-", ["-", "x", 3], 2]),
    ("parens", {"stage": "parse", "source": "x - (3 - 2)"}, ["-", "x", ["-", 3, 2]]),
    ("multiply", {"stage": "parse", "source": "x - 3 * 2"}, ["-", "x", ["*", 3, 2]]),
    ("trailing", {"stage": "parse", "source": "x + 1 2"}, {"error": "syntax"}),
    ("binding", {"stage": "bind", "source": INITIAL}, [[34, 5], [51, 14], [65, 42], [77, 14]]),
    ("target", {"stage": "bind", "source": UPDATE}, [[34, 5], [38, 14], [52, 14], [64, 14]]),
    ("out-of-scope", {"stage": "bind", "source": function("if c { var y: i32 = 1 } return y")},
     {"error": "name"}),
    ("wrong-type", {"stage": "bind", "source": function("if x { x = 0 } return x")},
     {"error": "type"}),
    run("local", SHADOW, True, 10, 10, [7]),
    run("assign", UPDATE, True, 10, 7, [7]),
    run("skip", UPDATE, False, 10, 10, []),
    run("init", INITIAL, True, -2, -2, [-1]),
    run("untaken", INITIAL, False, LIMIT, LIMIT, []),
    run("fail-first", INITIAL, True, LIMIT, "overflow", []),
    run("fail-late", function("return outside(x) + outside(1)"), True, LIMIT,
        "overflow", [LIMIT, 1]),
]
