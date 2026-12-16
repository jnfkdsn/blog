"""Recursive descent and Pratt parsing. Offsets count code points in the original text."""
from dataclasses import dataclass
from toycc.frontend.automata import scan


@dataclass(frozen=True)
class Ast:
    kind: str
    start: int
    end: int
    children: tuple = ()
    text: str = ""

    def show(self, padding=""):
        label = self.kind + (" " + self.text if self.text and self.text != self.kind else "")
        lines = [f"{padding}{label} [{self.start},{self.end})"]
        for child in self.children:
            lines.append(child.show(padding + "  "))
        return "\n".join(lines)


@dataclass(frozen=True)
class Diagnostic:
    start: int
    end: int
    message: str


class Mismatch(Exception):
    pass


# (left binding power, minimum allowed on the right)
POWER = {"||": (10, 11), "&&": (20, 21), "<": (30, 31), ">": (30, 31),
         "+": (40, 41), "-": (40, 41), "*": (50, 51)}
STATEMENTS = {"if", "while", "var", "return", "break", "continue"}


class Parser:
    def __init__(self, text):
        self.tokens = list(scan(text))
        self.errors = []
        self.i = 0

    @property
    def current(self):
        return self.tokens[self.i]

    def fail(self, message):
        t = self.current
        if t.kind == "bad":
            message = f"无法识别字符 {t.text!r}"
        self.errors.append(Diagnostic(t.start, t.end, message))
        raise Mismatch

    def take(self, kind):
        if self.current.kind != kind:
            self.fail(f"需要 {kind}")
        t = self.current
        self.i += 1
        return t

    def leaf(self, kind):
        t = self.take(kind)
        return Ast(kind, t.start, t.end, text=t.text)

    def finish(self, kind, start, *children):
        return Ast(kind, start, self.tokens[self.i-1].end, children)

    def type_name(self):
        if self.current.kind not in ("i32", "bool"):
            self.fail("需要类型 i32 或 bool")
        return self.leaf(self.current.kind)

    def parameter(self):
        name = self.leaf("id")
        self.take(":")
        if self.current.kind == "[":
            start = self.take("[").start
            self.take("i32")
            ty = Ast("view", start, self.take("]").end, text="[i32]")
        else:
            ty = self.type_name()
        return self.finish("param", name.start, name, ty)

    def parens(self, item):
        self.take("(")
        items = []
        if self.current.kind != ")":
            items.append(item())
            while self.current.kind == ",":
                self.take(",")
                items.append(item())
        self.take(")")
        return items

    def file(self):
        functions = []
        while self.current.kind != "$":
            start = self.current.start
            try:
                external = self.current.kind == "extern"
                if external:
                    self.take("extern")
                self.take("fn")
                name = self.leaf("id")
                params = self.parens(self.parameter)
                self.take("->")
                result = self.type_name()
                if external:
                    functions.append(self.finish("extern", start, name, *params, result))
                else:
                    body = self.block()
                    functions.append(self.finish("fn", start, name, *params, result, body))
            except Mismatch:
                # Restart at a top-level declaration. Always make progress.
                if self.current.start == start:
                    self.i += 1
                while self.current.kind not in ("fn", "extern", "$"):
                    self.i += 1
        return Ast("file", 0, self.current.end, tuple(functions))

    def block(self):
        start = self.take("{").start
        items = []
        while self.current.kind not in ("}", "$", "else", "fn", "extern"):
            begin = self.i
            try:
                items.append(self.statement())
            except Mismatch:
                self.synchronize(begin)
                items.append(self.finish("error", self.tokens[begin].start))
        self.take("}")
        return self.finish("block", start, *items)

    def synchronize(self, begin):
        # Stay in this block. Skip an unparsed nested block as one unit.
        if self.i == begin and self.current.kind != "{":
            self.i += 1
        depth = 0
        while self.current.kind != "$":
            k = self.current.kind
            if depth == 0:
                if k in STATEMENTS or k in ("}", "else", "extern", "fn"):
                    return
                if k == "id" and self.tokens[self.i+1].kind in ("=", "(", "["):
                    return
            if k == "{":
                depth += 1
            elif k == "}":
                depth -= 1
            self.i += 1

    def statement(self):
        k, start = self.current.kind, self.current.start
        if k == "var":
            self.take("var")
            name = self.leaf("id")
            self.take(":")
            ty = self.type_name()
            self.take("=")
            return self.finish(k, start, name, ty, self.expr())
        if k == "id":
            name = self.leaf("id")
            if self.current.kind == "[":
                target = self.element(name)
                self.take("=")
                return self.finish("store", start, target, self.expr())
            if self.current.kind == "=":
                self.take("=")
                return self.finish("assign", start, name, self.expr())
            if self.current.kind == "(":
                return self.finish("discard", start, self.call(name))
            self.fail("语句开头的名字后需要 =、[ 或 (")
        if k in ("if", "while"):
            self.take(k)
            parts = [self.expr(), self.block()]
            if k == "if" and self.current.kind == "else":
                self.take("else")
                parts.append(self.block())
            return self.finish(k, start, *parts)
        if k in ("break", "continue", "return"):
            self.take(k)
            if k == "return":
                return self.finish(k, start, self.expr())
            return self.finish(k, start)
        self.fail("需要一条语句")

    def call(self, name):
        args = self.parens(self.expr)
        return self.finish("call", name.start, name, *args)

    def element(self, name):
        self.take("[")
        index = self.expr()
        self.take("]")
        return self.finish("element", name.start, name, index)

    def prefix(self):
        k, start = self.current.kind, self.current.start
        if k == "id":
            name = self.leaf("id")
            if self.current.kind == "[":
                return self.element(name)
            return self.call(name) if self.current.kind == "(" else name
        if k in ("num", "true", "false"):
            return self.leaf(k)
        if k == "-":
            self.take("-")
            return self.finish("neg", start, self.expr(60))
        if k == "(":
            self.take("(")
            inner = self.expr()
            self.take(")")
            return self.finish("group", start, inner)
        self.fail("需要表达式")

    def expr(self, minimum=0):
        left = self.prefix()
        while self.current.kind in POWER:
            op = self.current.kind
            lbp, rbp = POWER[op]
            if lbp < minimum:
                break
            self.take(op)
            right = self.expr(rbp)
            left = self.finish(op, left.start, left, right)
        return left
