"""A tiny lexer generator. Expressions are Python trees, not patterns for re."""
from collections import defaultdict
from dataclasses import dataclass
from string import ascii_letters, digits


def seq(*parts):
    return "seq", parts


def alt(*parts):
    return "alt", parts


def star(part):
    return "star", (part,)


def plus(part):
    return seq(part, star(part))


class NFA:
    def __init__(self, rules):
        self.edges = []
        self.final = {}
        self.start = self.state()
        for rank, (label, regex) in enumerate(rules):
            first, last = self.fragment(regex)
            self.edge(self.start, None, first)
            self.final[last] = rank, label

    def state(self):
        self.edges.append(defaultdict(set))
        return len(self.edges) - 1

    def edge(self, start, char, end):
        self.edges[start][char].add(end)

    def fragment(self, regex):
        """One entry, one exit. None marks an epsilon edge."""
        if isinstance(regex, str) and len(regex) != 1:
            return self.fragment(seq(*regex))
        start, end = self.state(), self.state()
        if isinstance(regex, (str, frozenset)):
            for char in regex:
                self.edge(start, char, end)
        else:
            op, parts = regex
            if op == "seq":
                tail = start
                for part in parts:
                    a, b = self.fragment(part)
                    self.edge(tail, None, a)
                    tail = b
                self.edge(tail, None, end)
            elif op in ("alt", "star"):
                for part in parts:
                    a, b = self.fragment(part)
                    self.edge(start, None, a)
                    self.edge(b, None, end)
                    if op == "star":
                        self.edge(start, None, end)
                        self.edge(b, None, a)
            else:
                raise ValueError(op)
        return start, end

    def closure(self, seeds):
        seen = set(seeds)
        todo = list(seen)
        while todo:
            for q in self.edges[todo.pop()].get(None, ()):
                if q not in seen:
                    seen.add(q)
                    todo.append(q)
        return frozenset(seen)

    def dfa(self):
        """Visit reachable subsets in discovery order. Omit the empty sink."""
        start = self.closure([self.start])
        if start.intersection(self.final):
            raise ValueError("empty token")
        states, index = [start], {start: 0}
        rows, outputs = [], []
        for subset in states:  # Newly appended states will also be visited.
            candidates = [self.final[q] for q in subset if q in self.final]
            outputs.append(min(candidates)[1] if candidates else None)
            moves = defaultdict(set)
            for q in subset:
                for c, dest in self.edges[q].items():
                    if c is not None:
                        moves[c].update(dest)
            row = {}
            for c in sorted(moves):
                new = self.closure(moves[c])
                if new not in index:
                    index[new] = len(states)
                    states.append(new)
                row[c] = index[new]
            rows.append(row)
        return DFA(rows, outputs)


@dataclass
class DFA:
    rows: list
    outputs: list

    def minimize(self):
        """Partition by observable output, then refine by successor classes."""
        def partition(keys):
            names = {}
            return [names.setdefault(k, len(names)) for k in keys]

        # Make the missing transition explicit for the equivalence test.
        sink = len(self.rows)
        rows = self.rows + [{}]
        outputs = self.outputs + [None]
        alphabet = sorted({c for row in rows for c in row})
        group = partition(outputs)
        while True:
            new = partition((group[q], tuple(group[row.get(c, sink)] for c in alphabet))
                            for q, row in enumerate(rows))
            if new == group:
                break
            group = new
        # Keep state 0 at the start. Drop the sink class when possible.
        names = {}
        for g in group[:-1]:
            if g != group[sink] or g == group[0]:
                names.setdefault(g, len(names))
        result, labels = [], []
        for g in names:
            q = group.index(g)
            result.append({c: names[group[t]] for c, t in rows[q].items()
                           if group[t] != group[sink]})
            labels.append(outputs[q])
        return DFA(result, labels)

    def match(self, text, start, trace=None):
        q, pos, best = 0, start, None
        while pos < len(text):
            target = self.rows[q].get(text[pos])
            if target is None:
                break
            q = target
            pos += 1
            if self.outputs[q] is not None:
                best = pos, self.outputs[q]
            if trace is not None:
                trace.append((pos, q, best))
        return best


LETTER = frozenset(ascii_letters + "_")
DIGIT = frozenset(digits)
KEYWORDS = "extern fn if else while break continue return var i32 bool true false".split()
MARKS = "( ) { } [ ] , : = + - * < > && || ->".split()
RULES = [(s, s) for s in KEYWORDS + MARKS] + [
    ("id", seq(LETTER, star(alt(LETTER, DIGIT)))),
    ("num", plus(DIGIT)),
    ("space", plus(frozenset(" \t\r\n"))),
]
MACHINE = NFA(RULES).dfa().minimize()


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    start: int
    end: int


def scan(text):
    start = 0
    while start < len(text):
        result = MACHINE.match(text, start)
        end, kind = result if result else (start + 1, "bad")
        if kind != "space":
            yield Token(kind, text[start:end], start, end)
        start = end
    yield Token("$", "", start, start)


if __name__ == "__main__":
    nfa = NFA(RULES)
    print("NFA, DFA, minimized (without sink):",
          len(nfa.edges), len(nfa.dfa().rows), len(MACHINE.rows))
    for token in scan("if ifx -> - & &&"):
        print(token)
    trial = NFA([("A", "a"), ("LONG", seq("a", star("b"), "c")), ("B", "b")]).dfa().minimize()
    for s in ("abbc", "abb"):
        steps = []
        print(s, trial.match(s, 0, steps), steps)
