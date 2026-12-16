"""Build small LR tables from scratch. No precedence defaults, no conflict resolution."""
from collections import defaultdict
from experiments.parsing.grammar import Grammar

EXPR = ["E E - T", "E T", "T T * i", "T i"]
ASSIGN = ["S L = R", "S R", "L * R", "L i", "R L"]
MERGE = ["S a A d", "S b A e", "S a B e", "S b B d", "A c", "B c"]
AMBIG = ["E E - E", "E i"]
RECOVER = ["S E ; E ;", "S error ; E ;", *EXPR]


class Table:
    def __init__(self, rules, mode):
        if mode not in ("lr0", "slr", "lr1", "lalr"):
            raise ValueError(f"unknown LR mode: {mode}")
        self.mode = mode
        g = self.g = Grammar(["Start " + rules[0].split()[0], *rules])
        first = "$" if mode in ("lr1", "lalr") else None
        start = self.closure({(0, 0, first)})
        states, ids, edges = [start], {start: 0}, {}
        for i, state in enumerate(states):
            moves = defaultdict(set)
            for rule, dot, look in state:
                body = g.rules[rule][1]
                if dot < len(body):
                    moves[body[dot]].add((rule, dot + 1, look))
            for x in sorted(moves):
                dest = self.closure(moves[x])
                if dest not in ids:
                    ids[dest] = len(states)
                    states.append(dest)
                edges[i, x] = ids[dest]
        if mode == "lalr":
            states, edges = self.merge(states, edges)
        self.states, self.goto = states, {}
        self.action = defaultdict(set)
        for (i, x), target in edges.items():
            if x in g.variables:
                self.goto[i, x] = target
            else:
                self.action[i, x].add(("s", target))
        for i, state in enumerate(states):
            for rule, dot, look in state:
                head, body = g.rules[rule]
                if dot != len(body):
                    continue
                if rule == 0:
                    self.action[i, "$"].add(("acc", 0))
                    continue
                if mode == "lr0":
                    reduce_on = g.terminals | {"$"}
                elif mode == "slr":
                    reduce_on = g.follow[head]
                else:
                    reduce_on = {look}
                for x in reduce_on:
                    self.action[i, x].add(("r", rule))
        self.conflicts = {k: sorted(v) for k, v in sorted(self.action.items()) if len(v) > 1}

    def closure(self, seeds):
        g = self.g
        seen, todo = set(seeds), list(seeds)
        while todo:
            rule, dot, look = todo.pop()
            body = g.rules[rule][1]
            if dot == len(body) or body[dot] not in g.variables:
                continue
            next_looks = {None} if look is None else g.sequence(body[dot+1:] + (look,))[0]
            for r in g.by_head[body[dot]]:
                for t in next_looks:
                    item = (r, 0, t)
                    if item not in seen:
                        seen.add(item)
                        todo.append(item)
        return frozenset(seen)

    @staticmethod
    def merge(states, edges):
        groups, merged, remap = {}, [], []
        for items in states:
            core = frozenset((r, k) for r, k, _ in items)
            if core not in groups:
                groups[core] = len(merged)
                merged.append(set())
            remap.append(groups[core])
            merged[groups[core]].update(items)
        result = {}
        for (i, x), j in edges.items():
            key = remap[i], x
            target = remap[j]
            if key in result and result[key] != target:
                raise ValueError(f"inconsistent LALR transition: {key}")
            result[key] = target
        return merged, result

    def items(self, state):
        for r, dot, look in sorted(self.states[state]):
            a, body = self.g.rules[r]
            marked = [*body[:dot], "·", *body[dot:]]
            yield a + " → " + " ".join(marked) + (", " + look if look else "")

    def trace(self, tokens, recover=False):
        """Yield the configuration before each decision. Error is a synthetic terminal."""
        if self.conflicts:
            raise ValueError("unresolved conflicts")
        if {"error", "$"}.intersection(tokens):
            raise ValueError("reserved input")
        pending = list(tokens) + ["$"]
        stack, symbols, index, errors = [0], [], 0, 0
        while True:
            look = pending[index]
            choices = self.action.get((stack[-1], look))
            if not choices:
                yield (stack[:], symbols[:], pending[index:], "error")
                if not recover or errors:
                    return
                errors += 1
                # Only the two-statement grammar is used for this experiment.
                while stack and not self.action.get((stack[-1], "error")):
                    stack.pop()
                    if symbols:
                        symbols.pop()
                if not stack:
                    return
                op, j = next(iter(self.action[stack[-1], "error"]))
                if op != "s":
                    raise ValueError("recovery requires an error shift")
                stack.append(j)
                symbols.append("error")
                while pending[index] not in (";", "$"):
                    index += 1
                continue
            op, k = next(iter(choices))
            if op == "acc":
                action = "recovered" if errors else "acc"
            else:
                action = op + str(k)
            yield (stack[:], symbols[:], pending[index:], action)
            if op == "acc":
                return
            if op == "s":
                stack.append(k)
                symbols.append(look)
                index += 1
            else:
                a, body = self.g.rules[k]
                if body:  # An empty right side pops nothing.
                    if tuple(symbols[-len(body):]) != body:
                        raise ValueError(f"stack does not match rule {k}")
                    del symbols[-len(body):]
                    del stack[-len(body):]
                stack.append(self.goto[stack[-1], a])
                symbols.append(a)


if __name__ == "__main__":
    for name, rules in [("expr", EXPR), ("assign", ASSIGN), ("merge", MERGE), ("ambig", AMBIG)]:
        for mode in ("lr0", "slr", "lr1", "lalr"):
            t = Table(rules, mode)
            print(name, mode, len(t.states), "states", t.conflicts)
            if ((name == "expr" and mode == "slr") or
                    (name in ("assign", "merge") and mode == "lr1")):
                for i in range(len(t.states)):
                    print(i, " | ".join(t.items(i)))
                for k, v in sorted(t.action.items()):
                    print("ACTION", k, sorted(v))
                for k, v in sorted(t.goto.items()):
                    print("GOTO", k, v)
    for s in ["i-i*i", "i-i-i", "i-*i"]:
        for step in Table(EXPR, "slr").trace(s):
            print(*step)
    for step in Table(RECOVER, "slr").trace("i-*i;i;", recover=True):
        print(*step)
