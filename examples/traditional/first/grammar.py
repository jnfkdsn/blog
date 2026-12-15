"""Shared nullable/FIRST/FOLLOW analysis for the LL and LR experiments."""
from collections import defaultdict


class Grammar:
    def __init__(self, rules):
        # Each rule is a space-separated string. A bare head denotes epsilon.
        self.rules = []
        self.by_head = defaultdict(list)
        for i, rule in enumerate(rules):
            head, *body = rule.split()
            self.rules.append((head, tuple(body)))
            self.by_head[head].append(i)
        self.start = self.rules[0][0]
        self.variables = set(self.by_head)
        self.terminals = {x for _, body in self.rules for x in body} - self.variables
        self.nullable = set()
        self.first = {x: set() for x in self.variables}
        self.follow = {x: set() for x in self.variables}
        self.follow[self.start].add("$")
        while True:
            before = len(self.nullable) + sum(map(len, self.first.values()))
            for a, body in self.rules:
                heads, empty = self.sequence(body)
                self.first[a].update(heads)
                if empty:
                    self.nullable.add(a)
            if before == len(self.nullable) + sum(map(len, self.first.values())):
                break
        while True:
            before = sum(map(len, self.follow.values()))
            for a, body in self.rules:
                for i, x in enumerate(body):
                    if x in self.variables:
                        heads, empty = self.sequence(body[i+1:])
                        self.follow[x].update(heads)
                        if empty:
                            self.follow[x].update(self.follow[a])
            if before == sum(map(len, self.follow.values())):
                break

    def sequence(self, symbols):
        """Return FIRST without epsilon and a separate nullable flag."""
        heads = set()
        for x in symbols:
            heads.update(self.first.get(x, {x}))
            if x not in self.nullable:
                return heads, False
        return heads, True

    def predict(self):
        table = defaultdict(set)
        for i, (head, body) in enumerate(self.rules):
            heads, empty = self.sequence(body)
            if empty:
                heads.update(self.follow[head])
            for token in heads:
                table[head, token].add(i)
        return dict(table)


ARGS = ["Call id ( Args )", "Args id Tail", "Args", "Tail , id Tail", "Tail"]
if __name__ == "__main__":
    for rules in (ARGS, ["S A id", "A id", "A"]):
        g = Grammar(rules)
        for a in sorted(g.variables):
            print(a, a in g.nullable, sorted(g.first[a]), sorted(g.follow[a]))
        for key, choices in sorted(g.predict().items()):
            print(key, sorted(choices))
