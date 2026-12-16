"""Chapter 11. Iterated dominance frontiers, pruning and stack-based renaming."""
from collections import defaultdict, deque
from toycc.analysis.dataflow import cfg, definition, dominance, liveness
from toycc.ir.ssa_ir import Builder, rename_instruction, verify


def place(graph, params, *, prune=True, trace=None):
    blocks, _, _ = cfg(graph)
    _, _, frontier = dominance(blocks)
    live, _, _ = liveness(blocks)
    definitions = defaultdict(set)
    for v in params:
        definitions[v].add("A")
    for b, code in blocks.items():
        for inst in code:
            if (v := definition(inst)) is not None:
                definitions[v].add(b)
    # Newly inserted phis have no operands yet. Unpruned candidates may include
    # a variable outside its source scope. Only the pruned plan is emitted.
    planned = {b: set() for b in blocks}
    for v, original in definitions.items():
        todo = deque(sorted(original))
        visited = set(original)
        while todo:
            d = todo.popleft()
            for j in sorted(frontier[d]):
                if v in planned[j]:
                    continue
                keep = not prune or v in live[j]
                if trace is not None:
                    trace.append((v, d, j, keep))
                if keep:
                    planned[j].add(v)
                    if j not in visited:
                        visited.add(j)
                        todo.append(j)
    return planned


def construct(fn, trace=None):
    blocks, _, succ = cfg(fn.graph)
    _, parent, _ = dominance(blocks)
    plan = place(blocks, fn.params)
    builder = Builder(fn, blocks)
    ir = builder.ir
    children = defaultdict(list)
    stack = defaultdict(list)
    for v in fn.params:
        stack[v].append(v)
    # Reserve result names now so even a predecessor visited before the join
    # can fill that join's incoming slots. They are not visible on stacks yet.
    names = {}
    for b in blocks:
        children[parent[b]].append(b)
        names[b] = {v: builder.fresh(v) for v in sorted(plan[b])}
        ir.phis[b] = {name: {} for name in names[b].values()}

    def read(v):
        if not stack[v]:
            raise ValueError(f"no reaching definition for {v}")
        return stack[v][-1]

    def visit(b):
        pushed = []

        def push(v, name):
            stack[v].append(name)
            pushed.append(v)
            if trace is not None:
                trace.append((b, "push", v, name))
            return name

        for v, name in names[b].items():
            push(v, name)
        for inst in blocks[b]:
            ir.graph[b].append(rename_instruction(inst, read, lambda v: push(v, builder.fresh(v))))
        for j in succ[b]:
            for v, name in names[j].items():
                ir.phis[j][name][b] = read(v)
                if trace is not None:
                    trace.append((b, "edge", j, name, read(v)))
        for child in children[b]:
            visit(child)
        for v in reversed(pushed):
            old = stack[v].pop()
            if trace is not None:
                trace.append((b, "pop", v, old))

    visit("A")
    verify(fn, ir)
    return ir
