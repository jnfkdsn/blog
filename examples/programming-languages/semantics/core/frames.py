"""A second evaluator. Each saved frame describes one pending computation."""
from core.big import Closure
from core.effects import Loc, Run, UNIT
from core.terms import FAIL, LOOP, function, scalar


def execute(term, *, start=0, budget=1500, record=False):
    run = Run()
    rho, stack, mode = {}, [], "eval"

    def stop(status, v=None):
        run.status, run.value = status, v
        return run

    for _ in range(budget):
        if record:
            focus = term[0] if isinstance(term, tuple) else term
            run.trace.append((mode, focus, tuple(f[0] for f in stack),
                              dict(run.store), tuple(run.events)))
        if mode == "eval":
            if scalar(term) or term == UNIT:
                mode = "return"
                continue
            if term == FAIL:
                return stop("error")
            if term == LOOP:
                continue
            if function(term):
                term, mode = Closure(term, rho), "return"
                continue
            op, *args = term
            if op == "var":
                if args[0] not in rho:
                    return stop("stuck")
                term, mode = rho[args[0]], "return"
                continue
            if op == "try":
                stack.append(("catch", args[1], args[2], rho))
            elif op == "if":
                stack.append(("if", args[1], args[2], rho))
            elif op == ";":
                stack.append(("seq", args[1], rho))
            elif op in ("app", "+", "+32", ":="):
                stack.append(("left", op, args[1], rho))
            elif op in ("raise", "emit", "zero", "ref", "!"):
                stack.append((op,))
            else:
                raise ValueError(op)
            term = args[0]
            continue

        if not stack:
            return stop("raised" if mode == "throw" else "value", term)
        tag, *args = stack.pop()
        if mode == "throw":
            if tag == "catch":
                x, handler, saved = args
                rho, term, mode = {**saved, x: term}, handler, "eval"
            continue
        if tag == "catch":
            continue
        if tag == "if":
            if type(term) is not bool:
                return stop("stuck")
            term, rho, mode = args[0 if term else 1], args[2], "eval"
        elif tag == "seq":
            term, rho, mode = *args, "eval"
        elif tag == "left":
            op, rhs, saved = args
            stack.append(("right", op, term))
            term, rho, mode = rhs, saved, "eval"
        elif tag == "right":
            op, left = args
            if op == "app":
                if not isinstance(left, Closure):
                    return stop("stuck")
                rho = dict(left.env)
                if left.code[0] == "rec":
                    rho[left.code[1]] = left
                rho[left.code[-2]] = term
                term, mode = left.code[-1], "eval"
            elif op == ":=":
                if not isinstance(left, Loc) or left not in run.store:
                    return stop("stuck")
                run.store[left] = term
                term = UNIT
            else:
                if type(left) is not int or type(term) is not int:
                    return stop("stuck")
                if op == "+32" and any(x < -2147483648 or x > 2147483647 for x in (left, term)):
                    return stop("stuck")
                term += left
                if op == "+32" and not -2147483648 <= term < 2147483648:
                    return stop("error")
        elif tag == "ref":
            loc = Loc(start + len(run.store))
            run.store[loc] = term
            term = loc
        elif tag == "!":
            if not isinstance(term, Loc) or term not in run.store:
                return stop("stuck")
            term = run.store[term]
        elif type(term) is not int:
            return stop("stuck")
        elif tag == "zero":
            term = term == 0
        elif tag == "emit":
            run.events.append(term)
        elif tag == "raise":
            mode = "throw"
        else:
            raise ValueError(tag)
    return stop("limit")
