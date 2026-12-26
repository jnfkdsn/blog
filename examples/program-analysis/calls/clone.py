"""Specialize the price example. Keep the old ABI in the independent copy."""
from copy import deepcopy
from inputs import compile_files, dump, optimize, run, substitute, verify


def versions():
    fns, old = compile_files("version.toy")
    src = old["price"]
    if list(fns["price"].params.items()) != [("v0", "i32"), ("v1", "i32")]:
        raise ValueError("price signature")
    copy = deepcopy(old)
    substitute(copy["price"], {"v1": 2})
    compiled, _ = optimize(fns, copy)
    # Only import the optimized copy of price into the original module.
    new = deepcopy(old)
    new["price2"] = compiled["price"]
    for name, fn in fns.items():
        fn.signatures["price2"] = fn.signatures["price"]
        for block in new[name].graph.values():
            for i, inst in enumerate(block):
                if inst[0] == "invoke" and inst[2] == "price" and inst[4] == 2:
                    block[i] = ("invoke", inst[1], "price2", *inst[3:])
        verify(fn, new[name])
    verify(fns["price"], new["price2"])
    return old, new


def select(module, base, fee, policy):
    target = "price"
    if policy == "guard":
        target = "price2" if fee == 2 else "price"
    elif policy == "assume":
        target = "price2"
    elif policy != "original":
        raise ValueError(policy)
    result, log, path = run(module, target, base, fee)
    return target, result, log, path


if __name__ == "__main__":
    src, edited = versions()
    for name in ("price", "price2", "fixed", "variable"):
        print(name)
        dump(edited[name])
    for base, fee in [(7, 2), (7, 0), (2147483646, 0), (2147483646, 2)]:
        print("input", base, fee)
        for policy in ("original", "guard", "assume"):
            print(" ", policy, *select(edited, base, fee, policy))
