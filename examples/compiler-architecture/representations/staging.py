"""Observe tracing, lowering and execution separately, with JAX on the CPU."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp

events = []


def affine(x, k):
    events.append("static k" if type(k) is int else "traced k")
    return x * k + 1


def python_if(x):
    if x[0] > 0:
        return x + 1
    return -x


def positive(x):
    events.append("positive")
    return x + 1


def otherwise(x):
    events.append("otherwise")
    return -x


def branch(x):
    return jax.lax.cond(x[0] > 0, positive, otherwise, x)


def build(name, f, values, out):
    events.clear()
    traced = f.trace(*values)
    print(name, "trace", events)
    print(traced.jaxpr)
    events.clear()
    low = traced.lower()
    text = str(low.compiler_ir(dialect="stablehlo"))
    if out:
        (out / (name + ".mlir")).write_text(text.rstrip() + "\n")
    exe = low.compile()
    print("after lower+compile", events)
    assert not events
    return exe


def main(out):
    if out:
        out.mkdir(parents=True)
    print(jax.__version__, jax.default_backend())
    x = jnp.array([2, 3], dtype=jnp.int32)
    three, four = (jnp.int32(k) for k in (3, 4))
    special = build("fixed", jax.jit(affine, static_argnums=(1,)), (x, 3), out)
    y = [special(x).tolist(), special(-x).tolist()]
    assert y == [[7, 10], [-5, -8]] and not events
    print("two calls", y, "events", events)
    general = build("dynamic", jax.jit(affine), (x, three), out)
    y = [general(x, k).tolist() for k in (three, four)]
    assert y == [[7, 10], [9, 13]] and not events
    print("two calls", y, "events", events)
    try:
        jax.jit(python_if).trace(x)
    except jax.errors.TracerBoolConversionError as exc:
        print("Python if", type(exc).__name__)
    else:
        raise AssertionError("a traced predicate became a Python bool")
    choose = build("cond", jax.jit(branch), (x,), out)
    y = [choose(i).tolist() for i in (x, -x)]
    assert y == [[3, 4], [2, 3]] and not events
    print("two calls", y, "events", events)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", type=Path)
    main(cli.parse_args().save)
