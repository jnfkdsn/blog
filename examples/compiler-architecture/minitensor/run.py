"""Run a portable source graph or a trusted native artifact in a new process."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="graph.json or model.so")
    parser.add_argument("data", type=Path, help="ordered input tensors as JSON")
    parser.add_argument("--check", type=Path, help="compare library with this source graph")
    parser.add_argument("--trace", action="store_true", help="print reference steps")
    args = parser.parse_args()
    values = json.loads(args.data.read_text())
    if args.model.suffix == ".json":
        if args.check:
            parser.error("--check expects a native library")
        from reference.scalar import interpret
        graph = json.loads(args.model.read_text())
        print("reference", interpret(graph, values, args.trace))
        return
    from runtime.host import Model
    model = Model(args.model)
    if args.trace and not args.check:
        parser.error("a reference trace needs a graph")
    if args.check:
        from reference.scalar import interpret, compare
        graph = json.loads(args.check.read_text())
        if graph != model.graph:
            raise ValueError("selected source graph and library signature differ")
        expected = interpret(graph, values, args.trace)
    inputs = model.bind(values)
    saved = [bytes(x.data) for x in inputs]
    native = [v.read() for v in model.invoke(inputs)]
    print("native", native)
    if saved != [bytes(x.data) for x in inputs]:
        raise AssertionError("input modified")
    if args.check:
        compare(graph, native, expected)
        print("ordered_f32 OK")


if __name__ == "__main__":
    main()
