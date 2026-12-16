"""Inspect the two Chapter 8 trees before introducing MLIR. Python only."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "traditional"))
from toycc.frontend import tree
from toycc.frontend.source import Source
from toycc.frontend.syntax import Parser
from toycc.ir import lower, paths


def inspect(name, stage):
    text = (HERE / "inputs" / (name + ".toy")).read_text(encoding="utf8")
    parser = Parser(text)
    if stage == "tokens":
        for token in parser.tokens:
            print(token)
        return
    module = parser.file()
    if parser.errors:
        raise ValueError(parser.errors)
    if stage == "ast":
        print(module.show())
        return
    code = Source(text).bind(module)[name]
    if stage == "bound":
        print(name, code)
        return
    graph = lower.lower(code)
    result, calls = tree.run(code, True, 10)
    if paths.run(graph, v0=True, v1=10)[:2] != (result, calls):
        raise AssertionError("tree and CFG disagree")
    print(f"{name}(true, 10)  result={result}  calls={calls}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=("shadow", "update"))
    cli.add_argument("stage", choices=("tokens", "ast", "bound", "run"))
    args = cli.parse_args()
    inspect(args.name, args.stage)
