"""Run one JSON request per process. The learner chooses the compiler and language."""
import argparse
import json
import subprocess
import sys

from fixtures.cases import CASES


def check(command, request, expected):
    proc = subprocess.run(command, input=json.dumps(request) + "\n", capture_output=True,
                          text=True, encoding="utf-8", timeout=10)
    if proc.returncode:
        return f"exit {proc.returncode}: {proc.stderr.strip()}"
    try:
        actual = json.loads(proc.stdout)
    except ValueError:
        return f"expected one JSON value, got {proc.stdout[:300]!r}"
    # In Python True == 1. Booleans and integers are different in the language.
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        return f"expected {expected!r}\nreceived {actual!r}"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--stage", choices=["scan", "parse", "bind", "run"])
    parser.add_argument("--case", choices=[name for name, *_ in CASES])
    parser.add_argument("command", nargs="*")
    args = parser.parse_args()
    selected = [(n, q, a) for n, q, a in CASES if args.stage in (None, q["stage"])
                and args.case in (None, n)]
    if not selected:
        parser.error("no cases for this stage and name")
    if args.list:
        for name, request, expected in selected:
            print(f"{name}  {json.dumps(request)}\n  => {json.dumps(expected)}")
        return
    if not args.command:
        parser.error("supply a compiler command after --, or use --list")
    failed = 0
    for name, request, expected in selected:
        try:
            error = check(args.command, request, expected)
        except (OSError, subprocess.TimeoutExpired, UnicodeError) as exc:
            print(f"{name}: {exc}", file=sys.stderr)
            return 2
        if error:
            failed += 1
            print(f"FAIL {name}  {json.dumps(request)}\n{error}", file=sys.stderr)
        else:
            print(f"ok {name}")
    print(f"{len(selected) - failed}/{len(selected)} passed")
    return int(failed != 0)


if __name__ == "__main__":
    sys.exit(main())
