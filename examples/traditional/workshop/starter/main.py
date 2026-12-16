"""Your adapter. Keep the checker and cases unchanged when comparing revisions."""
import json
import sys


def compile_request(request):
    # scan/parse/bind/run take source; cfg exports a graph; flow/ssa take graph.
    raise NotImplementedError(f"{request['stage']}: start with README.md or BRIDGE.md")


if __name__ == "__main__":
    print(json.dumps(compile_request(json.load(sys.stdin))))
