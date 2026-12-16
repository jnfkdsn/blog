"""Your adapter. Keep the checker and cases unchanged when comparing revisions."""
import json
import sys


def compile_request(request):
    # scan/parse/bind/run take source; cfg exports a graph; flow/ssa take graph.
    # storage takes source, opt/select take ir, alloc/emit take machine.
    raise NotImplementedError(f"{request['stage']}: see README.md for the four manuals")


if __name__ == "__main__":
    print(json.dumps(compile_request(json.load(sys.stdin))))
