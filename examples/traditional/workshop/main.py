"""Your adapter. Keep the checker and cases unchanged when comparing revisions."""
import json
import sys


def compile_request(request):
    raise NotImplementedError("Implement one stage first. See README.md and python3 check.py --list.")


if __name__ == "__main__":
    print(json.dumps(compile_request(json.load(sys.stdin))))
