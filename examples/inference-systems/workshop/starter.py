"""Read one case from stdin and write one JSON object to stdout."""

import json
import sys


def solve(order, requests):
    raise NotImplementedError("请在自己的副本里实现一轮取行")


if __name__ == "__main__":
    print(json.dumps(solve(**json.load(sys.stdin))))
