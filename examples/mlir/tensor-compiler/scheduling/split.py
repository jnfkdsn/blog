"""One mechanical edit of the two known maps from chapter 37, not a matcher."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "structured/results/structured.mlir"

BEFORE = """    %5 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3 : tensor<?xi32>) outs(%4 : tensor<?x?xi32>) {
    ^bb0(%in: i32, %out: i32):"""

AFTER = """    %empty = tensor.empty(%dim_1, %dim_8) : tensor<?x?xi32>
    %5 = linalg.generic {indexing_maps = [#map, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3, %4 : tensor<?xi32>, tensor<?x?xi32>) outs(%empty : tensor<?x?xi32>) {
    ^bb0(%in: i32, %out: i32, %unused: i32):"""


def separate():
    text = SOURCE.read_text()
    if text.count(BEFORE) != 2:
        raise ValueError("expected the two original maps")
    return text.replace(BEFORE, AFTER)


if __name__ == "__main__":
    print(separate(), end="")
