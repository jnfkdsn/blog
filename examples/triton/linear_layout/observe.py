"""Observe Triton 3.8.0's native LinearLayout algebra without a GPU.

The Blocked -> LinearLayout conversion, apply, compose, inverse and pseudo-
inverse all execute C++ code in libtriton. This script only formats results.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import triton
from triton._C import libtriton
from triton._C.libtriton import gluon_ir, ir
from triton.experimental.gluon.language import BlockedLayout
from triton.tools import LinearLayout


HERE = Path(__file__).resolve().parent
SOURCE_COMMIT = "c01b6774b1865984607d89d89d3a10833de92037"


def positions(layout):
    """Enumerate valid inputs from the number of basis bits per dimension."""
    bases = dict(layout.bases)
    for values in itertools.product(*(range(1 << len(v)) for v in bases.values())):
        yield dict(zip(bases, values))


def snapshot(layout):
    return {
        "bases": layout.bases,
        "out_dims": layout.out_dims,
        "matrix": layout.get_matrix_view(),
        "surjective": layout.is_surjective(),
        "injective": layout.is_injective(),
        "invertible": layout.is_invertible(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE.parent / "runs/linear_layout")
    parser.add_argument("--source-order", type=int, nargs=2, default=[1, 0])
    parser.add_argument("--target-threads", type=int, nargs=2, default=[4, 8])
    parser.add_argument("--target-warps", type=int, nargs=2, default=[2, 1])
    args = parser.parse_args()
    if triton.__version__ != "3.8.0":
        parser.error(f"Expected Triton 3.8.0, got {triton.__version__}")
    if sorted(args.source_order) != [0, 1]:
        parser.error("--source-order must be a permutation of 0 1")
    for values, product in [(args.target_threads, 32), (args.target_warps, 2)]:
        if any(v < 1 or v & (v - 1) for v in values) or values[0] * values[1] != product:
            parser.error(f"Dimensions must be powers of two and have product {product}")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    ctx = ir.context()
    ir.load_dialects(ctx)
    builder = gluon_ir.GluonOpBuilder(ctx)
    log = []

    def emit(title, value):
        text = f"\n{title}\n{value}"
        print(text)
        log.append(text)

    def convert(encoding, shape):
        attr = encoding._to_ir(builder)
        # Calls ttg::toLinearLayout(shape, attr) through Gluon's native binding.
        linear = builder.to_linear_layout(attr, shape)
        bases = [("register", linear.reg_bases), ("lane", linear.lane_bases),
                 ("warp", linear.warp_bases), ("block", linear.block_bases)]
        native = LinearLayout.from_bases(bases, ["dim0", "dim1"], shape)
        before = str(builder.get_distributed_ty(builder.get_float_ty(), shape, attr))
        after = str(builder.get_distributed_ty(builder.get_float_ty(), shape, linear._to_ir(builder)))
        return native, before, after

    src_encoding = BlockedLayout([1, 2], [4, 8], [2, 1], args.source_order)
    dst_encoding = BlockedLayout([1, 1], args.target_threads, args.target_warps, [1, 0])
    src, before, after = convert(src_encoding, [8, 16])
    dst, dst_before, dst_after = convert(dst_encoding, [8, 16])
    emit("Source Blocked tensor type", before)
    emit("Same mapping as a Linear tensor type", after)
    emit("Source bases", src)
    emit("Source bit matrix (output bits in rows, input bits in columns)", src.get_matrix_view())
    example = {"register": 1, "lane": 10, "warp": 1, "block": 0}
    emit("Source position", f"{example} -> {src.apply(example)}")

    expanded, _, _ = convert(src_encoding, [8, 32])
    replica, _, _ = convert(src_encoding, [4, 16])
    emit("Same encoding, shape [8, 32]", expanded)
    emit("Same encoding, shape [4, 16]", replica)

    # T maps logical coordinates (i,j) to (i,j XOR i).
    swizzle = LinearLayout.from_bases([
        ("dim0", [[1, 1], [2, 2], [4, 4]]),
        ("dim1", [[0, 1], [0, 2], [0, 4], [0, 8]]),
    ], ["dim0", "dim1"], [8, 16])
    composed = src.compose(swizzle)
    emit("Source composed with T(i,j)=(i,j XOR i)", composed)
    emit("Composed position", f"{example} -> {composed.apply(example)}")

    emit("Destination Blocked tensor type", dst_before)
    emit("Destination bases", dst)
    conversion = dst.invert_and_compose(src)
    emit("Destination position -> source position", conversion)
    transfer = []
    changed = {"register": 0, "lane": 0, "warp": 0, "block": 0}
    for pos in positions(dst):
        source_pos = conversion.apply(pos)
        logical = dst.apply(pos)
        assert src.apply(source_pos) == logical
        for dim in changed:
            changed[dim] += pos[dim] != source_pos[dim]
        transfer.append({"destination": pos, "logical": logical, "source": source_pos})
    emit("Destination warp 1, lanes 8..15: source (warp, lane, register)", "\n".join(
        f"lane {lane}: " + "; ".join(
            f"r{row['destination']['register']} -> ({row['source']['warp']}, "
            f"{row['source']['lane']}, {row['source']['register']})"
            for row in transfer if row['destination']['warp'] == 1 and row['destination']['lane'] == lane)
        for lane in range(8, 16)))
    emit("Positions whose hardware coordinate changes", changed)

    # Row-major offset -> logical coordinates, followed by the same XOR swizzle.
    row_major = LinearLayout.from_bases([
        ("offset", [[0, 1], [0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0]])
    ], ["dim0", "dim1"], [8, 16])
    shared = row_major.compose(swizzle)
    store = src.invert_and_compose(shared)
    load = dst.invert_and_compose(shared)
    emit("Shared element offset -> logical coordinates", shared)
    emit("Source position -> shared element offset", store.apply(example))

    same = replica.invert_and_compose(replica)
    pseudo = replica.pseudoinvert()
    logical = replica.apply(example)
    emit("Replicated mapping: surjective, injective, invertible",
         [replica.is_surjective(), replica.is_injective(), replica.is_invertible()])
    emit("Pseudo-inverse picks one owner", f"{logical} -> {pseudo.apply(logical)}")
    emit("Conversion between identical replicated layouts", f"{example} -> {same.apply(example)}")

    # Exhaustive identities over these small domains; no GPU execution.
    for pos in positions(src):
        assert src.invert().apply(src.apply(pos)) == pos
        assert composed.apply(pos) == swizzle.apply(src.apply(pos))
        assert shared.apply(store.apply(pos)) == src.apply(pos)
    for pos in positions(dst):
        assert shared.apply(load.apply(pos)) == dst.apply(pos)
    for pos in positions(replica):
        assert replica.apply(pseudo.apply(replica.apply(pos))) == replica.apply(pos)
        assert same.apply(pos) == pos

    type_text = f"Source Blocked:\n{before}\n\nSource Linear:\n{after}\n\nDestination Blocked:\n{dst_before}\n\nDestination Linear:\n{dst_after}\n"
    (output / "tensor_types.txt").write_text(type_text)
    (output / "observations.txt").write_text("\n".join(log) + "\n")
    (output / "positions.json").write_text(json.dumps(transfer, indent=2) + "\n")
    mappings = {"source": src, "destination": dst, "expanded": expanded,
                "replicated": replica, "swizzle": swizzle, "composed": composed,
                "conversion": conversion, "shared": shared, "store": store, "load": load,
                "pseudoinverse": pseudo, "replica_identity": same}
    report = {
        "triton": triton.__version__, "reference_source_commit": SOURCE_COMMIT,
        "libtriton_sha256": hashlib.sha256(Path(libtriton.__file__).read_bytes()).hexdigest(),
        "observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "command": [sys.executable, *sys.argv],
        "configuration": {"shape": [8, 16], "source_order": args.source_order,
                          "target_threads": args.target_threads, "target_warps": args.target_warps},
        "mappings": {key: snapshot(value) for key, value in mappings.items()},
        "changed_coordinates": changed,
        "verified": {"source_inverse_positions": 128, "composition_positions": 128,
                     "conversion_positions": len(transfer), "shared_store_positions": 128,
                     "shared_load_positions": len(transfer), "replica_positions": 128},
        "device_execution": False,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved observations, tensor types, complete owner table and report to {output}")


if __name__ == "__main__":
    main()
