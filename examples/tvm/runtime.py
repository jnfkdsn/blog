"""Build the same model before and after scheduling. Requires first_build.py and fusion.py."""
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import tvm
from tvm import relax, tir
from tvm.script import ir as I, relax as R, tir as T

from first_build import AffineRelu
from fusion import ReturnAdded

TARGET = "llvm -num-cores=1"
FN = "fused_matmul_add_relu"


@I.ir_module
class Pair:
    @T.prim_func(private=True)
    def both(x: T.Buffer((2, 3), "float32"), w: T.Buffer((3, 2), "float32"),
             b: T.Buffer((2,), "float32"), a: T.Buffer((2, 2), "float32"),
             y: T.Buffer((2, 2), "float32")):
        T.func_attr({"tir.noalias": True})
        acc = T.alloc_buffer((1,), "float32")
        for i, j in T.grid(2, 2):
            acc[0] = T.float32(0)
            for k in range(3):
                acc[0] = acc[0] + x[i, k] * w[k, j]
            value = acc[0] + b[j]
            a[i, j] = value
            y[i, j] = T.max(value, T.float32(0))

    @R.function
    def main(x: R.Tensor((2, 3), "float32"), w: R.Tensor((3, 2), "float32"),
             b: R.Tensor((2,), "float32")):
        result = R.call_tir(
            Pair.both, (x, w, b),
            out_sinfo=[R.Tensor((2, 2), "float32"), R.Tensor((2, 2), "float32")],
        )
        return result


@tvm.instrument.pass_instrument
class Stages:
    def run_after_pass(self, mod, info):
        if info.name in ("CallTIRRewrite", "StaticPlanBlockMemory", "KillAfterLastUse",
                         "LowerAllocTensor"):
            print(info.name)
            print(mod["main"].script())
        if info.name in ("tir.FlattenBuffer", "tir.StorageRewrite"):
            print(info.name)
            print(mod.script())


def scheduled(fused):
    sch = tir.Schedule(fused)
    sch.compute_inline(sch.get_block("T_add", func_name=FN))
    assert tvm.ir.structural_equal(sch.mod["main"], fused["main"])
    assert not tvm.ir.structural_equal(sch.mod[FN], fused[FN])
    for block in ("matmul", "compute"):
        other = tir.Schedule(fused)
        try:
            other.compute_inline(other.get_block(block, func_name=FN))
        except tir.ScheduleError as err:
            print("Rejected", block, str(err).split("Error message:")[-1].strip())
        else:
            raise AssertionError(block)
    return sch.mod


def compute_body(exe):
    ll = next(m.get_source("ll") for m in exe.mod.imported_modules if m.type_key == "llvm")
    bodies = re.findall(r"^define [^\n]*_compute_\(.*?^}", ll, re.M | re.S)
    assert len(bodies) == 1
    print("LLVM wrapper: output argument and call")
    lines = ll.split(bodies[0])[0].splitlines()
    for i, line in enumerate(lines):
        if "%p_output0 = load" in line:
            print("\n".join(lines[i - 2:i + 1]))
        if "%compute_void_ptr" in line and " = load" in line:
            print("\n".join(lines[i - 1:i + 1]))
        if "call " in line and "_compute_(" in line:
            print(line)
    print("LLVM compute body")
    print(bodies[0])
    stores = [s.strip().split(",")[0] for s in bodies[0].splitlines()
              if s.lstrip().startswith("store ")]
    print("LLVM compute stores", stores)


def address(a):
    t = a.handle.contents
    return t.data + t.byte_offset


def run(exe, args, refs, expected_calls):
    calls = []
    arguments = []

    def record(_func, name, before, _ret, *values):
        if before:
            calls.append(str(name))
            if str(name) in expected_calls:
                arguments.append((str(name), [address(a) for a in values]))

    vm = relax.VirtualMachine(exe, tvm.cpu())
    vm.set_instrument(record)
    result = vm["main"](*args)
    values = [result] if isinstance(result, tvm.nd.NDArray) else list(result)
    print("Calls", calls)
    assert [n for n in calls if not n.startswith("vm.builtin.")] == expected_calls
    assert len(values) == len(refs)
    for actual, expected in zip(values, refs):
        np.testing.assert_array_equal(actual.numpy(), expected)
    # In the direct build, earlier temporaries may already have died. A numerical
    # address could be recycled, so compare only the last call with the result.
    live = arguments if len(values) == 2 else arguments[-1:]
    for name, ptrs in live:
        same = [[p == address(v) for v in values] for p in ptrs]
        print("Arguments of", name, "match returned addresses:", same)
    assert arguments[-1][1][-1] == address(values[-1])
    if len(values) == 2:
        assert address(values[0]) != address(values[1])
        if len(arguments) == 1:
            assert arguments[0][1][-2:] == [address(v) for v in values]
        else:
            assert arguments[0][1][-1] == arguments[1][1][0] == address(values[0])
    print("Results", [v.numpy().tolist() for v in values])
    return values


def failure(exe, bad_x, args):
    calls = []

    def record(_func, name, before, _ret, *values):
        if before:
            calls.append(str(name))

    vm = relax.VirtualMachine(exe, tvm.cpu())
    vm.set_instrument(record)
    try:
        vm["main"](tvm.nd.array(bad_x), *args[1:])
    except (ValueError, TypeError, tvm.error.TVMError) as err:
        print("Rejected", bad_x.shape, bad_x.dtype, str(err).splitlines()[-1])
        print("Calls", calls)
        assert "vm.builtin.alloc_storage" not in calls and FN not in calls
    else:
        raise AssertionError("expected a VM input check failure")


if __name__ == "__main__":
    info = tvm.support.libinfo()
    print("TVM", tvm.__version__, info["GIT_COMMIT_HASH"], "LLVM", info["LLVM_VERSION"])
    x = np.array([[1, -2, 3], [0, 1, -1]], "float32")
    w = np.array([[1, 0], [2, -1], [1, 2]], "float32")
    b = np.array([0.5, -0.5], "float32")
    args = tuple(map(tvm.nd.array, (x, w, b)))
    added = x @ w + b
    y = np.maximum(added, 0)
    fused = relax.get_pipeline("zero")(AffineRelu)
    print("[1] Inline attempts")
    inline = scheduled(fused)
    for label, mod, expected_calls, count in (
        ("direct", AffineRelu, ["matmul", "add", "relu"], None),
        ("zero", fused, [FN], 2),
        ("inline", inline, [FN], 1),
    ):
        print("\n[2] Build input", label)
        print(mod.script())
        if count is not None:
            assert len(mod[FN].body.block.alloc_buffers) == count
        with tvm.transform.PassContext(instruments=[Stages()] if label == "zero" else []):
            exe = tvm.compile(mod, target=TARGET)
        if count is not None:
            compute_body(exe)
        print("VM", label)
        print(exe.as_text())
        run(exe, args, [y], expected_calls)
        if label == "zero":
            print("[3] Export, reload, change data and test input checks")
            with TemporaryDirectory() as directory:
                path = str(Path(directory) / "model.so")
                exe.export_library(path)
                loaded = tvm.runtime.load_module(path)
                (first,) = run(loaded, args, [y], [FN])
                changed = np.array([0.5, 4], "float32")
                run(loaded, (*args[:2], tvm.nd.array(changed)),
                    [np.maximum(x @ w + changed, 0)], [FN])
                np.testing.assert_array_equal(first.numpy(), y)
                print("First result still", first.numpy().tolist())
                failure(loaded, x[:1], args)
                failure(loaded, x.astype("float64"), args)

    print("\n[4] Also return the pre-activation")
    pair = tvm.compile(relax.get_pipeline("zero")(ReturnAdded), target=TARGET)
    print(pair.as_text())
    run(pair, args, [added, y], ["fused_matmul_add", "relu"])

    print("[5] Same two outputs, one handwritten PrimFunc")
    print(Pair.script())
    both = tvm.compile(Pair, target=TARGET)
    print(both.as_text())
    run(both, args, [added, y], ["both"])
