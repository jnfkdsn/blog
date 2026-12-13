"""Measure a single known schedule for a fused op and replay it in a model."""
from tempfile import TemporaryDirectory

import numpy as np
import tvm
from tvm import meta_schedule as ms, relax

from first_build import AffineRelu

TARGET = "llvm -num-cores=1"
FN = "fused_matmul_add_relu"


def inline_add(sch):
    sch.compute_inline(sch.get_block("T_add"))


def measure(func, directory):
    return ms.tune_tir(
        mod=func, target=TARGET, work_dir=directory,
        space=ms.space_generator.ScheduleFn(inline_add, postprocs=[]),
        max_trials_global=1, num_trials_per_iter=1, num_tuning_cores=1,
        builder=ms.builder.LocalBuilder(max_workers=1),
        runner=ms.runner.LocalRunner(), cost_model="random",
        strategy="replay-trace", seed=0,
    )


if __name__ == "__main__":
    zero = relax.get_pipeline("zero")
    original = zero(AffineRelu)
    with TemporaryDirectory() as directory:
        database = measure(original[FN], directory)
        record, = database.get_all_tuning_records()
        assert record.run_secs and 0 < float(record.run_secs[0]) < 1e10
        with database, tvm.target.Target(TARGET):
            changed = zero(AffineRelu)

        print("[replay]", tvm.__version__, tvm.support.libinfo()["GIT_COMMIT_HASH"])
        print("Measured one candidate. Recorded instructions")
        print("\n".join(record.trace.as_python()))
        print("Model before applying the database")
        print(original.script())
        print("Model after applying the database, input to tvm.compile")
        print(changed.script())
        assert changed[FN].attrs["tir.is_scheduled"]
        manual = tvm.tir.Schedule(original)
        manual.compute_inline(manual.get_block("T_add", func_name=FN))
        # Compare complete modules so GlobalVars are matched by their definitions.
        reference = tvm.IRModule(manual.mod.functions, attrs=manual.mod.attrs)
        reference[FN] = reference[FN].with_attr("tir.is_scheduled", True)
        tvm.ir.assert_structural_equal(changed, reference)
        print("Same main. Fused function matches handwritten inline with the schedule flag.")

    exe = tvm.compile(changed, target=TARGET)
    vm = relax.VirtualMachine(exe, tvm.cpu())
    x = np.array([[1, -2, 3], [0, 1, -1]], dtype="float32")
    w = np.array([[1, 0], [2, -1], [1, 2]], dtype="float32")
    b = np.array([0.5, -0.5], dtype="float32")
    y = vm["main"](*map(tvm.nd.array, (x, w, b)))
    np.testing.assert_array_equal(y.numpy(), np.maximum(x @ w + b, 0))
    print("VM output", y.numpy().tolist())
