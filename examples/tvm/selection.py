"""Run in a fresh process with TVM v0.20.0, LLVM and a local C++ toolchain."""

from tempfile import TemporaryDirectory

import numpy as np
import tvm
from tvm import meta_schedule as ms, relax
from tvm.script import ir as I, relax as R, tir as T

from first_build import AffineRelu


@I.ir_module
class Matmul:
    @T.prim_func
    def main(A: T.Buffer((32, 32), "float32"),
             B: T.Buffer((32, 32), "float32"),
             C: T.Buffer((32, 32), "float32")):
        T.func_attr({"tir.noalias": True})
        for i, j, k in T.grid(32, 32, 32):
            with T.block("C"):
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                with T.init():
                    C[vi, vj] = T.float32(0)
                C[vi, vj] = C[vi, vj] + A[vi, vk] * B[vk, vj]


@I.ir_module
class ExternalAffine:
    @R.function
    def main(x: R.Tensor((2, 3), "float32"),
             weight: R.Tensor((3, 2), "float32"),
             bias: R.Tensor((2,), "float32")) -> R.Tensor((2, 2), "float32"):
        with R.dataflow():
            result = R.call_dps_packed(
                "course.affine_relu", (x, weight, bias),
                out_sinfo=R.Tensor((2, 2), "float32"),
            )
            R.output(result)
        return result


TARGET = "llvm -num-cores=1"


def sample_eight(work_dir):
    return ms.tune_tir(
        mod=Matmul, target=TARGET, work_dir=work_dir,
        max_trials_global=8, num_trials_per_iter=4, num_tuning_cores=1,
        builder=ms.builder.LocalBuilder(max_workers=1),
        runner=ms.runner.LocalRunner(evaluator_config=ms.runner.EvaluatorConfig(
            number=1, repeat=3, min_repeat_ms=0)),
        cost_model="random", strategy="replay-trace", seed=0,
    )


def tune(work_dir):
    database = sample_eight(work_dir)
    records = database.get_all_tuning_records()
    assert records and all(int(r.target.attrs["num-cores"]) == 1 for r in records)
    query = ms.tir_integration.compile_tir
    first = query(database, Matmul, TARGET)
    second = query(database, Matmul, "llvm -num-cores=2")
    assert first is not None and second is not None
    assert tvm.ir.structural_equal(first.mod, second.mod)

    split = tvm.tir.Schedule(Matmul)
    _, j, _ = split.get_loops(split.get_block("C"))
    split.split(j, factors=[None, 8])
    missing = query(database, split.mod, TARGET)
    assert missing is None

    zero = relax.get_pipeline("zero")
    plain = zero(AffineRelu)
    with database, tvm.target.Target(TARGET):
        attempted = zero(AffineRelu)
    assert tvm.ir.structural_equal(plain, attempted)
    # Only the original target is built and executed.
    lib = tvm.tir.build(first.mod, target=TARGET)
    rng = np.random.default_rng(0)
    a, b = [rng.normal(size=(32, 32)).astype("float32") for _ in range(2)]
    out = tvm.nd.empty((32, 32), "float32")
    lib(tvm.nd.array(a), tvm.nd.array(b), out)
    np.testing.assert_allclose(out.numpy(), a @ b, rtol=1e-4, atol=1e-5)

    print("[1] JSONDatabase")
    print("records:", len(records))
    print("recorded targets:", sorted({str(r.target) for r in records}))
    ranked = database.get_top_k(records[0].workload, len(records))
    print("valid records, fastest mean first (microseconds)")
    print("rank   mean    individual measurements")
    for rank, record in enumerate(ranked, start=1):
        times = [float(t) * 1e6 for t in record.run_secs]
        print(f"{rank:4} {np.mean(times):6.3f}   ", *(f"{t:.3f}" for t in times))
    print("queries: llvm -num-cores=1 and llvm -num-cores=2")
    print("both hit, structurally equal scheduled modules")
    print("pre-split module with the original target:", missing)
    print("zero(AffineRelu) with this database and target: unchanged")
    print("Best record (including decisions)")
    print("\n".join(ranked[0].trace.as_python()))
    print("Input to tir.build")
    print(first.mod.script())
    print("built for", TARGET, "max absolute error:", np.max(np.abs(out.numpy() - a @ b)))


def boundary():
    from tvm.relax.dpl import is_op, wildcard

    mm = is_op("relax.matmul")(wildcard(), wildcard())
    added = is_op("relax.add")(mm, wildcard())
    pattern = is_op("relax.nn.relu")(added)
    extract = relax.transform.FuseOpsByPattern(
        [("course.affine_relu", pattern)], annotate_codegen=True)
    # Keep this model separate from the manually named PackedFunc below.
    region = extract(AffineRelu)
    print("\n[3] Pattern on original graph")
    print(region.script())
    assert any(f.attrs and "Codegen" in f.attrs for f in region.functions.values())
    ordinary = relax.transform.ToNonDataflow()(AffineRelu)
    assert tvm.ir.structural_equal(extract(ordinary), ordinary)
    print("Pattern on ordinary bindings: unchanged")
    print("Explicit call in dataflow:", ExternalAffine.script())
    after = extract(ExternalAffine)
    assert tvm.ir.structural_equal(after, ExternalAffine)
    print("Pattern on explicit packed call: unchanged")


def external():
    executable = tvm.compile(ExternalAffine, target=TARGET)
    print("\n[2] Compiled before registration")
    print(executable.as_text().rstrip())
    try:
        relax.VirtualMachine(executable, tvm.cpu())
    except tvm.error.TVMError as error:
        message = "Cannot find PackedFunc course.affine_relu"
        if message not in str(error):
            raise
        print("VM initialization:", message)
    else:
        raise AssertionError("Run in a fresh process without course.affine_relu")

    labels = []

    @tvm.register_func("course.affine_relu")
    def affine_relu(x, weight, bias, output):
        labels.append("A")
        value = np.maximum(x.numpy() @ weight.numpy() + bias.numpy(), 0)
        output.copyfrom(value)

    vm = relax.VirtualMachine(executable, tvm.cpu())
    x = np.array([[1, -2, 3], [0, 1, -1]], dtype="float32")
    w = np.array([[1, 0], [2, -1], [1, 2]], dtype="float32")
    b = np.array([0.5, -0.5], dtype="float32")
    y = vm["main"](tvm.nd.array(x), tvm.nd.array(w), tvm.nd.array(b))
    np.testing.assert_array_equal(y.numpy(), np.maximum(x @ w + b, 0))
    print("new VM with the same executable after registration:", y.numpy().tolist())

    @tvm.register_func("course.affine_relu", override=True)
    def replacement(x, weight, bias, output):
        labels.append("B")
        output.copyfrom(np.maximum(x.numpy() @ weight.numpy() + bias.numpy(), 0))

    labels.clear()
    new_vm = relax.VirtualMachine(executable, tvm.cpu())
    for caller in (vm, new_vm, vm):
        out = caller["main"](*map(tvm.nd.array, (x, w, b)))
        np.testing.assert_array_equal(out.numpy(), y.numpy())
    print("After override, old/new/old VM callbacks:", labels)
    assert labels == ["A", "B", "A"]


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        tune(directory)
    external()
    boundary()
