"""Keep both outputs of ReturnAdded while delegating only the affine part."""
import numpy as np
import tvm
from tvm import relax
from tvm.script import ir as I, relax as R

from fusion import ReturnAdded
from runtime import TARGET, run


@I.ir_module
class Mixed:
    @R.function
    def main(x: R.Tensor((2, 3), "float32"), weight: R.Tensor((3, 2), "float32"),
             bias: R.Tensor((2,), "float32")):
        with R.dataflow():
            added = R.call_dps_packed(
                "course.affine", (x, weight, bias),
                out_sinfo=R.Tensor((2, 2), "float32"),
            )
            result = R.nn.relu(added)
            R.output(added, result)
        return added, result


if __name__ == "__main__":
    print(tvm.__version__, tvm.support.libinfo()["GIT_COMMIT_HASH"])
    hits = []

    @tvm.register_func("course.affine")
    def affine(x, weight, bias, output):
        hits.append("affine")
        output.copyfrom(x.numpy() @ weight.numpy() + bias.numpy())

    x = np.array([[1, -2, 3], [0, 1, -1]], dtype="float32")
    w = np.array([[1, 0], [2, -1], [1, 2]], dtype="float32")
    for program, producer in [(ReturnAdded, "fused_matmul_add"), (Mixed, "course.affine")]:
        mod = relax.get_pipeline("zero")(program)
        assert relax.analysis.well_formed(mod)
        print(program.__name__, "input to tvm.compile")
        print(mod.script())
        exe = tvm.compile(mod, target=TARGET)
        print(exe.as_text())
        hits.clear()
        for bias in ([0.5, -0.5], [-4.0, 5.0]):
            b = np.asarray(bias, dtype="float32")
            added = x @ w + b
            expected = [added, np.maximum(added, 0)]
            run(exe, list(map(tvm.nd.array, (x, w, b))), expected, [producer, "relu"])
        print("External callbacks", hits)
        assert hits == (["affine", "affine"] if program is Mixed else [])
