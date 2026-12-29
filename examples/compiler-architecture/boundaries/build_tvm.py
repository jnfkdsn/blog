"""Compare two ways to execute the same Relax program in Apache TVM 0.20."""
from pathlib import Path
import re
import sys

import tvm
from tvm import relax
from tvm.script import ir as I, relax as R


@I.ir_module
class Final:
    @R.function
    def main(x: R.Tensor((2, 3), "float32"), w: R.Tensor((3, 2), "float32"),
             b: R.Tensor((2,), "float32")) -> R.Tensor((2, 2), "float32"):
        c = R.matmul(x, w)
        y = R.nn.relu(R.add(c, b))
        return y


@I.ir_module
class Both:
    @R.function
    def main(x: R.Tensor((2, 3), "float32"), w: R.Tensor((3, 2), "float32"),
             b: R.Tensor((2,), "float32")) -> R.Tuple(
                 R.Tensor((2, 2), "float32"), R.Tensor((2, 2), "float32")):
        c = R.matmul(x, w)
        y = R.nn.relu(R.add(c, b))
        return c, y


def build(root, model, outputs, mode):
    tag = f"{outputs}-{mode}"
    executable = relax.build(model, target="llvm -num-cores=1", exec_mode=mode)
    vm = executable.as_text()
    llvm, = [m.get_source() for m in executable.mod.imported_modules if m.type_key == "llvm"]
    names = re.findall(r"^define dllexport i32 @([^(]+)", llvm, re.M)
    assert ("__vmtir__main" in names) == ("vm_tir_func" in vm) == (mode == "compiled")
    assert sorted(n for n in names if n != "__vmtir__main") == ["add", "matmul", "relu"]
    print(tag, "LLVM exports", *names)
    (root / (tag + ".txt")).write_text(vm)
    (root / (tag + ".ll")).write_text(llvm)
    executable.export_library(str(root / (tag + ".so")))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    info = tvm.support.libinfo()
    print(tvm.__version__, info["GIT_COMMIT_HASH"], "LLVM", info["LLVM_VERSION"])
    for model, outputs in ((Final, "one"), (Both, "pair")):
        (folder / (outputs + ".py")).write_text(model.script() + "\n")
        for mode in ("bytecode", "compiled"):
            build(folder, model, outputs, mode)
