"""Worked review: trace two masked products from Python source to x86-64."""
import ast
import ctypes
import inspect
from pathlib import Path
import sys
import tempfile

from native import CheckError, check_tools, run


def square(x):
    return (x & 255) * (x & 255)


def mixed(x):
    return (x & 255) * (x & 127)


def product_ir(source):
    """Accept only the two-mask form. Emit each occurrence separately."""
    func, = ast.parse(source).body
    stmt, = func.body
    if not (isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.BinOp)
            and isinstance(stmt.value.op, ast.Mult)):
        raise CheckError("示范只接受两个掩码表达式相乘")
    lines = ["module {", "  func.func @score(%x: i32) -> i32 {"]
    for i, term in enumerate((stmt.value.left, stmt.value.right)):
        if not (isinstance(term, ast.BinOp) and isinstance(term.op, ast.BitAnd)
                and isinstance(term.left, ast.Name) and term.left.id == "x"
                and isinstance(term.right, ast.Constant) and type(term.right.value) is int
                and 0 <= term.right.value <= 255):
            raise CheckError("每个因子应为 x 与一个 0 到 255 的整数字面量按位与")
        lines.append(f"    %mask{i} = arith.constant {term.right.value} : i32")
        lines.append(f"    %part{i} = arith.andi %x, %mask{i} : i32")
    lines += ["    %v = arith.muli %part0, %part1 : i32", "    return %v : i32", "  }", "}"]
    return "\n".join(lines) + "\n"


def examine(source, folder, cse, function):
    folder.mkdir()
    selected = folder / "selected.mlir"
    lowered = folder / "lowered.mlir"
    ir = folder / "program.ll"
    obj = folder / "program.o"
    lib = folder / "score.so"
    text = folder / "text.bin"
    run(["mlir-opt", source, *(["--cse"] if cse else []), "-o", selected])
    run(["mlir-opt", selected, "--convert-arith-to-llvm", "--convert-func-to-llvm",
         "--reconcile-unrealized-casts", "-o", lowered])
    run(["mlir-translate", lowered, "--mlir-to-llvmir", "-o", ir])
    run(["llc", "-O2", "-relocation-model=pic", "-filetype=obj", ir, "-o", obj])
    (folder / "disassembly.txt").write_text(run(["objdump", "-dr", obj]))
    run(["objcopy", "-O", "binary", "--only-section=.text", obj, text])
    run(["cc", "-shared", obj, "-o", lib])
    score = ctypes.CDLL(str(lib)).score
    score.argtypes = [ctypes.c_uint32]
    score.restype = ctypes.c_uint32
    inputs = [*range(256), 256, 384, 0xFFFFFF80, 0xFFFFFFFF]
    with (folder / "calls.tsv").open("w") as output:
        print("x\tpython\tnative", file=output)
        for x in inputs:
            expected, actual = function(x), score(x)
            print(x, expected, actual, sep="\t", file=output)
            if expected != actual:
                raise CheckError(f"{folder} x={x}，Python 得到 {expected}，实际 {actual}")
    code = text.read_bytes()
    if not code:
        raise CheckError("没有提取到 .text，请查看 program.o 的节名")
    print(f'  {folder.name}: andi={selected.read_text().count("arith.andi")}  '
          f'and i32={ir.read_text().count("and i32 ")}  calls={len(inputs)}')
    return code


def main():
    check_tools()
    runs = Path(__file__).resolve().parent / "runs"
    runs.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="review-", dir=runs))
    print("记录", root, flush=True)
    for function in (square, mixed):
        folder = root / function.__name__
        folder.mkdir()
        expr = inspect.getsource(function)
        (folder / "source.py").write_text(expr)
        source = folder / "input.mlir"
        source.write_text(product_ir(expr))
        print(function.__name__, "x=128 →", function(128))
        first = examine(source, folder / "plain", False, function)
        second = examine(source, folder / "cse", True, function)
        print("  .text 字节" + ("相同" if first == second else "不同"))


if __name__ == "__main__":
    try:
        main()
    except (CheckError, OSError) as error:
        sys.exit(f"[check] {error}")
