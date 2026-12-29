"""Public lowering and independent caller. Only run tools and code you trust."""
import json
from pathlib import Path
import re
import shlex
import subprocess

from frontend import HERE


class CheckError(Exception):
    pass


def run(cmd, stdin="", stderr_file=None):
    try:
        result = subprocess.run(cmd, input=stdin, capture_output=True, text=True,
                                encoding="utf-8", timeout=60)
    except subprocess.TimeoutExpired as e:
        raise CheckError(f"{cmd[0]} 超时，未取得结论") from e
    if stderr_file:
        stderr_file.write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        detail = result.stderr.strip() or f"exit {result.returncode}"
        raise CheckError(f"{shlex.join(list(map(str, cmd)))}\n{detail}")
    return result.stdout


def check_tools():
    for tool in ("mlir-opt", "mlir-translate", "llc"):
        if not re.search(r"LLVM version 20\.1\.8\b", run([tool, "--version"])):
            raise CheckError(f"请在 PATH 中选择 LLVM/MLIR 20.1.8 的 {tool}")


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def artifact(stdout, folder, key="artifact", suffix=".mlir"):
    try:
        response = json.loads(stdout)
    except json.JSONDecodeError as e:
        raise CheckError("stdout 应当只包含一份 JSON 响应") from e
    if not isinstance(response, dict):
        raise CheckError("需要 JSON 对象")
    if "error" in response:
        raise CheckError(f"编译器报告失败 | {response['error']}")
    name = response.get(key)
    if not isinstance(name, str) or not name.endswith(suffix) or Path(name).is_absolute():
        raise CheckError(f"{key} 需要指向输出目录内的相对路径 *{suffix}")
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file() or not path.stat().st_size:
        raise CheckError("产物缺失、为空或位于本次输出目录之外")
    return path.read_bytes()


def request(command, stage, entry, source, folder, *, version=1, mode=None, width=None):
    folder.mkdir()
    # Give the compiler a private copy. The checked input remains available for replay.
    src = folder / ("input.mlir" if stage == "rewrite" else "input.json")
    src.write_bytes(source.read_bytes())
    dest = folder / "out"
    dest.mkdir()
    message = {"version": version, "stage": stage, "entry": entry,
               "input": str(src.resolve()), "output_dir": str(dest.resolve())}
    if mode is not None:
        message["mode"] = mode
    if width is not None:
        message["width"] = width
    payload = json.dumps(message, ensure_ascii=False) + "\n"
    (folder / "request.json").write_text(payload, encoding="utf-8")
    stderr = folder / "stderr.txt"
    stdout = run(command, payload, stderr)
    (folder / "response.json").write_text(stdout, encoding="utf-8")
    try:
        if stage == "recognize":
            ir = artifact(stdout, dest)
            response = json.loads(stdout)
            if response.get("decision") not in ("candidate", "ordered"):
                raise CheckError("decision 应为 candidate 或 ordered")
            reason = response.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise CheckError("需要在 reason 中说明构造候选或保留顺序实现的依据")
            return ir, response["decision"], reason
        if stage in ("scalar", "arrays"):
            return artifact(stdout, dest, suffix=".o"), artifact(stdout, dest, key="checkpoint")
        return artifact(stdout, dest)
    except CheckError as e:
        raise CheckError(f"{e}\n{stderr.read_text(encoding='utf-8').strip()}") from e


def link_object(obj, folder, symbol, caller):
    # Linux x86-64, little-endian ELF64 ET_REL. Symbols do not prove the C signature.
    if obj[:6] != b"\x7fELF\x02\x01" or obj[16:20] != b"\x01\x00\x3e\x00":
        raise CheckError("需要 Linux x86-64 可重定位目标文件")
    path = folder / "program.o"
    path.write_bytes(obj)
    symbols = run(["nm", "-g", "--defined-only", "-P", path])
    (folder / "symbols.txt").write_text(symbols, encoding="utf-8")
    if not any(line.startswith((symbol + " T ", symbol + " W ")) for line in symbols.splitlines()):
        raise CheckError(f"目标没有导出 {symbol} 函数")
    runtime = HERE.parent / "ir-construction/src/runtime.c"
    run(["cc", "-std=c11", "-no-pie", HERE / "host" / caller, runtime, path, "-o", folder / "call"])


def check_signature(llvm):
    # Inspect what reached LLVM. The workshop uses plain C types and calling convention.
    # LLVM prints function attribute groups (e.g. noinline) after the argument list.
    attrs = r"(?: #\d+)?(?: !dbg !\d+)?"
    signature = r"^define (?:dso_local )?i32 @ws_value\(i32 %[^, )]+, i32 %[^, )]+\)"
    if not re.search(signature + attrs + r" \{", llvm, re.M):
        raise CheckError("需要导出默认 C 调用约定的 i32 @ws_value(i32, i32)")
    external = r"^declare (?:dso_local )?i32 @outside\(i32\)"
    if "@outside(" in llvm and not re.search(external + attrs + "$", llvm, re.M):
        raise CheckError("outside 应由宿主提供，声明为 i32 @outside(i32)")


def build(folder, ir):
    folder.mkdir()
    source = folder / "program.mlir"
    source.write_bytes(ir)
    generic = run(["mlir-opt", source, "--strip-debuginfo", "--mlir-print-op-generic"])
    (folder / "generic.mlir").write_text(generic, encoding="utf-8")
    lowered = folder / "llvm.mlir"
    run(["mlir-opt", source, "--verify-each", "--arith-expand", "--convert-scf-to-cf",
         "--convert-to-llvm", "--reconcile-unrealized-casts", "-o", lowered])
    llvm = folder / "program.ll"
    run(["mlir-translate", "--mlir-to-llvmir", lowered, "-o", llvm])
    check_signature(llvm.read_text(encoding="utf-8"))
    obj = folder / "program.o"
    run(["llc", "-O0", "-filetype=obj", "-relocation-model=pic", llvm, "-o", obj])
    runtime = HERE.parent / "ir-construction" / "src" / "runtime.c"
    run(["cc", "-std=c11", HERE / "host/caller.c", runtime, obj, "-o", folder / "call"])
    return generic


def describe(pair, observation):
    flag, x = pair
    value, events = observation
    return f"({str(bool(flag)).lower()}, {x}) -> {value}  calls={events}"


def verify(folder, inputs, expected):
    stdin = "".join(f"{flag} {x}\n" for flag, x in inputs)
    (folder / "inputs.txt").write_text(stdin, encoding="utf-8")
    stdout = run([folder / "call"], stdin)
    (folder / "actual.txt").write_text(stdout, encoding="utf-8")
    lines = stdout.splitlines()
    if len(lines) != len(inputs):
        raise CheckError(f"应当返回 {len(inputs)} 行，实际 {len(lines)} 行")
    for line, pair, want in zip(lines, inputs, expected):
        try:
            value, *events = map(int, line.split())
        except ValueError as e:
            raise CheckError(f"无法读取宿主输出 {line!r}") from e
        if (value, events) != want:
            raise CheckError(f"源程序 {describe(pair, want)}\n实际   {describe(pair, (value, events))}")
