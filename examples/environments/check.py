"""Compare one lab's starting environment or a named extension with the recorded release."""
import argparse
import json
import os
from importlib import metadata
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

RELEASE = json.loads(Path(__file__).with_name("releases.json").read_text(encoding="utf-8"))
PROFILES = RELEASE["profiles"]
LABS = RELEASE["labs"]


def inspect(name):
    spec = PROFILES[name]
    if "extends" in spec:
        yield from inspect(spec["extends"])
    if "python" in spec:
        yield "Python", "%d.%d" % sys.version_info[:2], spec["python"]
    if "minimum" in spec:
        required = tuple(map(int, spec["minimum"].split(".")))
        if sys.version_info[:2] < required:
            yield "Python", platform.python_version(), spec["minimum"] + "+"
    if "platform" in spec:
        yield "platform", platform.system() + " " + platform.machine(), spec["platform"]
    for key, version in spec.get("packages", {}).items():
        try:
            actual = metadata.version(key)
        except metadata.PackageNotFoundError:
            actual = None
        yield key, actual, version
    for tool, version in spec.get("tools", {}).items():
        path = shutil.which(tool)
        actual = None
        if path:
            try:
                flag = "-V" if tool in ("iverilog", "vvp") else "--version"
                data = subprocess.check_output([path, flag], stderr=subprocess.STDOUT,
                                               text=True, errors="replace", timeout=10)
                if tool == "nvcc":
                    match = re.search(r"\bV(\d+\.\d+\.\d+)", data)
                else:
                    match = re.search(r"\b(\d+\.\d+(?:\.\d+)?)(?![\w.])", data)
                actual = match[1] if match else "无法辨认版本"
            except (OSError, subprocess.SubprocessError) as exc:
                actual = str(exc)
        yield tool, actual, version
    if "llvm_files" in spec:
        default = Path(shutil.which("mlir-opt") or ".").resolve().parent.parent
        llvm = Path(os.environ.get("LLVM", default))
        for tool in ("mlir-opt", "mlir-translate", "llc"):
            yield tool + " 路径", str(Path(shutil.which(tool) or ".").resolve()), str((llvm / "bin" / tool).resolve())
        for filename in spec["llvm_files"]:
            yield str(llvm / filename), "存在" if (llvm / filename).is_file() else None, "存在"
    if "runtime" in spec:
        try:
            import tvm
            info = tvm.support.libinfo()
            actual = {"version": tvm.__version__, "llvm": info.get("LLVM_VERSION"),
                      "commit": info.get("GIT_COMMIT_HASH")}
        except Exception as exc:
            print("TVM 加载失败", exc, file=sys.stderr)
            actual = {}
        for key, value in spec["runtime"].items():
            yield "TVM " + key, actual.get(key), value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="列出首条命令和扩展实验分别使用的环境")
    mode.add_argument("--lab", choices=LABS, help="只检查首条命令")
    mode.add_argument("--profile", choices=PROFILES, help="检查指定的参考环境")
    args = parser.parse_args()
    print("教材实验", RELEASE["edition"], "· Python", platform.python_version())
    if args.list:
        for key, (first, *more) in LABS.items():
            print(key, "·", first, PROFILES[first]["label"], "· 扩展", ", ".join(more) or "—")
        return 0
    name = args.profile or LABS[args.lab][0]
    print(name, PROFILES[name]["label"])
    mismatch = False
    for item, actual, expected in inspect(name):
        if actual != expected:
            print(f"差异  {item}  本机 {actual or '未找到'}  参考 {expected}")
            mismatch = True
        else:
            print(f"符合  {item}  {actual}")
    if mismatch:
        print("与参考记录有差异。请核对对应手册，已安装的版本仍可能可用。")
    else:
        print("所查项目符合记录。请继续运行实验，另行确认数值与设备。")
    return int(mismatch)


if __name__ == "__main__":
    sys.exit(main())
