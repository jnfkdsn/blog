"""Run with the experiment's Python to enable VS Code source links in the blog."""

import re
from pathlib import Path

import torch


def main():
    commit = torch.version.git_version or ""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise SystemExit("当前 PyTorch 安装未提供完整的 Git commit。")
    package = Path(torch.__file__).resolve().parent
    link = Path(__file__).resolve().parents[1] / ".sources" / "pytorch" / commit / "torch"
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists() and not link.is_symlink():
        link.symlink_to(package, target_is_directory=True)
    elif link.resolve() != package:
        raise SystemExit(f"{link} 已指向其他源码，请核对目录：{link.resolve()}")
    print(f"{link} -> {package}")


if __name__ == "__main__":
    main()
