"""Build portable lab ZIPs from the same allowlisted files as the site's downloads."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "docs/public/examples"
LABS = json.loads(Path(__file__).with_name("labs.json").read_text(encoding="utf-8"))
ENV = json.loads((ROOT / "examples/environments/releases.json").read_text(encoding="utf-8"))
if set(ENV["labs"]) != set(LABS):
    raise ValueError("Every download must have a starting profile in examples/environments/releases.json")


def published_files(lab):
    # Recover the original Markdown rather than packaging the browser's .md.txt.
    names = set()
    excluded = [PUBLIC / name for name in lab.get("exclude", [])]
    for part in [*lab["include"], "environments"]:
        path = PUBLIC / part
        if not path.exists() or not path.resolve().is_relative_to(PUBLIC):
            raise ValueError(f"Missing or invalid lab dependency: {part}")
        paths = path.rglob("*") if path.is_dir() else [path]
        for file in paths:
            if file.is_file() and not any(file.is_relative_to(base) for base in excluded):
                name = file.relative_to(PUBLIC).as_posix()
                names.add(name[:-4] if name.endswith(".md.txt") else name)
    if lab["include"][0] + "/README.md" not in names:
        raise ValueError(f"Missing manual for {lab['title']}")
    return sorted(names)


def package(key, lab, destination):
    folder = "examples/" + lab["include"][0]
    first = ENV["labs"][key][0]
    intro = f"""# {lab['title']}

[课程实验](https://jnfkdsn.github.io/blog/book/labs/) · [本单元手册]({folder}/README.md)

完整解压。以下命令从这份 README 所在目录运行。第一项实验使用 {ENV['profiles'][first]['label']}。

随包提供 [环境矩阵](examples/environments/README.md)和[版本记录](examples/environments/RELEASES.md)（{ENV['edition']}）。如已装 Python，可先在此运行 `python3 examples/environments/check.py --lab {key}` 检查起步条件。扩展实验另选环境。

```sh
cd {folder}
{lab['command']}
```

{lab['expect']}

保留 examples 内的相对路径。手册中指向 docs 的教材链接和另外的实验可在[完整仓库](https://github.com/jnfkdsn/blog)阅读。工具链和外部模型需另行准备。
"""
    with ZipFile(destination, "w") as output:
        def add(name, data):
            # Fixed timestamps and permissions keep repeated builds comparable.
            info = ZipInfo(key + "/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            output.writestr(info, data, compress_type=ZIP_DEFLATED)

        add("README.md", intro.encode("utf-8"))
        for name in published_files(lab):
            add("examples/" + name, (ROOT / "examples" / name).read_bytes())


if __name__ == "__main__":
    dest = PUBLIC / "labs"
    dest.mkdir(exist_ok=True)
    for key, lab in LABS.items():
        package(key, lab, dest / f"{key}.zip")
    print(f"Packaged {len(LABS)} lab downloads")
