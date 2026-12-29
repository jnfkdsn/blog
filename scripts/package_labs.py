"""Build portable lab ZIPs from the same allowlisted files as the site's downloads."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "docs/public/examples"
LABS = json.loads(Path(__file__).with_name("labs.json").read_text(encoding="utf-8"))
PAGES = json.loads(Path(__file__).with_name("lab-pages.json").read_text(encoding="utf-8"))
if not {p["pack"] for p in PAGES if "pack" in p} <= LABS.keys():
    raise ValueError("Unknown handbook package")
ENV = json.loads((ROOT / "examples/environments/releases.json").read_text(encoding="utf-8"))
if set(ENV["labs"]) != set(LABS):
    raise ValueError("Every download must have a starting profile in examples/environments/releases.json")


def lab_entries(lab):
    """Only explicitly listed units get a reader entry. Other includes can be dependencies."""
    first = dict(title=lab.get("entryTitle", "本单元手册"), folder=lab["include"][0],
                 command=lab["command"], expect=lab["expect"])
    return [first, *lab.get("additionalEntries", [])]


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
    for entry in lab_entries(lab):
        if entry["folder"] + "/README.md" not in names:
            raise ValueError(f"Missing manual for {entry['folder']} in {lab['title']}")
    return sorted(names)


def package(key, lab, destination):
    first = ENV["labs"][key][0]
    entries = lab_entries(lab)
    # Prefer the handbook title when a quick-start step points to the same file.
    titles = {"https://jnfkdsn.github.io/blog/book/labs/": "课程实验"}
    for page in PAGES:
        if page.get("pack") == key:
            titles.setdefault("examples/" + page["source"], page["title"])
    steps = []
    for entry in entries:
        folder = "examples/" + entry["folder"]
        titles.setdefault(folder + "/README.md", entry["title"])
        heading = f"## {entry['title']}\n\n" if len(entries) > 1 else ""
        steps.append(f"{heading}```sh\ncd {folder}\n{entry['command']}\n```\n\n{entry['expect']}")

    links = [f"[{title}]({url})" for url, title in titles.items()]
    intro = f"""# {lab['title']}

{' · '.join(links)}

完整解压。以下命令从这份 README 所在目录运行。第一项实验使用 {ENV['profiles'][first]['label']}。

随包提供 [环境矩阵](examples/environments/README.md)和[版本记录](examples/environments/RELEASES.md)（{ENV['edition']}）。如已装 Python，可先在此运行 `python3 examples/environments/check.py --lab {key}` 检查起步条件。扩展实验另选环境。

"""
    if len(entries) > 1:
        intro += "任选一组开始。切换实验组时，先回到这份 README 所在的目录。\n\n"
    intro += "\n\n".join(steps)
    intro += """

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
