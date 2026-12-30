"""Build native functions and fixed-interpreter data plans from the same widths."""
import argparse
from pathlib import Path
from subprocess import run

ROOT = Path(__file__).resolve().parent


def emit(n):
    if not 1 <= n <= 6:
        raise ValueError("unsupported width")
    # A knows the width and always regenerates scores. B encodes each second read.
    masks = [sum(1<<j for j in range(min(n,limit))) for limit in (0,4)]
    return f"""
static int compiled_{n}(Source *src, Answer *out) {{
  if (src->once) return 0;
  double hi = -INFINITY, den = 0;
  int at = 0;
  for (int j=0; j<{n}; j++) {{
    double v = score(src,j);
    if (v > hi) {{ hi=v; at=j; }}
  }}
  for (int j=0; j<{n}; j++) den += exp(score(src,j)-hi);
  *out = (Answer){{at, 1./den}};
  return 1;
}}
static const Plan variants_{n}[2] = {{{{{n},{masks[0]}}},{{{n},{masks[1]}}}}};
"""


def build(folder):
    folder.mkdir(parents=True)
    (folder/"program.inc").write_text("".join(emit(n) for n in (4,6)))
    run(["cc","-O2","-std=c11","-ffp-contract=off","-I.",ROOT/"machine.c","-lm",
         "-o","winner"],cwd=folder,check=True)
    run(["./winner"],cwd=folder,check=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory",type=Path,help="fresh build folder")
    build(cli.parse_args().directory)
