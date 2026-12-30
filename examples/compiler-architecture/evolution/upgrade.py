"""Run the same ELF executable against three implementations (Linux, glibc)."""
import os
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def demo():
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        def cc(*args):
            run(["cc","-O2","-std=c11", *args],cwd=work,check=True)
        for name,flags in (("old",["-DVERSION=1"]),("new",["-DVERSION=2"]),
                           ("wrapped",["-DVERSION=2","-DCOMPAT"])):
            directory = work/name
            directory.mkdir()
            cc(*flags,"-fPIC","-shared","-Wl,-soname,libprob.so",ROOT/"prob.c",
               "-lm","-o",directory/"libprob.so")
        cc(ROOT/"caller.c","-Lold","-lprob","-o","client")
        for name in ("old","new","wrapped"):
            env = dict(os.environ,LD_LIBRARY_PATH=str(work/name),LD_BIND_NOW="1",LC_ALL="C")
            call = run([work/"client"],env=env,capture_output=True,text=True)
            if name=="new":
                assert call.returncode and "undefined symbol: prob_v1" in call.stderr,call
                print(name, "rejected before main: missing prob_v1")
                continue
            call.check_returncode()
            if name=="old":
                before = call.stdout
            assert before==call.stdout
            print(name, *call.stdout.split())


if __name__=="__main__":
    demo()
