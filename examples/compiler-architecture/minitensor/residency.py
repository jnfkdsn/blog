"""Separate calls to the same linear program. Replay with bytes or actual PTX."""
from argparse import ArgumentParser
from ctypes import memmove
from pathlib import Path
from subprocess import run

import mt
from runtime.host import Buffer
from targets.resident import Service
from test_targets import inputs, layer, reject


def read(blob, shape):
    buf = Buffer(shape)
    if len(blob) != len(bytes(buf.data)):
        raise ValueError("wrong payload size")
    memmove(buf.data,blob,len(blob))
    return buf.read()


def expected(source, x, w, b):
    y, = source.reference(x,w,b)
    return bytes(Buffer([8,5],y).data)


class Replay:
    """Model only. Keep handles live and check that no released data is used."""
    def __init__(self, source):
        self.source = source
        self.parts = {}
        self.waits = self.serial = 0

    def upload(self,data):
        self.serial += 1
        self.parts[self.serial] = data
        return self.serial

    def release(self,key):
        del self.parts[key]

    def dot(self,x,w):
        self.waits += 1
        return read(x,[8,3]), read(self.parts[w],[3,5])

    def post(self,work,b):
        self.waits += 1
        return expected(self.source,*work,read(self.parts[b],[5]))


def history(source, device, bundle, change):
    def cpu(x,snap):
        if bundle:
            return run([bundle.dest/"host","cpu","1","run"],check=True,
                       input=snap.w+snap.bias+x,capture_output=True).stdout
        return expected(source,read(x,[8,3]),read(snap.w,[3,5]),read(snap.bias,[5]))

    print("history",change)
    s = Service(device,cpu)
    x,w,b = inputs(8,3,5)
    newer = [a+8 for a in b] if change=="bias" else b
    weights = [[a-2 for a in row] for row in w] if change=="weight" else w
    other = list(reversed(x))
    s.publish(w,b.copy())
    before = expected(source,x,w,b)
    after = expected(source,x,weights,newer)
    assert (before != after) == (change != "stable")
    # Control: without an existing copy, a single request would use the CPU.
    assert s.begin("cold",x) == before and not s.copies
    assert s.begin("A",x,seed=True) is None
    assert s.begin("B",other) is None
    reject(ValueError,"two live",lambda: s.begin("over",x))
    assert s.finish("B") == expected(source,other,w,b)
    reject(ValueError,"numbers",lambda: s.publish(weights,[3.]))
    assert s.active.generation==7
    if change!="stable":
        submitted = newer.copy()
        s.publish(weights,submitted)
        submitted[0] = -999.  # changing a caller list must not edit the snapshot
    assert s.begin("C",x) is None
    assert s.finish("C") == after
    assert s.finish("A") == before  # launch A's post only now
    assert set(s.copies) == set(s.keys(s.active))
    assert s.peak == s.uploaded == {"stable":80,"bias":100,"weight":140}[change]
    assert device.waits == 6
    print("first row A,C",read(before,[8,5])[0],read(after,[8,5])[0])
    print("wire",s.uploaded+3*(96+160),"peak parameters",s.peak,
          "retained",sum(len(k[1]) for k in s.copies),"parameter waits",device.waits)


def demo(folder,tool):
    source = layer(8,3,5,"Y")
    if folder:
        from targets.driver import Device
        bundle = mt.compile(source,output=folder,tool=tool,target="cuda")
        x,w,b = inputs(8,3,5)
        for v in (x,list(reversed(x)),x):
            results,log = bundle.invoke([(v,w,b)])
            assert "wire=336" in log
            assert results == [source.reference(v,w,b)]
        print("separate CUDA calls", 3*336)
    else:
        print("model only, separate CUDA payload",3*336)
    for change in ("stable","bias","weight"):
        if folder:
            with Device(bundle.dest) as dev:
                history(source,dev,bundle,change)
        else:
            history(source,Replay(source),None,change)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--gpu",type=Path,help="new bundle directory, requires actual CUDA")
    cli.add_argument("--tool",type=Path,default=Path("runs/build/mt-opt"))
    opt = cli.parse_args()
    if not __debug__:
        cli.error("run without -O")
    demo(opt.gpu,opt.tool)
