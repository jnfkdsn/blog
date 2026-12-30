"""CUDA 12 driver calls for the resident experiment only. Linux x86-64.

The caller provides freshly generated, trusted kernels for linear(8,3,5,"Y").
Each allocation has its own pinned staging storage. Failures abort the session.
"""
from ctypes import (CDLL, byref, cast, c_size_t, c_void_p as Ptr, memmove,
                    string_at, c_int)
from dataclasses import dataclass


@dataclass
class Memory:
    addr: Ptr
    host: Ptr
    ready: Ptr


class Device:
    def __init__(self, folder):
        self.folder = folder
        self.driver = CDLL("libcuda.so.1")
        self.waits = 0
        self.pinned = set()

    def call(self, name, *args):
        rc = getattr(self.driver,"cu"+name)(*args)
        if rc:
            raise RuntimeError(f"cu{name}: CUDA error {rc}")

    def new(self, name, *args):
        handle = Ptr()
        self.call(name,byref(handle),*args)
        return handle

    def __enter__(self):
        self.call("Init",0)
        dev, major, minor = c_int(), c_int(), c_int()
        self.call("DeviceGet",byref(dev),0)
        self.call("DeviceComputeCapability",byref(major),byref(minor),dev)
        if major.value < 8:
            raise RuntimeError("need sm_80+")
        print("CUDA",f"sm_{major.value}{minor.value}")
        self.ctx = self.new("CtxCreate_v2",0,dev)
        try:
            self.stream = self.new("StreamCreate",1)
            self.kernel = {}
            for name in ("dot","post"):
                data = (self.folder/name/"kernel.ptx").read_bytes()
                module = self.new("ModuleLoadData",data)
                self.kernel[name] = self.new("ModuleGetFunction",module,(name+"_kernel").encode())
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self,*exc):
        try:
            self.call("CtxSynchronize")
            for addr in self.pinned:
                self.call("MemFreeHost",Ptr(addr))
        finally:
            self.call("CtxDestroy_v2",self.ctx)

    def alloc(self, size):
        addr = self.new("MemAlloc_v2",c_size_t(size))
        host = self.new("MemAllocHost_v2",c_size_t(size))
        self.pinned.add(host.value)
        return Memory(addr,host,self.new("EventCreate",2))

    def release(self, mem):
        self.call("EventSynchronize",mem.ready)  # retire the staging area too
        self.call("MemFree_v2",mem.addr)
        self.call("MemFreeHost",mem.host)
        self.pinned.remove(mem.host.value)
        self.call("EventDestroy_v2",mem.ready)

    def upload(self, data):
        a = self.alloc(len(data))
        memmove(a.host,data,len(data))
        self.call("MemcpyHtoDAsync_v2",a.addr,a.host,c_size_t(len(data)),self.stream)
        self.call("EventRecord",a.ready,self.stream)
        return a

    def launch(self, name, stream, a, b, out):
        args = (Ptr*3)(*(cast(byref(x.addr),Ptr) for x in (a,b,out)))
        self.call("LaunchKernel",self.kernel[name],8,1,1,8,1,1,0,stream,args,None)

    def dot(self, data, w):
        s = self.new("StreamCreate",1)
        x, c = self.upload(data), self.alloc(160)
        for a in (x,w):
            self.call("StreamWaitEvent",s,a.ready,0)
        self.waits += 1  # count parameter waits only
        self.launch("dot",s,x,w,c)
        self.call("EventRecord",c.ready,s)
        return s,x,c

    def post(self, work, bias):
        s,x,c = work
        y = self.alloc(160)
        self.call("StreamWaitEvent",s,bias.ready,0)
        self.waits += 1
        self.launch("post",s,c,bias,y)
        self.call("MemcpyDtoHAsync_v2",y.host,y.addr,c_size_t(160),s)
        self.call("EventRecord",y.ready,s)
        self.call("EventSynchronize",y.ready)
        out = string_at(y.host,160)
        for a in (x,c,y):
            self.release(a)
        self.call("StreamDestroy_v2",s)
        return out
