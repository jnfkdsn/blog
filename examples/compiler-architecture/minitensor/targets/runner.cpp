#include "plan.inc"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef DEVICE
#include <cuda.h>
#endif

using std::cerr;
using Array = std::vector<float>;
using std::string;
template<int R> struct View {
  float *base, *data;
  int64_t offset, sizes[R], strides[R];
};
extern "C" void _mlir_ciface_dot(View<2>*, View<2>*, View<2>*);
extern "C" void _mlir_ciface_post(View<2>*, View<1>*, View<2>*);

static View<2> matrix(Array &a, int m, int n) {
  return {a.data(),a.data(),0,{m,n},{n,1}};
}
struct Request {
  Array x = Array(M*K), c = Array(M*N), y = Array(M*N);
  void dot(Array &w) {
    auto a = matrix(x,M,K), b = matrix(w,K,N), dst = matrix(c,M,N);
    _mlir_ciface_dot(&a,&b,&dst);
    cerr << "call _mlir_ciface_dot\n";
  }
  void post(Array &bias) {
    auto a = matrix(c,M,N), dst = matrix(y,M,N);
    View<1> b{bias.data(),bias.data(),0,{N},{1}};
    _mlir_ciface_post(&a,&b,&dst);
    cerr << "call _mlir_ciface_post\n";
  }
};

#ifdef DEVICE
static void check(CUresult rc) {
  if (rc == CUDA_SUCCESS) return;
  const char *msg = nullptr;
  cuGetErrorString(rc,&msg);
  throw std::runtime_error("CUDA " + std::to_string(rc) + " " + (msg ? msg : ""));
}

// One context per child process. Keep every allocation until both downloads finish.
// Even on error, never recycle storage while a submitted command may reference it.
struct Session {
  CUcontext ctx = nullptr;
  std::vector<CUdeviceptr> buffers;
  std::map<Array*,void*> pinned;
  size_t peak = 0, wire = 0;
  CUdeviceptr alloc(Array &a) {
    CUdeviceptr d;
    check(cuMemAlloc(&d,a.size()*4));
    buffers.push_back(d);
    peak += a.size()*4;
    return d;
  }
  void pin(Array &a) {
    void *p;
    check(cuMemAllocHost(&p,a.size()*4));
    pinned.emplace(&a,p);
  }
  void collect(Array &a) {
    std::memcpy(a.data(),pinned.at(&a),a.size()*4);
  }
  void copy(Array &a, CUdeviceptr d, CUstream s, string name, bool upload) {
    const size_t bytes = a.size()*4;
    auto host = pinned.at(&a);
    if (upload) std::memcpy(host,a.data(),bytes);
    check(upload ? cuMemcpyHtoDAsync(d,host,bytes,s) :
                   cuMemcpyDtoHAsync(host,d,bytes,s));
    wire += bytes;
    cerr << (upload ? "H2D " : "D2H ") << name << " " << bytes << "\n";
  }
  CUfunction load(const char *ptx, const char *name) {
    CUmodule module;
    CUfunction f;
    check(cuModuleLoadData(&module,ptx));
    check(cuModuleGetFunction(&f,module,name));
    cerr << "load " << name << "\n";
    return f;
  }
  void close() {
    for (auto d:buffers) check(cuMemFree(d));
    for (auto &entry:pinned) check(cuMemFreeHost(entry.second));
    check(cuCtxDestroy(ctx));  // destroys modules, streams and events
    cerr << "released device=" << peak << " wire=" << wire << "\n";
  }
};

static CUstream stream() {
  CUstream s;
  check(cuStreamCreate(&s,CU_STREAM_NON_BLOCKING));
  return s;
}
static CUevent event() {
  CUevent e;
  check(cuEventCreate(&e,CU_EVENT_DISABLE_TIMING));
  return e;
}
static void launch(CUfunction f, CUstream s, CUdeviceptr a, CUdeviceptr b,
                   CUdeviceptr out, string name) {
  void *args[] = {&a,&b,&out};
  check(cuLaunchKernel(f,M,1,1,T,1,1,0,s,args,nullptr));
  cerr << "launch " << name << " grid=" << M << " block=" << T << "\n";
}
struct Work {
  CUstream compute = stream(), download = stream();
  CUevent computed = event(), done = event();
  CUdeviceptr x = 0, c, y;
};

static int device(Array &w, Array &b, std::vector<Request> &req, bool full, bool stop) {
  CUresult rc = cuInit(0);
  if (rc == CUDA_ERROR_NO_DEVICE) return 3;
  check(rc);
  int count, major, minor;
  check(cuDeviceGetCount(&count));
  if (!count) return 3;
  CUdevice dev;
  check(cuDeviceGet(&dev,0));
  check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev));
  check(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,dev));
  if (major < 8) return 3;
  char name[256];
  check(cuDeviceGetName(name,sizeof(name),dev));
  cerr << "device " << name << " sm_" << major << minor << "\n";
  Session s;
  check(cuCtxCreate(&s.ctx,0,dev));
  try {
    auto dot = full ? s.load(dot_ptx,"dot_kernel") : nullptr;
    auto post = s.load(post_ptx,"post_kernel");
    std::vector<Work> jobs(req.size());
    auto upload = stream();
    auto ready = event();
    auto db = s.alloc(b);
    auto dw = full ? s.alloc(w) : 0;
    s.pin(b);
    if (full) s.pin(w);
    for (size_t i=0; i<req.size(); ++i) {
      auto &r=req[i];
      auto &j=jobs[i];
      if (full) { j.x=s.alloc(r.x); s.pin(r.x); }
      else r.dot(w);
      j.c=s.alloc(r.c);
      j.y=s.alloc(r.y);
      if (!full || return_c) s.pin(r.c);
      s.pin(r.y);
    }
    if (full) s.copy(w,dw,upload,"W",true);
    s.copy(b,db,upload,"b",true);
    check(cuEventRecord(ready,upload));
    for (size_t i=0; i<req.size(); ++i) {
      auto &r=req[i];
      auto &j=jobs[i];
      string tag = std::to_string(i);
      if (full) s.copy(r.x,j.x,j.compute,"X"+tag,true);
      else s.copy(r.c,j.c,j.compute,"C"+tag,true);
      check(cuStreamWaitEvent(j.compute,ready,0));
      if (full) launch(dot,j.compute,j.x,dw,j.c,"dot_kernel "+tag);
      launch(post,j.compute,j.c,db,j.y,"post_kernel "+tag);
      check(cuEventRecord(j.computed,j.compute));
      if (stop) throw std::runtime_error("injected stop after submission");
    }
    // Deliberately leave the first result on the device until the second is visible.
    for (int i=int(req.size())-1; i>=0; --i) {
      auto &r=req[i];
      auto &j=jobs[i];
      string tag = std::to_string(i);
      check(cuStreamWaitEvent(j.download,j.computed,0));
      s.copy(r.y,j.y,j.download,"Y"+tag,false);
      if (full && return_c) s.copy(r.c,j.c,j.download,"C"+tag,false);
      check(cuEventRecord(j.done,j.download));
      check(cuEventSynchronize(j.done));
      s.collect(r.y);
      if (full && return_c) s.collect(r.c);
      cerr << "visible " << i << (i ? " holding=0" : "") << "\n";
    }
  } catch (...) {
    CUresult settled = cuCtxSynchronize();
    if (settled == CUDA_SUCCESS) {
      cerr << "drained\n";
      s.close();
      throw;
    }
    cerr << "unconfirmed completion, abort child\n";
    std::_Exit(2);
  }
  s.close();
  return 0;
}
#endif

static void read(Array &a) {
  if (fread(a.data(),4,a.size(),stdin)!=a.size()) throw std::runtime_error("short input");
}
int main(int argc, char **argv) try {
  static_assert(sizeof(float)==4);
  if (argc!=4) return 1;
  const string route=argv[1];
  int count=std::stoi(argv[2]);
  if (count!=1 && count!=2) return 1;
  Array w(K*N), b(N);
  std::vector<Request> req(count);
  read(w); read(b);
  for (auto &r:req) read(r.x);
  if (fgetc(stdin)!=EOF) return 1;
  cerr << "route " << route << " requests=" << count << "\n";
  if (route=="cpu") {
    for (auto &r:req) { r.dot(w); r.post(b); }
  } else {
#ifdef DEVICE
    if (route!="split" && (route!="cuda" || !dot_ptx[0])) return 1;
    int code=device(w,b,req,route=="cuda",string(argv[3])=="stop");
    if (code) return code;
#else
    return 1;
#endif
  }
  for (auto &r:req)
    for (char result:string(order)) {
      Array &a=result=='C' ? r.c : r.y;
      if (fwrite(a.data(),4,a.size(),stdout)!=a.size()) return 1;
    }
  return fflush(stdout)==0 ? 0 : 1;
} catch (const std::exception &e) {
  cerr << "error " << e.what() << "\n";
  return 2;
}
