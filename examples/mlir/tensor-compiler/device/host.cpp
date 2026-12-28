// Linux x86-64, LLVM/MLIR 20.1.8. Link the generated host.o, not a second kernel.
#include <cuda.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

struct Vector { float *base, *data; int64_t offset, length, stride; };
extern "C" void _mlir_ciface_exchange(Vector *, Vector *);

static void require(bool ok, const char *what) {
  if (!ok) { std::cerr << "failed: " << what << '\n'; std::exit(1); }
}
static void driver(CUresult r) {
  if (r == CUDA_SUCCESS) return;
  const char *name = nullptr;
  cuGetErrorName(r, &name);
  std::cerr << (name ? name : "driver error") << '\n';
  std::exit(1);
}

// The linker's --wrap redirects only the calls from the generated object.
// In the separate perturbation run replace just the padding argument.
static std::string image;
static bool sunk, perturb;
static struct {
  int64_t n;
  float *x, *y;
  void *dx, *dy;
  CUstream stream;
  CUfunction kernel;
  int step;
} trace;
extern "C" {
CUmodule __real_mgpuModuleLoadJIT(void *, int);
CUfunction __real_mgpuModuleGetFunction(CUmodule, const char *);
void __real_mgpuMemcpy(void *, void *, size_t, CUstream);
void __real_mgpuStreamSynchronize(CUstream);
void __real_mgpuLaunchKernel(CUfunction, intptr_t, intptr_t, intptr_t,
                             intptr_t, intptr_t, intptr_t, int32_t,
                             CUstream, void **, void **, size_t);

CUmodule __wrap_mgpuModuleLoadJIT(void *p, int level) {
  require(trace.step == 1 && p && image == static_cast<char *>(p), "embedded PTX");
  CUmodule m = __real_mgpuModuleLoadJIT(p, level);
  require(m, "JIT load");
  trace.step = 2;
  return m;
}
CUfunction __wrap_mgpuModuleGetFunction(CUmodule m, const char *name) {
  require(trace.step == 2 && !std::strcmp(name, "exchange_kernel"), "entry");
  trace.kernel = __real_mgpuModuleGetFunction(m, name);
  require(trace.kernel, "lookup");
  trace.step = 3;
  return trace.kernel;
}
void __wrap_mgpuMemcpy(void *dst, void *src, size_t bytes, CUstream s) {
  require(bytes == trace.n * sizeof(float), "bytes");
  if (trace.step == 0) {
    require(src == trace.x && dst && s, "H2D");
    trace.dx = dst;
    trace.stream = s;
    trace.step = 1;
  } else {
    require(trace.step == 4 && s == trace.stream && dst == trace.y && src == trace.dy, "D2H");
    trace.step = 5;
  }
  __real_mgpuMemcpy(dst, src, bytes, s);
}
void __wrap_mgpuLaunchKernel(CUfunction f, intptr_t gx, intptr_t gy, intptr_t gz,
                             intptr_t bx, intptr_t by, intptr_t bz, int32_t smem,
                             CUstream s, void **p, void **extra, size_t count) {
  require(trace.step == 3 && f == trace.kernel && s == trace.stream, "launch order");
  require(gx == (trace.n + 3) / 4 && bx == 4 && gy == 1 && gz == 1 &&
          by == 1 && bz == 1 && smem == 0, "geometry");
  require(count == (sunk ? 11 : 14) && p && !extra, "parameter count");
  // Each p[k] points to the host storage of one field.
  auto word = [&](int k) { int64_t x; std::memcpy(&x, p[k], sizeof x); return x; };
  auto pointer = [&](int k) { void *x; std::memcpy(&x, p[k], sizeof x); return x; };
  require(word(0) == trace.n, "length");
  if (!sunk) {
    float zero;
    std::memcpy(&zero, p[6], sizeof zero);
    require(zero == 0 && word(7) == 1 && word(8) == 4, "constants");
  }
  int out = sunk ? 6 : 9;
  for (int k : {1,out}) {
    require(pointer(k) == pointer(k+1) && word(k+2) == 0 &&
            word(k+3) == trace.n && word(k+4) == 1, "device descriptor");
  }
  trace.dy = pointer(out+1);
  require(pointer(2) == trace.dx && trace.dy && trace.dy != trace.dx, "device pointers");
  float tag = -7;
  void *saved = p[6];
  if (perturb) p[6] = &tag;
  __real_mgpuLaunchKernel(f, gx, gy, gz, bx, by, bz, smem, s, p, extra, count);
  p[6] = saved;
  trace.step = 4;
}
void __wrap_mgpuStreamSynchronize(CUstream s) {
  require(trace.step == 5 && s == trace.stream, "completion");
  __real_mgpuStreamSynchronize(s);
  trace.step = 6;
}
}

int main(int argc, char **argv) {
  require(argc == 3, "pass image.ptx and mode");
  std::string mode(argv[2]);
  sunk = mode == "sink";
  perturb = mode == "tag";
  require(sunk || perturb || mode == "base", "mode");
  std::ifstream file(argv[1], std::ios::binary);
  image.assign(std::istreambuf_iterator<char>(file), {});
  require(!image.empty(), "PTX file");
  driver(cuInit(0));
  CUdevice dev;
  driver(cuDeviceGet(&dev, 0));
  char name[256]{};
  driver(cuDeviceGetName(name, sizeof name, dev));
  int major, minor, version;
  driver(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
  driver(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
  driver(cuDriverGetVersion(&version));
  std::cout << name << " cc=" << major << "." << minor << " driver_api=" << version << '\n';
  require(major >= 8, "need sm_80 or newer supporting the sample");
  // Keep the primary context current even outside a wrapper's ScopedContext.
  CUcontext ctx;
  driver(cuDevicePrimaryCtxRetain(&ctx, dev));
  driver(cuCtxPushCurrent(ctx));
  alignas(4096) std::array<float, 2048> x, y;
  int launches = 0, different = 0;
  for (int n : {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,31,32,33,257,1023,1024,1025}) {
    for (int pass : {0,1}) {
      x.fill(5555);
      y.fill(7777);
      for (int i = 0; i < n; ++i) x[i] = pass ? -2*i-1 : i+1;
      auto before = x;
      Vector a{x.data(), x.data(), 0, n, 1}, b{y.data(), y.data(), 0, n, 1};
      trace = {};
      trace.n = n;
      trace.x = x.data();
      trace.y = y.data();
      _mlir_ciface_exchange(&a, &b);
      require(trace.step == (n ? 6 : 0), "observed trace");
      launches += (n > 0);
      require(x == before, "unchanged input");
      for (int i = 0; i < n; ++i) {
        int j = (i%4 == 3) ? i-3 : i+1;
        float original = j < n ? before[j] : 0;
        if (y[i] != original) ++different;
        require(y[i] == (j < n ? before[j] : (perturb ? -7 : 0)), "rotated value");
      }
      for (size_t i = n; i < y.size(); ++i) require(y[i] == 7777, "host suffix");
      if (n == 10 && !pass) {
        std::cout << mode << " n=10 H2D=40 PTX=match entry=exchange_kernel grid=3 block=4 fields="
                  << (sunk ? 11 : 14) << " D2H=40 sync\ny =";
        for (int i=0; i<n; ++i) std::cout << ' ' << y[i];
        std::cout << '\n';
      }
    }
  }
  driver(cuCtxSynchronize());
  driver(cuCtxPopCurrent(&ctx));
  driver(cuDevicePrimaryCtxRelease(dev));
  std::cout << "50 calls, " << launches << " launches, two empty calls, "
            << different << " differences from zero padding; expected values and host guards OK\n";
}
