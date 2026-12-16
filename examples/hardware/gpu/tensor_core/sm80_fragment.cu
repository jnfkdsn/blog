// One block of 32 threads. Build with nvcc -arch=sm_80 (or the local target).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

struct Input {
  __half a[16][16], b[16][8];
  float bias[8];
};
struct Result {
  unsigned a[32][4], b[32][2];
  float direct[128], reordered[128];
};

__device__ void store_scalar(float* dst, float value) {
  asm volatile("st.global.f32 [%0], %1;" :: "l"(dst), "f"(value) : "memory");
}

__global__ void tile(const Input* in, Result* out) {
  __shared__ __align__(16) __half A[16][16], B[16][8];
  __shared__ float exchange[16][8];
  const int lane = threadIdx.x;
  for (int i = lane; i < 256; i += 32) A[i/16][i%16] = in->a[i/16][i%16];
  for (int i = lane; i < 128; i += 32) B[i/8][i%8] = in->b[i/8][i%8];
  __syncwarp();

  // #region loadA
  const int q = lane / 8;
  const int row = 8 * (q % 2) + lane % 8;
  const int col = 8 * (q / 2);
  const unsigned addrA = __cvta_generic_to_shared(&A[row][col]);
  unsigned a[4];
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addrA) : "memory");
  // #endregion loadA

  // #region loadB
  const unsigned addrB = __cvta_generic_to_shared(&B[lane % 16][0]);
  unsigned b[2];
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
               : "=r"(b[0]), "=r"(b[1]) : "r"(addrB) : "memory");
  // #endregion loadB

  // #region mma
  float d[4] = {};
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  // #endregion mma

  for (int j = 0; j < 4; ++j) out->a[lane][j] = a[j];
  for (int j = 0; j < 2; ++j) out->b[lane][j] = b[j];
  // #region epilogue
  for (int j = 0; j < 4; ++j) {
    const int m = lane / 4 + 8 * (j / 2);
    const int n = 2 * (lane % 4) + j % 2;
    const float value = d[j] + in->bias[n];
    store_scalar(&out->direct[8*m+n], value);
    exchange[m][n] = value;
  }
  __syncwarp();
  for (int i = lane; i < 128; i += 32)
    store_scalar(&out->reordered[i], exchange[i/8][i%8]);
  // #endregion epilogue
}

void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(2);
  }
}

void equal(float got, float want, const char* label, int slot) {
  if (got != want) {
    std::fprintf(stderr, "%s[%d]: got %g, expected %g\n", label, slot, got, want);
    std::exit(1);
  }
}

float half_at(unsigned word, int half) {
  const __half_raw raw{static_cast<unsigned short>(word >> (16*half))};
  return __half2float(__half(raw));
}

int main() {
  cudaDeviceProp device{};
  check_cuda(cudaGetDeviceProperties(&device, 0));
  std::printf("%s (sm_%d%d)\n", device.name, device.major, device.minor);
  Input* in;
  Result* out;
  check_cuda(cudaMallocManaged(&in, sizeof(Input)));
  check_cuda(cudaMallocManaged(&out, sizeof(Result)));

  for (int sample = 0; sample < 2; ++sample) {
    for (int m = 0; m < 16; ++m)
      for (int k = 0; k < 16; ++k)
        in->a[m][k] = __float2half(sample == 0 ? 16*m+k : (7*m+3*k)%13-6);
    for (int k = 0; k < 16; ++k)
      for (int n = 0; n < 8; ++n)
        in->b[k][n] = __float2half(sample == 0 ? int(k == (2*n+8)%16) : 8*k+n-64);
    for (int n = 0; n < 8; ++n) in->bias[n] = float(n);

    tile<<<1,32>>>(in, out);
    check_cuda(cudaGetLastError());
    check_cuda(cudaDeviceSynchronize());
    // Invert the expected fragment mapping from each mathematical coordinate.
    for (int m = 0; m < 16; ++m) {
      for (int k = 0; k < 16; ++k) {
        const int owner = 4*(m%8)+(k%8)/2, slot = m/8+2*(k/8);
        equal(half_at(out->a[owner][slot], k%2), __half2float(in->a[m][k]), "A", 16*m+k);
      }
    }
    for (int k = 0; k < 16; ++k)
      for (int n = 0; n < 8; ++n)
        equal(half_at(out->b[4*n+(k%8)/2][k/8], k%2), __half2float(in->b[k][n]), "B", 8*k+n);
    for (int m = 0; m < 16; ++m) {
      for (int n = 0; n < 8; ++n) {
        float ref = in->bias[n];
        for (int k = 0; k < 16; ++k) ref += __half2float(in->a[m][k])*__half2float(in->b[k][n]);
        equal(out->direct[8*m+n], ref, "direct", 8*m+n);
        equal(out->reordered[8*m+n], ref, "reordered", 8*m+n);
      }
    }
    std::printf("case %d: lane 5 a[1]=(%g,%g), lane 21 b[0]=(%g,%g), Y[9,5]=%g; all values match\n",
                sample, half_at(out->a[5][1],0), half_at(out->a[5][1],1),
                half_at(out->b[21][0],0), half_at(out->b[21][0],1), out->reordered[77]);
  }
  check_cuda(cudaFree(out));
  check_cuda(cudaFree(in));
}
