#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

enum Layout { Direct, Plain, Padded, Xor };

template<Layout layout>
__device__ int offset(int r, int c) {
    if constexpr (layout == Padded) return 33*r+c;
    if constexpr (layout == Xor) return 32*r+(c ^ r);
    return 32*r+c;
}

template<Layout layout>
__global__ void transpose(const int* in, int* out, int rows, int cols) {
    __shared__ int tile[layout == Padded ? 32*33 : 32*32];
    int t = threadIdx.x;
    for (int k = threadIdx.y; k < 32; k += blockDim.y) {
        int row = blockIdx.y*32+k, col = blockIdx.x*32+t;
        if (row < rows && col < cols) {
            if constexpr (layout == Direct) out[col*rows+row] = in[row*cols+col];
            else tile[offset<layout>(k,t)] = in[row*cols+col];
        }
    }
    if constexpr (layout != Direct) {
        __syncthreads();
        for (int k = threadIdx.y; k < 32; k += blockDim.y) {
            int row = blockIdx.x*32+k, col = blockIdx.y*32+t;
            if (row < cols && col < rows) out[row*rows+col] = tile[offset<layout>(t,k)];
        }
    }
}

template<int width, int active = 32>
__global__ void probe(int* out, int stride) {
    __shared__ __align__(16) int words[1024];
    int t = threadIdx.x;
    for (int i = t; i < 1024; i += 32) words[i] = i+100;
    __syncthreads();
    if (t >= active) return;
    unsigned addr = __cvta_generic_to_shared(words + t*stride);
    int v[width];
    if constexpr (width == 1)
        asm volatile("ld.shared.b32 %0,[%1];" : "=r"(v[0]) : "r"(addr) : "memory");
    if constexpr (width == 2)
        asm volatile("ld.shared.v2.b32 {%0,%1},[%2];" : "=r"(v[0]),"=r"(v[1]) : "r"(addr) : "memory");
    if constexpr (width == 4)
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];"
                     : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]) : "r"(addr) : "memory");
    for (int i=0; i<width; ++i) out[t*width+i] = v[i];
}

template<int width, int active = 32>
void check_probe(int* out, int stride) {
    check(cudaMemset(out, 0xff, 32*width*sizeof(int)));
    probe<width,active><<<1,32>>>(out, stride);
    check(cudaDeviceSynchronize());
    std::vector<int> result(32*width);
    check(cudaMemcpy(result.data(), out, result.size()*sizeof(int), cudaMemcpyDeviceToHost));
    for (int t=0; t<32; ++t)
        for (int i=0; i<width; ++i)
            if (result[t*width+i] != (t < active ? 100+t*stride+i : -1)) std::exit(2);
    std::printf("probe width=%d stride=%d active=%d: all %zu words match\n", width, stride, active, result.size());
}

template<Layout layout>
void check_transpose(int* in, int* out, int rows, int cols) {
    const int bytes = rows*cols*sizeof(int);
    check(cudaMemset(out, 0xff, bytes));
    transpose<layout><<<dim3((cols+31)/32,(rows+31)/32),dim3(32,8)>>>(in,out,rows,cols);
    check(cudaDeviceSynchronize());
    std::vector<int> result(rows*cols);
    check(cudaMemcpy(result.data(),out,bytes,cudaMemcpyDeviceToHost));
    for (int y=0; y<rows; ++y)
        for (int x=0; x<cols; ++x)
            if (result[x*rows+y] != y*cols+x) std::exit(3);
    std::printf("transpose %dx%d layout=%d: all %d outputs match\n",rows,cols,int(layout),rows*cols);
}

int main() {
    int *in, *out;
    constexpr int max_size=35*67;
    std::vector<int> values(max_size);
    for (int i=0; i<max_size; ++i) values[i]=i;
    check(cudaMalloc(&in,max_size*sizeof(int)));
    check(cudaMalloc(&out,max_size*sizeof(int)));
    check(cudaMemcpy(in,values.data(),max_size*sizeof(int),cudaMemcpyHostToDevice));
    for (int rows : {32,35}) {
        int cols = rows == 32 ? 32 : 67;
        check_transpose<Direct>(in,out,rows,cols);
        check_transpose<Plain>(in,out,rows,cols);
        check_transpose<Padded>(in,out,rows,cols);
        check_transpose<Xor>(in,out,rows,cols);
    }
    for (int stride : {0,1,2,32,33}) check_probe<1>(out,stride);
    for (int stride : {2,4}) check_probe<2>(out,stride);
    for (int stride : {4,8}) check_probe<4>(out,stride);
    check_probe<4,4>(out,8);
    check_probe<4,8>(out,8);
    check(cudaFree(in));
    check(cudaFree(out));
}
