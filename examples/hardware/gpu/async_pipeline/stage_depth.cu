#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

void check(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(code));
        std::exit(1);
    }
}
constexpr int elements = 4096;
constexpr int threads = 128;
constexpr int blocks = 96;

__device__ void issue(int* dst, const int* src) {
    for (int j = threadIdx.x * 4; j < elements; j += threads * 4) {
        unsigned ptr = __cvta_generic_to_shared(dst + j);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(ptr), "l"(src+j) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int stages>
__global__ void neighbor(const int* x, int* y, int tiles) {
    extern __shared__ int buffer[];
    int base = blockIdx.x * tiles * elements;
    int next = 0;
    for (; next < min(tiles, stages); ++next)
        issue(buffer + next * elements, x + base + next * elements);
    for (int k = 0; k < tiles; ++k) {
        int newer = next-k-1;
        if (newer == 2) asm volatile("cp.async.wait_group 2;" ::: "memory");
        else if (newer == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        int* slot = buffer + k % stages * elements;
        for (int i=threadIdx.x; i<elements; i+=threads)
            y[base+k*elements+i] = slot[i] + 2*slot[(i+1)%elements];
        __syncthreads();
        if (next < tiles) {
            issue(slot, x + base + next * elements);
            ++next;
        }
    }
}

template<int stages>
void measure(const int* x, int* y, int tiles, int rep, cudaEvent_t start, cudaEvent_t stop) {
    constexpr int bytes = stages * elements * sizeof(int);
    cudaFuncAttributes attr;
    int active;
    check(cudaFuncGetAttributes(&attr, neighbor<stages>));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, neighbor<stages>, threads, bytes));
    check(cudaEventRecord(start));
    neighbor<stages><<<blocks, threads, bytes>>>(x, y, tiles);
    check(cudaGetLastError());
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float ms;
    check(cudaEventElapsedTime(&ms, start, stop));
    std::printf("%d,%d,%d,%d,%d,%d,%.6f\n",tiles,stages,rep,bytes,attr.numRegs,active,ms);
}

int main() {
    constexpr int max_count=blocks*elements*8;
    std::vector<int> h(max_count), actual(max_count);
    for(int i=0;i<max_count;++i) h[i]=(i*17+i/13)%4093-2046;
    int *x,*y;
    check(cudaMalloc(&x,4*max_count)); check(cudaMalloc(&y,4*max_count));
    check(cudaMemcpy(x,h.data(),4*max_count,cudaMemcpyHostToDevice));
    cudaEvent_t start,stop;
    check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
    std::puts("tiles,stages,rep,dynamic_smem,regs,cta_per_sm,ms");
    for(int tiles : {1,8}) for(int rep=-1;rep<7;++rep) for(int j=0;j<3;++j){
        int stages=1+(j+rep+3)%3;
        check(cudaMemset(y,0x5a,4*max_count)); check(cudaDeviceSynchronize());
        if(stages==1) measure<1>(x,y,tiles,rep,start,stop);
        if(stages==2) measure<2>(x,y,tiles,rep,start,stop);
        if(stages==3) measure<3>(x,y,tiles,rep,start,stop);
        check(cudaMemcpy(actual.data(),y,4*max_count,cudaMemcpyDeviceToHost));
        for(int i=0;i<max_count;++i){
            int other=i%elements==elements-1?i+1-elements:i+1;
            int expected=i<blocks*elements*tiles?h[i]+2*h[other]:0x5a5a5a5a;
            if(actual[i]!=expected) return 2;
        }
    }
    check(cudaFree(x)); check(cudaFree(y));
    check(cudaEventDestroy(start)); check(cudaEventDestroy(stop));
}
