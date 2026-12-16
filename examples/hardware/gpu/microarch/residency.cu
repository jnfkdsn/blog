#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t s) {
    if(s!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(s));std::exit(1);}
}
constexpr int threads=128, items=8, rounds=40;
constexpr float a=0.998046875f, b=0.00390625f;
template<int chunk>
__global__ void transform(const float* input, float* output, int steps) {
    int base=blockIdx.x*threads*items+threadIdx.x;
    #pragma unroll 1
    for(int j=0;j<items;j+=chunk) {
        float v[chunk];
        #pragma unroll
        for(int k=0;k<chunk;++k) v[k]=input[base+(j+k)*threads];
        #pragma unroll 1
        for(int r=0;r<steps;++r) {
            #pragma unroll
            for(int k=0;k<chunk;++k) v[k]=__fmaf_rn(v[k],a,b);
        }
        #pragma unroll
        for(int k=0;k<chunk;++k) output[base+(j+k)*threads]=v[k];
    }
}

struct Config {int chunk, shared, blocks;};
int main(int argc,char** argv) {
    bool profile=argc>1&&!std::strcmp(argv[1],"profile");
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop,0));
    int reserve;
    check(cudaDeviceGetAttribute(&reserve,cudaDevAttrReservedSharedMemoryPerBlock,0));
    std::fprintf(stderr,"device=%s SM=%d threads/SM=%d regs/SM=%d shared/SM=%zu reserved/CTA=%d\n",
        prop.name,prop.multiProcessorCount,prop.maxThreadsPerMultiProcessor,prop.regsPerMultiprocessor,prop.sharedMemPerMultiprocessor,reserve);
    int blocks=32*prop.multiProcessorCount, n=blocks*threads*items;
    std::vector<float> host(n), reference(n), actual(n);
    for(int i=0;i<n;++i) {
        float v=(i%1009+1)/1024.0f;
        host[i]=v;
        for(int r=0;r<rounds;++r) v=std::fma(v,a,b);
        reference[i]=v;
    }
    std::vector<Config> cfg={{1,0,blocks},{1,32*1024,blocks},{1,33*1024,blocks},
                            {8,0,blocks},{8,32*1024,blocks},{1,0,prop.multiProcessorCount}};
    float *x,*y;
    check(cudaMalloc(&x,n*sizeof(float))); check(cudaMalloc(&y,n*sizeof(float)));
    check(cudaMemcpy(x,host.data(),n*sizeof(float),cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
    check(cudaFuncSetAttribute(transform<1>,cudaFuncAttributePreferredSharedMemoryCarveout,100));
    check(cudaFuncSetAttribute(transform<8>,cudaFuncAttributePreferredSharedMemoryCarveout,100));
    std::puts("round,chunk,dynamic_bytes,grid,registers,static_bytes,max_blocks_per_sm,ms");
    for(int r=profile?0:-1;r<(profile?1:7);++r)
        for(int j=0;j<int(cfg.size());++j) {
            const Config& c=cfg[(j+r+int(cfg.size()))%cfg.size()];
            const void* f=c.chunk==1?(const void*)transform<1>:(const void*)transform<8>;
            int max_blocks;
            cudaFuncAttributes attr;
            check(cudaFuncGetAttributes(&attr,f));
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks,f,threads,c.shared));
            int size=c.blocks*threads*items;
            check(cudaMemset(y,0xff,n*sizeof(float)));
            check(cudaEventRecord(start));
            if(c.chunk==1) transform<1><<<c.blocks,threads,c.shared>>>(x,y,rounds);
            else transform<8><<<c.blocks,threads,c.shared>>>(x,y,rounds);
            check(cudaGetLastError()); check(cudaEventRecord(stop)); check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms,start,stop));
            check(cudaMemcpy(actual.data(),y,n*sizeof(float),cudaMemcpyDeviceToHost));
            for(int i=0;i<n;++i)
                if(i<size ? reference[i]!=actual[i] : !std::isnan(actual[i])) return 2;
            std::printf("%d,%d,%d,%d,%d,%zu,%d,%.6f\n",r,c.chunk,c.shared,c.blocks,attr.numRegs,attr.sharedSizeBytes,max_blocks,ms);
        }
    check(cudaEventDestroy(start)); check(cudaEventDestroy(stop)); check(cudaFree(x)); check(cudaFree(y));
}
