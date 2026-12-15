// nvcc -arch=sm_89 ada_fp8.cu -o fp8
#include <cuda_runtime.h>
#include <initializer_list>
#include <cstdio>
#include <cstdlib>

void check(cudaError_t e){
    if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(1);}
}
__global__ void fp8(unsigned a,unsigned b,float c,float* out){
    float d[4];
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%6,%6,%6,%6};"
                 :"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3])
                 :"r"(a),"r"(b),"f"(c));
    for(int i=0;i<4;++i) out[threadIdx.x*4+i]=d[i];
}
int main(){
    float *out,host[128];
    check(cudaMalloc(&out,sizeof(host)));
    struct Case {unsigned a,b;float c,expected;};
    for(Case sample : {Case{0x38383838,0x40404040,0,64},
                       Case{0x48b84038,0x004030b8,0,-16},
                       Case{0x48b84038,0x004030b8,1.25f,-14.75f}}){
        fp8<<<1,32>>>(sample.a,sample.b,sample.c,out);
        check(cudaGetLastError());
        check(cudaMemcpy(host,out,sizeof(host),cudaMemcpyDeviceToHost));
        for(float v:host) if(v!=sample.expected) return 2;
        std::printf("A=%08x B=%08x C=%.2f D[all 128]=%.2f\n",sample.a,sample.b,sample.c,host[0]);
    }
    check(cudaFree(out));
}
