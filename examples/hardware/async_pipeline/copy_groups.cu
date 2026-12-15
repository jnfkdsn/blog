#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t e) {
    if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(1);}
}
constexpr int width=64, tile_count=4;
struct alignas(16) Slot {int body[width]; int left,right;};

template<int mode>
__device__ void fill(Slot& s, const int* x, int n, int base){
    int t=threadIdx.x;
    if(t<width/4){
        int j=base+4*t;
        int count=min(4,max(n-j,0));
        const int* src=count?x+j:x;
        if constexpr(mode==0) {
            int4 v=make_int4(0,0,0,0);
            if(count==4) v=*reinterpret_cast<const int4*>(src);
            else {
                v.x=count>0?src[0]:0;
                v.y=count>1?src[1]:0;
                v.z=count>2?src[2]:0;
            }
            *reinterpret_cast<int4*>(s.body+4*t)=v;
        } else {
            unsigned addr=__cvta_generic_to_shared(s.body+4*t);
            if(count==4)
                asm volatile("cp.async.ca.shared.global [%0],[%1],16;"
                             : : "r"(addr),"l"(src):"memory");
            else
                asm volatile("cp.async.ca.shared.global [%0],[%1],16,%2;"
                             : : "r"(addr),"l"(src),"r"(4*count):"memory");
        }
    }
    if(t==0) s.left=base?x[base-1]:0;
    if(t==1) s.right=base+width<n?x[base+width]:0;
    if constexpr(mode!=0) asm volatile("cp.async.commit_group;" ::: "memory");
    if constexpr(mode==1) asm volatile("cp.async.wait_group 0;" ::: "memory");
}

template<int mode>
__global__ void filt(const int* x,int* y,int n){
    __shared__ Slot slots[mode==0?1:2];
    int first=blockIdx.x*(width*tile_count);
    int count=min(tile_count,(n-first+width-1)/width);
    if(count<=0) return;
    if constexpr(mode!=0) fill<mode>(slots[0],x,n,first);
    for(int k=0;k<count;++k){
        if constexpr(mode==0) fill<mode>(slots[0],x,n,first+k*width);
        else {
            if(k+1<count) fill<mode>(slots[(k+1)%2],x,n,first+(k+1)*width);
            if(k+1<count) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const Slot& s=slots[mode==0?0:k%2];
        int t=threadIdx.x, i=first+k*width+t;
        if(i<n) y[i]=(t?s.body[t-1]:s.left)+2*s.body[t]+(t+1<width?s.body[t+1]:s.right);
        __syncthreads();
    }
}

int main(){
    int *x,*y;
    constexpr int capacity=1025;
    std::vector<int> h(capacity),out(capacity);
    for(int i=0;i<capacity;++i) h[i]=(i*37)%101-45;
    check(cudaMalloc(&x,capacity*4));check(cudaMalloc(&y,capacity*4));
    check(cudaMemcpy(x,h.data(),capacity*4,cudaMemcpyHostToDevice));
    for(int n:{1,2,3,4,63,64,65,129,255,256,257,1025})for(int mode:{0,1,2}){
        check(cudaMemset(y,0x5a,capacity*4));
        int grid=(n+width*tile_count-1)/(width*tile_count);
        if(mode==0) filt<0><<<grid,width>>>(x,y,n);
        if(mode==1) filt<1><<<grid,width>>>(x,y,n);
        if(mode==2) filt<2><<<grid,width>>>(x,y,n);
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(out.data(),y,capacity*4,cudaMemcpyDeviceToHost));
        for(int i=0;i<capacity;++i){
            int expected=i<n?(i?h[i-1]:0)+2*h[i]+(i+1<n?h[i+1]:0):0x5a5a5a5a;
            if(out[i]!=expected){std::fprintf(stderr,"i=%d n=%d mode=%d\n",i,n,mode);return 2;}
        }
        std::printf("n=%d mode=%d valid pixels and guards match\n",n,mode);
    }
    check(cudaFree(x));check(cudaFree(y));
}
