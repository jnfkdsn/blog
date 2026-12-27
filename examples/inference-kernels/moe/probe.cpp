// Stand-ins for header dependencies, not an emulator of SM90.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>
using std::min;
#define CUTLASS_HOST_DEVICE
#define CUTLASS_DEVICE
#define DG_IN_CUDA_COMPILATION
#define __CUDA_ARCH__ 900
#define DG_STATIC_ASSERT static_assert
#define DG_HOST_UNREACHABLE(x) throw x
#define DG_HOST_ASSERT assert
#define DG_TRAP_ONLY_DEVICE_ASSERT assert
struct { unsigned x; } blockIdx;
struct CUtensorMap { unsigned char raw[128]; };
namespace at { enum ScalarType { B16, F32, E4, P4 }; }
namespace torch { constexpr auto kBFloat16=at::B16,kFloat=at::F32,kFloat8_e4m3fn=at::E4; }
namespace c10 {
size_t elementSize(at::ScalarType t){return t==at::B16 ? 2 : t==at::F32 ? 4 : 1;}
int toString(at::ScalarType t){return t;}
}
namespace cute {
using std::numeric_limits;
using std::max;
namespace UMMA { enum class Major {K,MN}; }
}
namespace deep_jit {template<class T> T get_env(const char*){return 0;}}
namespace deep_gemm {
constexpr auto kPackedFP4=at::P4;
struct Settings {
    int get_mk_alignment_for_contiguous_layout(){return 128;}
    int get_block_n_multiple_of(){return 1;}
} settings;
auto heuristics_runtime = &settings;
namespace math {
template<class T> constexpr T ceil_div(T x,T y){return (x+y-1)/y;}
template<class T> constexpr T constexpr_ceil_div(T x,T y){return ceil_div(x,y);}
template<class T> constexpr T align(T x,T y){return ceil_div(x,y)*y;}
}
using math::align;
using math::ceil_div;
}
#include "parts.hpp"
using namespace deep_gemm;
using G=GemmType;

void pick(int guess){
    GemmDesc desc{G::MGroupedMasked, KernelType::Kernel1D2D, 256, 2048, 4096, 32,
        at::E4,at::E4,at::B16,cute::UMMA::Major::K,cute::UMMA::Major::K,
        false,132,100,"nk"};
    desc.expected_m=guess;
    auto cfg=get_best_config<SM90ArchSpec>(desc);
    auto t=cfg.layout;
    auto info=SM90ArchSpec::get_layout_info(desc,t);
    std::cout<<"cfg "<<guess<<" "<<t.block_m<<" "<<t.block_n<<" "<<t.block_k<<" "
        <<t.cluster_m<<" "<<t.cluster_n<<" "<<cfg.pipeline_config.num_stages<<" "
        <<info.num_waves<<" "<<info.num_cycles<<"\n";
    // Include the losing configuration and the other multicast direction.
    if(guess==64 || guess==96) {
        for(const auto& x:SM90ArchSpec::get_layout_candidates(desc)){
            if(x.block_n!=128 || x.get_cluster_size()!=2) continue;
            const auto i=SM90ArchSpec::get_layout_info(desc,x);
            std::cout<<"cost "<<guess<<" "<<x.block_m<<" "<<x.cluster_m<<" "
                     <<x.cluster_n<<" "<<i.num_waves<<" "<<i.num_cycles<<"\n";
        }
    }
}

template<G kind>
void trace(std::string name, int* map, unsigned m){
    for(blockIdx.x=0;blockIdx.x<4;blockIdx.x++){
        sched::Scheduler<kind,128,128,4,1,false,4> s(m,384,256,map);
        unsigned i,j;
        while(s.get_next_block(i,j)){
            auto a=s.template get_global_idx<kind==G::MGroupedMasked>(m,128,i);
            auto b=s.template get_global_idx<true>(384,128,j,i);
            std::cout<<name<<" "<<s.current_iter*4+blockIdx.x<<" "<<blockIdx.x<<" "
                     <<i<<" "<<j<<" "<<a<<" "<<b<<" "
                     <<s.is_computation_valid(i,0)<<" "<<s.is_computation_valid(i,64)<<"\n";
        }
    }
}
template<int M,bool on_a>
void count(int* rows, const char* tag){
    int hits[32][4][16]={};
    int total=0, fragments=0, eligible=0;
    for(blockIdx.x=0;blockIdx.x<132;blockIdx.x++){
        sched::Scheduler<G::MGroupedMasked,M,128,32,2,on_a,132> s(256,2048,4096,rows);
        unsigned i,j;
        while(s.get_next_block(i,j)){
            const int e=s.current_group_idx;
            assert(i<4 && j<16 && i*M<rows[e] && hits[e][i][j]++==0);
            ++total;
            eligible+=s.is_tma_multicast_valid(i);
            for(int r=0;r<M;r+=64) fragments+=s.is_computation_valid(i,r);
        }
    }
    for(int e=0;e<32;++e)
        for(int i=0;i<4;++i)
            for(int j=0;j<16;++j)
                assert(hits[e][i][j]==(i*M<rows[e]));
    std::cout<<"count "<<tag<<" "<<M<<" "<<total<<" "<<fragments<<" "<<eligible<<"\n";
}

int main(){
    int even[32], mixed[32], pattern[]={193,63,0,0};
    for(int i=0;i<32;i++){even[i]=64; mixed[i]=pattern[i%4];}
    count<64,false>(even,"even"); count<64,false>(mixed,"mixed");
    count<128,true>(even,"even"); count<128,true>(mixed,"mixed");
    for(int e:{8,32,64,96,128,192,256})pick(e);
    int masked[]={129,0,2,70}, psum[]={129,256,258,454}, rows[512];
    std::fill_n(rows,512,-1);
    std::fill_n(rows,129,0);std::fill_n(rows+256,2,2);std::fill_n(rows+384,70,3);
    trace<G::MGroupedMasked>("mask",masked,256);
    trace<G::MGroupedContiguousWithPsumLayout>("end",psum,512);
    trace<G::MGroupedContiguous>("row",rows,512);
    // Arithmetic-only negative control. Never submit this layout on a device.
    int wrong[]={129,129,131,201};
    trace<G::MGroupedContiguousWithPsumLayout>("bad",wrong,512);
}
