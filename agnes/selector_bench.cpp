// Standalone comparison for Firefly 64ae6b8, SM70. No checkpoint required.
#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/grouped_sparse_index.h"
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace ninfer;

void bench(int groups, int rows, cudaStream_t stream) {
    const int pages=(groups*4+63)/64;
    std::vector<int> table(pages), positions(rows), baseline(rows*2051), trial(rows*2051);
    std::iota(table.rbegin(),table.rend(),0);
    std::iota(positions.begin(),positions.end(),4*groups-rows);
    std::vector<float> scores(groups*rows);
    std::mt19937 rng(2027+groups);
    for(auto& s:scores)s=float(rng()%2048)/16;
    DeviceBuffer ds(scores.size()*4),dt(pages*4),dp(rows*4),da(rows*2051*4),db(rows*2051*4);
    ds.copy_from_host(scores.data(),ds.bytes);
    dt.copy_from_host(table.data(),dt.bytes);
    dp.copy_from_host(positions.data(),dp.bytes);
    DeviceBuffer scratch(std::max<std::size_t>(256,ops::causal_group_topk_workspace_bytes(groups,rows)));
    WorkspaceArena workspace(DeviceSpan{scratch.p,scratch.bytes});
    Tensor s(ds.p,DType::FP32,{groups,rows}),t(dt.p,DType::I32,{pages}),p(dp.p,DType::I32,{rows});
    Tensor a(da.p,DType::I32,{2051,rows}),b(db.p,DType::I32,{2051,rows});
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start,end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    auto run=[&](bool paged){
        CUDA_CHECK(cudaEventRecord(start,stream));
        if(paged)ops::causal_group_topk(s,p,t,b,workspace,stream);
        else ops::causal_group_topk(s,p,a,workspace,stream);
        CUDA_CHECK(cudaEventRecord(end,stream));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));
        return ms;
    };
    run(false);
    run(true);
    for(int i=0;i<6;++i){
        float old,newer;
        if(i%2){newer=run(true);old=run(false);}
        else{old=run(false);newer=run(true);}
        da.copy_to_host(baseline.data(),da.bytes);
        db.copy_to_host(trial.data(),db.bytes);
        if(baseline!=trial)throw std::runtime_error("selection mismatch");
        std::printf("%d,%d,%d,%.6f,%.6f,%zu\n",groups,rows,i,old,newer,trial.size());
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
}

int main(){
    DeviceContext ctx(0);
    std::puts("groups,rows,run,ordinary_ms,paged_ms,matched_ids");
    for(int groups:{2048,2049,4096,4608,5120,8161,8192})
        for(int rows:{16,128,1024})bench(groups,rows,ctx.stream);
}
