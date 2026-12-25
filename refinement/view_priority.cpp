// Prioritize projection and sorting ahead of the longer RGB-D blend, as in
// Instant2DGS. PyTorch owns the captured graph, tensor storage and graph pool.
// This helper owns only a second executable with per-node priorities enabled.
#include <cuda.h>
#include <cstring>
#include <vector>
#define CHECK(call) do { CUresult e=(call); if (e!=CUDA_SUCCESS) return e; } while (0)
extern "C" int make_view_exec(CUgraph graph, CUgraphExec* result) {
    size_t count=0;
    int lowest=0, highest=0;
    CHECK(cuCtxGetStreamPriorityRange(&lowest, &highest));
    CHECK(cuGraphGetNodes(graph,nullptr,&count));
    std::vector<CUgraphNode> nodes(count);
    CHECK(cuGraphGetNodes(graph,nodes.data(),&count));
    int blends=0;
    for(auto node:nodes) {
        CUgraphNodeType type;
        CHECK(cuGraphNodeGetType(node,&type));
        if (type!=CU_GRAPH_NODE_TYPE_KERNEL) continue;
        CUDA_KERNEL_NODE_PARAMS params{};
        CHECK(cuGraphKernelNodeGetParams(node,&params));
        const char* name=nullptr;
        CHECK(cuFuncGetName(&name,params.func));
        const bool blend=std::strstr(name,"renderCUDA")!=nullptr;
        blends+=blend;
        CUkernelNodeAttrValue attr{};
        attr.priority=blend ? lowest : highest;
        CHECK(cuGraphKernelNodeSetAttribute(node,CU_KERNEL_NODE_ATTRIBUTE_PRIORITY,&attr));
    }
    if(blends!=1) return -1;
    CHECK(cuGraphInstantiate(result,graph,CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY));
    return 0;
}
extern "C" int launch_view(CUgraphExec exec, CUstream stream) {return cuGraphLaunch(exec,stream);}
extern "C" int drop_view_exec(CUgraphExec exec) {return cuGraphExecDestroy(exec);}
