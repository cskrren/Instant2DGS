#pragma once
#include <cuda_runtime.h>
#include "indexed_v7.cuh"

// The host passes device-resident pair and bank selectors. Preserve those
// pointers across CUDA Graph replays, including swaps and repeated views.
extern "C" void ncc_v7_gate(cudaStream_t st, int W, int H, int w, int h,
    float fx, float fy, const long long* pair, const float* d, const int2* uv,
    const float* R, const float* T, float* cache, float* confidence,
    float tol, float fallback, int crop, const long long* bank, int stride) {
    indexed_gate_v7<<<(w*h+255)/256,256,0,st>>>(w*h,W,H,w,h,fx,fy,pair,
        d,uv,R,T,cache,confidence,tol,fallback,crop,bank,stride);
}

extern "C" void ncc_v7_patch(cudaStream_t st, int n, int W, int H, float fx, float fy,
    const float* depth, const float* norm, const int2* uv, const float* R, const float* T,
    const float* gray, const long long* pair, const long long* bank,
    const float* confidence, float* cc, float* gd, float3* gn, bool* ok) {
    indexed_ncc_v7<3,true><<<(n+255)/256,256,0,st>>>(n,depth,norm,uv,R,T,
        gray,pair,bank,confidence,fx,fy,(W-1)*.5f,(H-1)*.5f,
        fx,fy,(W-1)*.5f,(H-1)*.5f,H,W,H,W,cc,gd,gn,ok);
}
