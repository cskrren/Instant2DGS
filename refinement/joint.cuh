// Include at the end of hot.cu. The loss workspace is owned by PyTorch and
// reused by the captured graph. All reductions complete on the caller's stream.
#pragma once
namespace gggs_joint {
constexpr int kBlock = 256;
__global__ void prepare(int n,int size,const float* depth,const float* norm,
                        const int2* uv,const float* gray,const long long* pair,
                        const long long* bank,float* safe,float3* normal,int2* coord,
                        float* images,bool* ok){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size){
        images[i]=gray[pair[0]*size+i];
        images[size+i]=gray[pair[1]*size+i];
    }
    if(i<n){
        float z=depth[i];
        safe[i]=z>.2f?z:1.f;
        normal[i]=make_float3(norm[i],norm[n+i],norm[2*n+i]);
        coord[i]=uv[*bank*n+i];
        // The NCC kernel returns early for border samples. Never read cc, gd
        // or gn there, even when a previous replay left valid values.
        ok[i]=false;
    }
}
__device__ __forceinline__ float3 warp_sum3(float3 v) {
    #pragma unroll
    for(int k=16;k>0;k>>=1) {
        v.x+=__shfl_down_sync(0xffffffffu,v.x,k);
        v.y+=__shfl_down_sync(0xffffffffu,v.y,k);
        v.z+=__shfl_down_sync(0xffffffffu,v.z,k);
    }
    return v;
}
// Every thread, including those outside the last partial batch, participates.
// Only thread zero consumes the final sum.
__device__ __forceinline__ float3 block_sum3(float3 v) {
    __shared__ float3 sums[kBlock/32];
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    v=warp_sum3(v);
    if(lane==0)sums[warp]=v;
    __syncthreads();
    if(warp==0) {
        v=lane<kBlock/32?sums[lane]:make_float3(0.f,0.f,0.f);
        v=warp_sum3(v);
    }
    return v;
}
__global__ void loss_parts(int n,int size,const float* depth,const float* col,
                           const float* rgb,const long long* pix,const long long* pair,
                           const long long* bank,const float* cc,const bool* ok,
                           const float* confidence,float threshold,float color_scale,
                           float* weights,float* cg,float3* parts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float3 v={0.f,0.f,0.f};
    if(i<n) {
        if(ok[i] && depth[i]>.2f && cc[i]>threshold && cc[i]<1.f){
            v.x=confidence?confidence[i]:1.f;
            v.y=cc[i]*v.x;
        }
        weights[i]=v.x;
        const long long p=(*pair)*3*size+pix[*bank*n+i];
        #pragma unroll
        for(int c=0;c<3;++c) {
            float e=col[c*n+i]-rgb[p+c*size];
            cg[c*n+i]=float((e>0.f)-(e<0.f))*color_scale;
            v.z+=fabsf(e);
        }
    }
    v=block_sum3(v);
    if(!threadIdx.x)parts[blockIdx.x]=v;
}
__global__ void finalize(int n,int blocks,const float3* parts,
                         const long long* counter,float* trace) {
    float3 v={0.f,0.f,0.f};
    for(int i=threadIdx.x;i<blocks;i+=blockDim.x) {
        float3 p=parts[i];
        v.x+=p.x;v.y+=p.y;v.z+=p.z;
    }
    v=block_sum3(v);
    if(!threadIdx.x){
        float den=fmaxf(v.x,1.f);
        float* row=trace+3*(*counter);
        row[0]=den;row[1]=v.y/den;row[2]=v.z/(3*n);
    }
}
__device__ __forceinline__ float finite_or_zero(float x) {
    return isfinite(x)?x:0.f;
}
__global__ void grads(int n,const float* weights,const float* gd,const float3* gn,
                      const long long* counter,const float* trace,float ncc,
                      float* dg,float* ng) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float w=weights[i];
    float z=0.f;
    float3 t={0.f,0.f,0.f};
    if(w!=0.f) {
        float factor=(-ncc*w)/trace[3*(*counter)];
        z=finite_or_zero(gd[i]*factor);
        float3 a=gn[i];
        t=make_float3(finite_or_zero(a.x*factor),finite_or_zero(a.y*factor),
                      finite_or_zero(a.z*factor));
    }
    dg[i]=z;
    ng[i]=t.x;ng[i+n]=t.y;ng[i+2*n]=t.z;
}
}
extern "C" void joint_inputs(cudaStream_t st,int n,int size,const float* d,const float* norm,
                             const int2* uv,const float* gray,const long long* pair,
                             const long long* bank,float* safe,float3* normal,int2* coord,
                             float* images,bool* ok){
    using namespace gggs_joint;
    const int m=n>size?n:size;
    prepare<<<(m+kBlock-1)/kBlock,kBlock,0,st>>>(n,size,d,norm,uv,gray,pair,bank,safe,normal,coord,images,ok);
}
extern "C" void joint_output(cudaStream_t st,int n,int size,const float* d,const float* col,
                             const float* rgb,const long long* pix,const long long* pair,
                             const long long* bank,const float* cc,const bool* ok,
                             const float* confidence,float threshold,float color_scale,
                             const float* gd,const float3* gn,const long long* counter,
                             float* trace,float ncc,float* weights,float3* parts,
                             float* cg,float* dg,float* ng) {
    using namespace gggs_joint;
    const int blocks=(n+kBlock-1)/kBlock;
    loss_parts<<<blocks,kBlock,0,st>>>(n,size,d,col,rgb,pix,pair,bank,cc,ok,confidence,
                                      threshold,color_scale,weights,cg,parts);
    finalize<<<1,kBlock,0,st>>>(n,blocks,parts,counter,trace);
    grads<<<blocks,kBlock,0,st>>>(n,weights,gd,gn,counter,trace,ncc,dg,ng);
}
