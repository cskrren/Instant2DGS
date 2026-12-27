// Single-pass update and next-step activation for fixed-size GGGS.
// Same external step ABI as hot.cu. Start with zero moments and one ordinary
// prep. Do not share live optimizer moments with the original layout.
#include <cuda_runtime.h>
#include <cmath>

namespace {
__device__ __forceinline__ float update_value(float p, float grad, float& m, float& v,
                                             float lr, float a, float b) {
    const float g=isfinite(grad)?grad:0.f;
    const float u=.9f*m+.1f*g, w=.999f*v+.001f*g*g;
    m=u; v=w;
    return p-lr*a*u/(sqrtf(w*b)+1.e-15f);
}

__device__ __forceinline__ float dot4(float4 x,float4 y) {
    float v=0.f;
    v+=x.x*y.x;
    v+=x.y*y.y;
    v+=x.z*y.z;
    v+=x.w*y.w;
    return v;
}

__global__ void fused_adam(int P, float* __restrict__ xyz, float* __restrict__ s,
    float* __restrict__ o, float4* __restrict__ q, const float* __restrict__ filter,
    float* __restrict__ sc, float* __restrict__ op, float4* __restrict__ rot,
    const float* __restrict__ gx, const float* __restrict__ gs,
    const float* __restrict__ go, const float4* __restrict__ gr,
    float* __restrict__ m, float* __restrict__ v, const float* __restrict__ lr) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=P) return;
    const int j=3*i;
    const float a=lr[4], b=lr[5], g=go[i]*op[i], f=filter[i];
    // 4P xyz + logit, 4P quaternion, then three independent P-wide
    // scale planes. Both float4 offsets remain aligned even for odd P.
    float4 mx=reinterpret_cast<float4*>(m)[i], vx=reinterpret_cast<float4*>(v)[i];
    xyz[j]=update_value(xyz[j],gx[j],mx.x,vx.x,lr[0],a,b);
    xyz[j+1]=update_value(xyz[j+1],gx[j+1],mx.y,vx.y,lr[0],a,b);
    xyz[j+2]=update_value(xyz[j+2],gx[j+2],mx.z,vx.z,lr[0],a,b);
    const float new_o=update_value(o[i],g/(1+__expf(o[i])),mx.w,vx.w,lr[2],a,b);
    o[i]=new_o;
    reinterpret_cast<float4*>(m)[i]=mx;
    reinterpret_cast<float4*>(v)[i]=vx;
    float alpha=1.f/(1.f+__expf(-new_o));
    #pragma unroll
    for(int k=0;k<3;++k) {
        const int t=j+k, z=(8+k)*P+i;
        const float old=sc[t], u=f/old;
        const float grad=gs[t]*old*(1-u*u)+g*u*u;
        float ms=m[z],vs=v[z];
        const float new_s=update_value(s[t],grad,ms,vs,lr[1],a,b);
        m[z]=ms;v[z]=vs;s[t]=new_s;
        const float x=__expf(new_s),y=sqrtf(x*x+f*f);
        sc[t]=y;alpha*=x/y;
    }
    op[i]=alpha;

    float4 mq=reinterpret_cast<float4*>(m)[P+i], vq=reinterpret_cast<float4*>(v)[P+i];
    const float4 old_q=q[i],r=rot[i],dr=gr[i];
    const float inv=rsqrtf(fmaxf(dot4(old_q,old_q),1.e-20f)),dotg=dot4(r,dr);
    float4 next;
    next.x=update_value(old_q.x,(dr.x-r.x*dotg)*inv,mq.x,vq.x,lr[3],a,b);
    next.y=update_value(old_q.y,(dr.y-r.y*dotg)*inv,mq.y,vq.y,lr[3],a,b);
    next.z=update_value(old_q.z,(dr.z-r.z*dotg)*inv,mq.z,vq.z,lr[3],a,b);
    next.w=update_value(old_q.w,(dr.w-r.w*dotg)*inv,mq.w,vq.w,lr[3],a,b);
    reinterpret_cast<float4*>(m)[P+i]=mq;
    reinterpret_cast<float4*>(v)[P+i]=vq;
    q[i]=next;
    const float norm=rsqrtf(fmaxf(dot4(next,next),1.e-20f));
    rot[i]=make_float4(next.x*norm,next.y*norm,next.z*norm,next.w*norm);
}
} // namespace

extern "C" void step(cudaStream_t st,int P,float*x,float*s,float*o,float*q,float*f,float*sc,float*op,float*r,
                      float*gx,float*gs,float*go,float*gr,float*m,float*v,float*lr) {
    // q,r,gr,m,v are contiguous, 16-byte aligned CUDA allocations in Sprint.
    fused_adam<<<(P+127)/128,128,0,st>>>(P,x,s,o,reinterpret_cast<float4*>(q),f,sc,op,
        reinterpret_cast<float4*>(r),gx,gs,go,reinterpret_cast<const float4*>(gr),m,v,lr);
}
