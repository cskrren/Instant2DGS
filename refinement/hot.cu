// Training-only kernels. Compile against the upstream GGGS warp-patch-ncc implementation.
#include <cuda_runtime.h>
#include "warp_patch_ncc_impl.cu"
#include <cmath>

__global__ void activate(int P,const float* s,const float* op,const float* q,const float* filt,
                         float* scale,float* opacity,float* rot){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=P)return;
 float a=1.f/(1.f+__expf(-op[i])),f=filt[i],n=0;
 #pragma unroll
 for(int k=0;k<3;++k){float x=__expf(s[3*i+k]),y=sqrtf(x*x+f*f);scale[3*i+k]=y;a*=x/y;}
 opacity[i]=a;
 #pragma unroll
 for(int k=0;k<4;++k)n+=q[4*i+k]*q[4*i+k];
 #pragma unroll
 for(int k=0;k<4;++k)rot[4*i+k]=q[4*i+k]*rsqrtf(fmaxf(n,1.e-20f));
}
extern "C" void prep(cudaStream_t st,int P,float*s,float*o,float*q,float*f,float*sc,float*op,float*r){
 activate<<<(P+255)/256,256,0,st>>>(P,s,o,q,f,sc,op,r);
}
__device__ inline void adam(float* p,int idx,float grad,float* m,float* v,int j,float lr,float a,float b){
 float g=isfinite(grad)?grad:0.f;
 float u=.9f*m[j]+.1f*g,w=.999f*v[j]+.001f*g*g;
 m[j]=u;v[j]=w;
 p[idx]-=lr*a*u/(sqrtf(w*b)+1.e-15f);
}
__global__ void update(int P,float* xyz,float* s,float* o,float* q,const float* f,
 const float* sc,const float* op,const float* r,const float* gx,const float* gs,const float* go,
 const float* gr,float* m,float* v,const float* lr){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=P)return;
 float a=lr[4],b=lr[5],g=go[i]*op[i],n=0,dotg=0;
 #pragma unroll
 for(int k=0;k<3;++k){
   int j=3*i+k;
   float u=f[i]/sc[j];float t=gs[j]*sc[j]*(1-u*u)+g*u*u;
   adam(xyz,j,gx[j],m,v,j,lr[0],a,b);
   adam(s,j,t,m,v,3*P+j,lr[1],a,b);
 }
 adam(o,i,g/(1+__expf(o[i])),m,v,6*P+i,lr[2],a,b);
 #pragma unroll
 for(int k=0;k<4;++k){int j=4*i+k;n+=q[j]*q[j];dotg+=r[j]*gr[j];}
 #pragma unroll
 for(int k=0;k<4;++k){int j=4*i+k;adam(q,j,(gr[j]-r[j]*dotg)*rsqrtf(fmaxf(n,1.e-20f)),m,v,7*P+j,lr[3],a,b);}
}
extern "C" void step(cudaStream_t st,int P,float*x,float*s,float*o,float*q,float*f,float*sc,float*op,float*r,
 float*gx,float*gs,float*go,float*gr,float*m,float*v,float*lr){
 update<<<(P+255)/256,256,0,st>>>(P,x,s,o,q,f,sc,op,r,gx,gs,go,gr,m,v,lr);
}
// Upstream patch NCC, fixed-size launch, in the caller's CUDA stream.
// The call site passes dense vectors at sampled locations; no host compaction.
extern "C" void patch(cudaStream_t st,int P,int w,int h,float fx,float fy,
 float*d,float*n,int*uv,float*R,float*T,float*ref,float*src,float*cc,float*gd,float*gn,bool*ok){
 forward_mode_differentiation_CUDA<3,true><<<(P+255)/256,256,0,st>>>(P,d,(float3*)n,(int2*)uv,R,T,ref,src,fx,fy,(w-1)*.5f,(h-1)*.5f,fx,fy,(w-1)*.5f,(h-1)*.5f,h,w,h,w,cc,gd,(float3*)gn,ok);
}
// Neighbor depth is stop-gradient and refreshed whenever a camera is sampled.
// Convert the projected depth residual to the reference-camera pixel error.
__global__ void consistency(int N,int W,int H,int w,int h,float fx,float fy,
 const long long* views,const float* d,const int2* uv,const float* R,const float* T,
 float* cache,float* weights,float tolerance,float fallback,int crop,const long long* bank,int stride){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;
 float z=d[i];
 // Map samples within the chosen cell by their grid index, avoiding
 // duplicate writers on odd-height crops after integer UV rounding.
 int cell=int(*bank)/(stride*stride);
 int tx0=cell%crop*w+i%w,ty0=cell/crop*h+i/w;
 w*=crop;h*=crop;N=w*h;
 cache[views[0]*N+ty0*w+tx0]=z;
 weights[i]=0;
 if(!(z>.2f))return;
 float cx=(W-1)*.5f,cy=(H-1)*.5f;
 float x=(uv[i].x-cx)/fx,y=(uv[i].y-cy)/fy;
 float ax=(R[0]*x+R[3]*y+R[6])*z+T[0],ay=(R[1]*x+R[4]*y+R[7])*z+T[1],az=(R[2]*x+R[5]*y+R[8])*z+T[2];
 if(!(az>.2f))return;
 float u=(ax/az*fx+cx+.5f)*w/W-.5f, v=(ay/az*fy+cy+.5f)*h/H-.5f;
 int ix=__float2int_rd(u),iy=__float2int_rd(v);
 if(ix<0||ix>=w-1||iy<0||iy>=h-1)return;
 const float* p=cache+views[1]*N+iy*w+ix;
 float a=u-ix,b=v-iy;
 float dz=(1-b)*((1-a)*p[0]+a*p[1])+b*((1-a)*p[w]+a*p[w+1]);
 float s=dz/az;
 float m=(s-1);
 float invz=1.f/fmaxf(.2f,z*s+m*(R[6]*T[0]+R[7]*T[1]+R[8]*T[2]));
 float tx=R[0]*T[0]+R[1]*T[1]+R[2]*T[2],ty=R[3]*T[0]+R[4]*T[1]+R[5]*T[2],tz=R[6]*T[0]+R[7]*T[1]+R[8]*T[2];
 float dist=hypotf((tx-x*tz)*fx,(ty-y*tz)*fy)*fabsf(m)*invz;
 weights[i]=dz<=.2f?fallback:(dist<tolerance?__expf(-dist/tolerance):0.f);
}
extern "C" void gate(cudaStream_t st,int W,int H,int w,int h,float fx,float fy,long long* ids,float*d,int*uv,float*R,float*T,float*cache,float*weights,float tol,float fallback,int crop,const long long* bank,int stride){
 consistency<<<(w*h+255)/256,256,0,st>>>(w*h,W,H,w,h,fx,fy,ids,d,(int2*)uv,R,T,cache,weights,tol,fallback,crop,bank,stride);
}
#include "loss.cuh"
