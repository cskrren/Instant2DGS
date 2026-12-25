// Adjoint of -weight/N * dot(normalize(dy cross dx), rendered_normal).
// Each valid pixel contributes to four neighboring depths and its own normal.
__global__ void normal_vjp(int w,int h,const float* d,const float* norm,const float* rays,
                           const long long* bank,float* dg,float* ng,float scale) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x, n=w*h;
    if(i<w || i>=n-w || i%w==0 || i%w==w-1)return;
    if(!(d[i]>.2f && d[i+w]>.2f && d[i-w]>.2f && d[i+1]>.2f && d[i-1]>.2f))return;
    const float* r=rays+(*bank)*3*n;
    auto dir=[&](int j){return make_float3(r[j],r[n+j],r[2*n+j]);};
    float3 dy=d[i+w]*dir(i+w)-d[i-w]*dir(i-w);
    float3 dx=d[i+1]*dir(i+1)-d[i-1]*dir(i-1);
    float3 t=cross(dy,dx);
    float l2=dot(t,t), inv=rsqrtf(fmaxf(l2,1.e-20f));
    float3 u=inv*t, g={norm[i],norm[n+i],norm[2*n+i]};
    if(l2>=1.e-20f)g=g-dot(g,u)*u;
    g=(scale*inv)*g;
    float3 gy=cross(dx,g),gx=cross(g,dy);
    atomicAdd(dg+i+w, dot(gy,dir(i+w)));
    atomicAdd(dg+i-w,-dot(gy,dir(i-w)));
    atomicAdd(dg+i+1, dot(gx,dir(i+1)));
    atomicAdd(dg+i-1,-dot(gx,dir(i-1)));
    ng[i]+=scale*u.x;ng[n+i]+=scale*u.y;ng[2*n+i]+=scale*u.z;
}
extern "C" void normals(cudaStream_t st,int w,int h,const float* d,const float* norm,const float* rays,
                        const long long* bank,float* dg,float* ng,float weight){
    normal_vjp<<<(w*h+255)/256,256,0,st>>>(w,h,d,norm,rays,bank,dg,ng,-weight/(w*h));
}
__global__ void target_rgb(int N,int size,const float* rgb,const long long* pair,const long long* pix,
                         const long long* bank,float* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    int k=pix[*bank*N+i];
    #pragma unroll
    for(int c=0;c<3;++c)out[c*N+i]=rgb[(*pair*3+c)*size+k];
}
extern "C" void target(cudaStream_t st,int n,int size,const float* rgb,const long long* pair,
                       const long long* pix,const long long* bank,float* out){
    target_rgb<<<(n+255)/256,256,0,st>>>(n,size,rgb,pair,pix,bank,out);
}
