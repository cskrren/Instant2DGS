// Train a two-radius disk. GGGS sees a temporary normal radius tied to
// min(sx,sy) and the existing 3D antialiasing footprint.
#include "hot.cu"

__global__ void disk_update(int P,float* xyz,float* s,float* o,float* q,const float* f,
 const float* sc,const float* op,const float* r,const float* gx,const float* gs,const float* go,
 const float* gr,float* m,float* v,const float* lr,float ratio,float floor_factor){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=P)return;
 float a=lr[4],b=lr[5],g=go[i]*op[i],n=0,dotg=0;
 const int off=3*i;
 float ds[3];
 #pragma unroll
 for(int k=0;k<3;++k){
   int j=off+k;
   float u=f[i]/sc[j];ds[k]=gs[j]*sc[j]*(1-u*u)+g*u*u;
   adam(xyz,j,gx[j],m,v,j,lr[0],a,b);
 }
 // z=min(t,max(t*ratio,floor_factor*f)), t=min(sx,sy), all radii linear.
 const int small=s[off]<=s[off+1]?0:1;
 const float t=__expf(s[off+small]),floor_radius=floor_factor*f[i];
 if(t<=floor_radius || ratio*t>floor_radius)ds[small]+=ds[2];
 #pragma unroll
 for(int k=0;k<2;++k)adam(s,off+k,ds[k],m,v,3*P+off+k,lr[1],a,b);
 const float st=fminf(s[off],s[off+1]);
 s[off+2]=fminf(st,fmaxf(st+__logf(ratio),__logf(floor_radius)));
 adam(o,i,g/(1+__expf(o[i])),m,v,6*P+i,lr[2],a,b);
 #pragma unroll
 for(int k=0;k<4;++k){int j=4*i+k;n+=q[j]*q[j];dotg+=r[j]*gr[j];}
 #pragma unroll
 for(int k=0;k<4;++k){int j=4*i+k;adam(q,j,(gr[j]-r[j]*dotg)*rsqrtf(fmaxf(n,1.e-20f)),m,v,7*P+j,lr[3],a,b);}
}
extern "C" void diskstep(cudaStream_t st,int P,float*x,float*s,float*o,float*q,float*f,float*sc,float*op,float*r,
 float*gx,float*gs,float*go,float*gr,float*m,float*v,float*lr,float ratio,float floor_factor){
 disk_update<<<(P+255)/256,256,0,st>>>(P,x,s,o,q,f,sc,op,r,gx,gs,go,gr,m,v,lr,ratio,floor_factor);
}
