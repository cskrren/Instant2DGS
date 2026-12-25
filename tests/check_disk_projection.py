"""CPU reference checks of the disk projection, its adjoint, and tile emission.

The test compiles the production device math as C++ and replaces CUDA-specific
intrinsics with ordinary host math. No GPU, CUDA toolkit, or Python packages
are required. This test complements a production GPU build and rendering run.
"""
from pathlib import Path
import os
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parents[1] / "instantgs"


def part(name, start, end=None):
    body = (SOURCE / name).read_text()
    i = body.index(start)
    return body[i:body.index(end, i) if end else None]


PRELUDE = r"""
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
using namespace std;
#define __device__
#define __host__
#define __forceinline__ inline
#define BLOCK_X 16
#define BLOCK_Y 8
struct float2 { float x, y; };
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };
struct int2 { int x, y; };
struct dim3 { unsigned int x,y,z; };
struct Mean2DConicOpacity { float2 xy, conic_ab, conic_c_opacity; float4 M; float2 w; float z,pad; };
struct Mean2DConicColorGrad { float2 dL_dmean2D; float3 dL_dconic2D,dL_dcolors; float4 dM; float2 dw; float dz,pad; };
constexpr float kHalfColorScale=128.f, kConicLog2Scale=-0.7213475204444817f;
constexpr int kPairKeyDepthBudget=32;
float __high2float(float2 x){return x.y;}
unsigned int __float2uint_rd(float x){return static_cast<unsigned>(floorf(x));}
unsigned int __float_as_uint(float x){ unsigned int u; memcpy(&u, &x, sizeof(x)); return u; }
float rcpApprox(float x){ return 1.f/x; }
float sqrtApprox(float x){ return sqrtf(x); }
float rsqrtApprox(float x){ return 1.f/sqrtf(x); }
float divApprox(float x,float y){ return x/y; }
float expApprox(float x){ return expf(x); }
float log2Approx(float x){ return log2f(x); }
"""

MASK_PRELUDE = r"""
template <int COMPONENTS, bool SCALE_DAR>
bool stepEnabled(int lane, int round, int count, unsigned int update_mask) {
    const int elements = count * COMPONENTS;
    bool live[COMPONENTS], update[COMPONENTS];
"""

TEST = r"""
    return update[round];
}

template<int N, bool SCALE_DAR=false>
bool testMask() {
    for (int count=1; count<=32; ++count) {
        for (unsigned int mask : {0u, 0xaaaaaaaau, 0x55555555u, 0xffffffffu, 0x80000001u}) {
            for (int round=0; round<N; ++round) {
                for (int lane=0; lane<32; ++lane) {
                    int flat=32*round+lane, component=flat%N, point=flat/N;
                    bool expected=point<count && ((mask >> point)&1u) && (!SCALE_DAR || component<2);
                    if(stepEnabled<N,SCALE_DAR>(lane,round,count,mask)!=expected)
                        return false;
                }
            }
        }
    }
    return true;
}

// Independent projection of two quaternion tangent axes, in float64.
double objective(const array<double,10>& p, const float* view,
                 const ViewIntrinsics& intr, const Mean2DConicColorGrad& g) {
    double norm = 0;
    for(int i=6;i<10;i++) norm += p[i]*p[i];
    norm = sqrt(norm);
    double a=p[6]/norm, b=p[7]/norm, c=p[8]/norm, d=p[9]/norm;
    double tangents[3][2] = {{1.-2.*(c*c+d*d),2.*(b*c-a*d)},
                             {2.*(b*c+a*d),1.-2.*(b*b+d*d)},
                             {2.*(b*d-a*c),2.*(c*d+a*b)}};
    double C[3]={}, A[3][2]={};
    for(int i=0;i<3;i++) {
        C[i]=view[12+i];
        for(int k=0;k<3;k++) {
            C[i] += view[4*k+i]*p[k];
            for (int j=0;j<2;j++) A[i][j] += view[4*k+i]*tangents[k][j]*exp(p[3+j]);
        }
    }
    double result=g.dz*C[2];
    double GM[2][2]={{g.dM.x,g.dM.y},{g.dM.z,g.dM.w}};
    for(int i=0;i<2;i++) {
        const double slope=C[i]/C[2], focal=i? intr.focal_y:intr.focal_x;
        result += slope*(i? intr.inv_tan_fovy*g.dL_dmean2D.y:intr.inv_tan_fovx*g.dL_dmean2D.x);
        result += (i?g.dw.y:g.dw.x)*A[2][i]/C[2];
        for(int j=0;j<2;j++)
            result += GM[i][j]*focal*(A[i][j]-slope*A[2][j])/C[2];
    }
    return result;
}

int main() {
    if (!testMask<3,true>() || !testMask<3>() || !testMask<4>() || !testMask<1>()) return 4;
    printf("Adam masks passed for scale, position, rotation and opacity\n");
    mt19937 rng(7);
    auto random = [&]() { return uniform_real_distribution<float>(-1.f,1.f)(rng); };
    ViewIntrinsics intr=viewIntrinsics(800,600,0.71f,0.6f);
    double worst=0.;
    for(int i=0;i<1000;i++) {
        const float angle=3.f*random();
        float view[16]={cosf(angle),0.f,sinf(angle),0.f, 0.f,1.f,0.f,0.f,
                        -sinf(angle),0.f,cosf(angle),0.f, random(),random(),3.f,1.f};
        float3 mean={random(),random(),random()};
        vec3 logs(random()-2.f,random()-2.f,random());
        vec4 quaternion(random(),random(),random(),random());
        auto act=activateGaussian(logs,quaternion);
        const auto R=quatToRotation(act.rotation);
        Mean2DConicColorGrad g{};
        g.dM={random(),random(),random(),random()};
        g.dL_dmean2D={random(),random()}; g.dw={random(),random()}; g.dz=random();
        mat3 G(0.f);
        float3 mean_grad=computeDiskBackward(mean,act.scale,R,intr,view,g,g.dL_dmean2D,G);
        vec3 sg; vec4 qg;
        scaleRotationGrad(act,R,G,sg,qg);
        double analytic[10]={mean_grad.x,mean_grad.y,mean_grad.z,sg.x,sg.y,sg.z,qg.x,qg.y,qg.z,qg.w};
        array<double,10> p={mean.x,mean.y,mean.z,logs.x,logs.y,logs.z,
                            quaternion.x,quaternion.y,quaternion.z,quaternion.w};
        for(int j=0;j<10;j++) {
            constexpr double eps=1.e-6;
            p[j]+=eps; const double plus=objective(p,view,intr,g);
            p[j]-=2*eps; const double minus=objective(p,view,intr,g); p[j]+=eps;
            const double numeric=(plus-minus)/(2*eps);
            const double diff=fabs(numeric-analytic[j])/(1.+fabs(numeric));
            if(!(diff<2.e-4)) {
                printf("gradient mismatch at case %d, variable %d: got %g, expected %g\n",i,j,analytic[j],numeric);
                return 1;
            }
            worst=max(worst,diff);
        }
    }
    printf("10000 finite differences passed, max |error|/(1+|reference|) %.6g\n",worst);

    // Compare emitted tiles against brute-force ray/disk intersections, including
    // very thin projected disks, off-frame centers and near-plane crossings.
    constexpr int W=128,H=80;
    constexpr dim3 grid={W/BLOCK_X,H/BLOCK_Y,1};
    unsigned long long hits=0, culled=0;
    for(int i=0;i<4000;i++) {
        Mean2DConicOpacity g{};
        g.xy={W*(.5f+.8f*random()), H*(.5f+.8f*random())};
        float scale=expf(1.f+4.f*random());
        g.M={random()*scale,random()*scale,random()*scale,random()*scale};
        if(i%4==0) g.M.w=0.f, g.M.z=0.f;
        g.w={.4f*random(),.4f*random()};
        g.z=2.21f+2.f*random();
        g.conic_c_opacity.y=.5f+.495f*random();
        const bool outside=diskOutsideFrame(g,{W-1,H-1});
        culled+=outside;
        float4 conic=diskTileConic(g);
        const auto walk=prepareTileWalk(g.xy,conic,grid,1.f,{W-1,H-1});
        bool emitted[grid.x*grid.y]={};
        if(!outside && walk.valid) {
            const auto n=processTiles<Count>(walk,conic,g.xy,grid,PairKeyEmit{});
            vector<uint64_t> keys(n);
            PairKeyEmit e={keys.data(),0,0,0,n,g.z,1.f,8,40};
            writePairKeys(g.xy,conic,grid,1.f,{W-1,H-1},e);
            for(auto key:keys) {
                if((key>>32)>=grid.x*grid.y || emitted[key>>32]) return 2;
                emitted[key>>32]=true;
            }
        }
        const double threshold=2.*log(256.*g.conic_c_opacity.y);
        for(int y=0;y<H;y++) for(int x=0;x<W;x++) {
            double dx=x-g.xy.x,dy=y-g.xy.y;
            double det=(g.M.x-dx*g.w.x)*(g.M.w-dy*g.w.y)-(g.M.y-dx*g.w.y)*(g.M.z-dy*g.w.x);
            bool contributes=(2.*(dx*dx+dy*dy)<=threshold);
            if(det!=0.) {
                double u=(g.M.w*dx-g.M.y*dy)/det,v=(g.M.x*dy-g.M.z*dx)/det;
                contributes|=(u*u+v*v<=threshold && g.z*(1.+u*g.w.x+v*g.w.y)>kNearPlane);
            }
            if(!contributes) continue;
            hits++;
            if(!emitted[(y/BLOCK_Y)*grid.x+x/BLOCK_X]) {
                printf("miss at case %d, pixel (%d,%d)\n",i,x,y);
                return 3;
            }
        }
    }
    if(culled==0 || hits==0) return 5;
    printf("4000 disks, %llu culled, %llu contributing pixels, no missed full-support tiles\n",culled,hits);
}
"""


def host_code():
    return "\n".join([
        PRELUDE,
        part("common/math.cuh", "struct vec3", "__device__ __forceinline__ float rcpApprox"),
        part("common/gaussian.cuh", "__forceinline__ __device__ float rotationNormSquared",
             "__forceinline__ __device__ vec4 loadRotation"),
        part("common/gaussian.cuh", "__forceinline__ __device__ float2 quaternionPlaneEntries",
             "__forceinline__ __device__ float viewDirInverseLength"),
        part("rasterizer/projection.cuh", "constexpr float kNearPlane",
             "__device__ __forceinline__ uint32_t packHalves"),
        part("rasterizer/disk_projection.cuh", "struct DiskProjection"),
        part("rasterizer/backward_step.cu", "__device__ __forceinline__ float3 computeDiskBackward",
             "__device__ __forceinline__ float2 meanGrad2D"),
        part("rasterizer/tile_walk.cuh", "__device__ inline float2 computeEllipseIntersection"),
    ])


def main():
    code = "\n".join([
        host_code(),
        MASK_PRELUDE,
        part("training/adam.cuh", "const int linear = lane + round * 32;\n\t\tlive[round] = linear < elements;",
             "state[round].word = 0;"),
        TEST,
    ])
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d)/"disk_test"
        subprocess.run([os.environ.get("CXX", "c++"), "-O2", "-std=c++17", "-x", "c++", "-",
                        "-o", str(exe)], input=code, text=True, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
