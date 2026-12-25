"""Test the production ray intersection and pixel adjoint against float64 differences.

The host test substitutes float arithmetic for the half intrinsics to check the
continuous derivatives before rounding. It needs only Python and a C++17 compiler.
"""

import os
from pathlib import Path
import subprocess
import tempfile

from check_disk_projection import PRELUDE, part


HOST = r"""
using __half = float;
float __float2half_rn(float x) { return x; }
float __half2half2(float x) { return x; }
float __low2float(float x) { return x; }
float h2exp2Approx(float x) { return exp2f(x); }
float2 make_float2(float x, float y) { return {x, y}; }
struct BucketSlot { Mean2DConicOpacity geometry; };

// Replay a full warp, resolving one more dependent exchange in each pass.
constexpr unsigned kFullMask = ~0u;
float sent[2][32][16];
int pass, current_lane, exchange_index;
float __shfl_xor_sync(unsigned, float value, int bit) {
    int i = exchange_index++;
    sent[pass & 1][current_lane][i] = value;
    return sent[(pass + 1) & 1][current_lane ^ bit][i];
}
"""

TEST = r"""
template<bool ABS_GRAD>
bool checkReduction() {
    constexpr int n = ABS_GRAD ? 14 : 12;
    bool seen[n]={};
    float total[n]={};
    for(pass=0;pass<=5;pass++) {
        for(current_lane=0;current_lane<32;current_lane++) {
            float channels[16];
            for(int k=0;k<16;k++) {
                channels[k]=float((current_lane*79 + k*23 + current_lane*k)%37-18);
                if(pass==0 && k<n) total[k]+=channels[k];
            }
            exchange_index=0;
            const float result=reduceChannels<8,n>(channels,current_lane);
            const auto k=outputChannel<ABS_GRAD>(current_lane);
            if(pass==5 && k<n) {
                if(seen[k] || result!=total[k]) return false;
                seen[k]=true;
            }
        }
    }
    return all_of(seen,seen+n,[](bool x){return x;});
}

bool checkQuadrants() {
    mt19937 rng(127);
    auto r=[&](){return uniform_real_distribution<float>(-1.f,1.f)(rng);};
    int kept=0,hits=0;
    constexpr int trials=50000;
    for(int i=0;i<trials;i++) {
        const float ox=16*(rng()%256), oy=8*(rng()%256);
        float su=expf(8*r()-2.3f), sv=expf(7*r()-2.f);
        if(i%2==0) {su=expf(2*r()-.3f);sv=expf(2*r()-.2f);}
        const float a=3.14f*r(), b=3.14f*r(), c=cosf(a), s=sinf(a), x=cosf(b), y=sinf(b);
        Mean2DConicOpacity g{};
        g.M={c*su*x-s*sv*y,-c*su*y-s*sv*x,s*su*x+c*sv*y,-s*su*y+c*sv*x};
        if(i%73==0) g.M.x=g.M.z=0;
        const float delta=i%7==0 ? .8f : expf(5*r()-5.f);
        g.w={delta*r(),delta*r()};
        g.xy={ox+8+(10+max(su,sv))*r(),oy+4+(6+max(su,sv))*r()};
        g.z=expf(1.5f*(r()+1))+.2f;
        const float exponent=-4.f*(1.f+r());
        const unsigned mask=diskQuadrants(g,exponent,{ox+3.5f,oy+1.5f});
        kept+=__builtin_popcount(mask);
        for(int py=0;py<8;py++) for(int px=0;px<16;px++) {
            const auto sample=diskSample(g,{ox+px-g.xy.x,oy+py-g.xy.y});
            if(!sample.valid || fmaf(kConicLog2Scale,sample.rho,exponent)<-8.f-1.f/256.f) continue;
            if(!(mask & (1u<<((px>>3)+2*(py>>2))))) {
                printf("missed quadrant in case %d at (%d,%d)\n",i,px,py);
                return false;
            }
            hits++;
        }
    }
    printf("%d quadrants kept of %d, %d contributions, no misses\n",kept,4*trials,hits);
    return hits>0 && kept<4*trials;
}

// Solve using the inverse tangent matrix, then correct its coordinates for depth.
double objective(const array<double, 12>& p, const PixelState& prior, double T) {
    const double x=-p[0], y=-p[1], det=p[2]*p[5]-p[3]*p[4];
    const double u=(p[5]*x-p[3]*y)/det, v=(p[2]*y-p[4]*x)/det;
    const double z=1./(1.-p[6]*u-p[7]*v);
    const double rho=min((u*u+v*v)*z*z,2.*(x*x+y*y));
    const double alpha=exp(p[11]-.5*rho);
    const double color=p[8]*prior.gradient.x+p[9]*prior.gradient.y+p[10]*prior.gradient.z;
    return T*(alpha*color+(1.-alpha)*prior.suffix);
}

int main() {
    if(!checkReduction<false>() || !checkReduction<true>()) return 6;
    printf("Warp reductions passed for 12 and 14 gradients\n");
    if(!checkQuadrants()) return 7;
    Mean2DConicOpacity flat{};
    flat.z=1.f;
    const auto sample=diskSample(flat,{.25f,-.25f});
    if(!sample.valid || !sample.lowpass || sample.rho!=.25f) return 1;
    flat.z=kNearPlane;
    if(diskSample(flat,{0.f,0.f}).valid) return 2;

    mt19937 rng(42);
    auto r=[&](){ return uniform_real_distribution<float>(-1.f,1.f)(rng); };
    int hits[2]={};
    double worst=0;
    for(int i=0;i<20000;i++) {
        Mean2DConicOpacity g{};
        g.xy={2*r(),2*r()}; g.z=2;
        g.M={3*r(),3*r(),3*r(),3*r()}; g.w={.35f*r(),.35f*r()};
        const auto s=diskSample(g,{-g.xy.x,-g.xy.y});
        // Only compare where infinitesimal perturbations preserve both branches.
        const float radial=s.uv.x*s.uv.x+s.uv.y*s.uv.y;
        const float floor_rho=2*(g.xy.x*g.xy.x+g.xy.y*g.xy.y);
        if(!s.valid || fabsf(s.inv_det)>25 || fabsf(radial-floor_rho)<1.e-3f ||
           fabsf(g.M.x*g.M.w-g.M.y*g.M.z)<1.e-4f) continue;
        const float opacity=.5f+.3f*r(), alpha=opacity*expf(-.5f*s.rho);
        if(alpha<.005f) continue;
        const float T=.55f+.4f*r();
        const PixelState prior={1,T*(1-alpha),r(),{r(),r(),r()}};
        auto pixel=prior;
        const float3 color={r(),r(),r()};
        float sum[16]={};
        blendDisk<true,true>(pixel,0,{g},{0.f,0.f},color,log2f(opacity),.1f,sum);
        if(sum[Hit]!=1 || sum[MaxT]!=1 || sum[AbsX]!=fabsf(sum[MeanX]) || sum[AbsY]!=fabsf(sum[MeanY]))
            return 3;

        array<double,12> p={g.xy.x,g.xy.y,g.M.x,g.M.y,g.M.z,g.M.w,g.w.x,g.w.y,
                            color.x,color.y,color.z,log(double(opacity))};
        if(fabs(pixel.T-T)>1.e-5 || fabs(pixel.suffix*T-objective(p,prior,T))>1.e-5) return 4;
        for(int j=0;j<12;j++) {
            constexpr double eps=1.e-6;
            p[j]+=eps; const double plus=objective(p,prior,T);
            p[j]-=2*eps; const double minus=objective(p,prior,T); p[j]+=eps;
            const double exact=(plus-minus)/(2*eps);
            const double error=fabs(sum[j]-exact)/(1.+fabs(exact));
            if(!(error<2.e-4)) {
                printf("case %d, variable %d: got %g, expected %g\n", i,j,sum[j],exact);
                return 5;
            }
            worst=max(worst,error);
        }
        hits[s.lowpass]++;
    }
    printf("%d perspective and %d low-pass samples, 12 finite differences each, max normalized error %.6g\n",
           hits[0],hits[1],worst);
    return hits[0]<1000 || hits[1]<1000;
}
"""


def main():
    code = "\n".join([
        PRELUDE, HOST,
        part("rasterizer/projection.cuh", "constexpr float kNearPlane", "__forceinline__"),
        part("rasterizer/projection.cuh", "constexpr int kMinAlphaExponent", "constexpr int kInverseMinAlpha"),
        part("rasterizer/disk_sample.cuh", "struct DiskSample"),
        part("rasterizer/backward.cu", "static_assert(BLOCK_X", "// The reverse pass"),
        part("rasterizer/backward.cu", "template<int Bit, int Count>", "enum Channel"),
        part("rasterizer/backward.cu", "struct PixelState", "__device__ __forceinline__ float halfAt"),
        part("rasterizer/backward.cu", "enum Channel", "\n}\n\ntemplate <RenderVariant"),
        TEST,
    ])
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / "disk_sample_test"
        subprocess.run([os.environ.get("CXX", "c++"), "-O2", "-std=c++17", "-x", "c++", "-", "-o", str(exe)],
                       input=code, text=True, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
