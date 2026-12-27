// Bounded projective fusion. World coordinates and depth are in COLMAP units.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <cmath>

// Four compact depth-range tables per view. See mesh_2d.py for
// the allocation. 8x8x4 slabs specialize the <=256-view bounded path.
// Larger camera sets retain the generic integration kernel.
struct Camera { float4 a, b, c, intr; };
struct Grid { float3 lo; float pitch; int n; };

namespace {
// Pack one six-plane renderer output directly into its final fusion buffers.
// Both renderers clamp RGB to [0,1]. Match torch.round's ties-to-even rule.
__global__ void packMaps(const float *__restrict__ map, float *__restrict__ depth,
        uchar3 *__restrict__ colors, int pixels, int plane, float alphaMin, float maxDepth) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels) return;
    const float d = map[size_t(plane) * pixels + i];
    depth[i] = map[size_t(4) * pixels + i] >= alphaMin && d > 0.f && d < maxDepth ? d : 0.f;
    colors[i] = make_uchar3(__float2uint_rn(map[i] * 255.f),
                            __float2uint_rn(map[pixels+i] * 255.f),
                            __float2uint_rn(map[2*pixels+i] * 255.f));
}

__device__ float project(float4 r, float3 p) {
    return fmaf(r.x, p.x, fmaf(r.y, p.y, fmaf(r.z, p.z, r.w)));
}

__device__ __forceinline__ void observe(Camera v, float z,
        int px, int py, Grid g, int *occupied) {
    const float x = z*(px - v.intr.z)/v.intr.x - v.a.w;
    const float y = z*(py - v.intr.w)/v.intr.y - v.b.w;
    const float t = z - v.c.w;
    const int m = g.n / 8;
    const int i = __float2int_rd((x*v.a.x + y*v.b.x + t*v.c.x - g.lo.x)/(8*g.pitch));
    const int j = __float2int_rd((x*v.a.y + y*v.b.y + t*v.c.y - g.lo.y)/(8*g.pitch));
    const int k = __float2int_rd((x*v.a.z + y*v.b.z + t*v.c.z - g.lo.z)/(8*g.pitch));
    if ((unsigned)i < m && (unsigned)j < m && (unsigned)k < m) {
        const int id=(k*m+j)*m+i;
#if __CUDA_ARCH__ >= 700
        const unsigned targets = __match_any_sync(__activemask(), id);
        if ((__ffs(targets)-1) != int(threadIdx.x & 31)) return;
#endif
        atomicExch(occupied+id,1);
    }
}

// Dilate occupied blocks so the truncation band and neighboring cells are available.
__global__ void expand(const int *mask, int m, int halo, uint8_t *expanded) {
    const int p = blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= m*m*m) return;
    const int i = p%m, j = p/m%m, k = p/(m*m);
    bool hit = mask[p];
    for (int z=max(k-halo,0); !hit && z<=min(k+halo,m-1); ++z)
        for (int y=max(j-halo,0); !hit && y<=min(j+halo,m-1); ++y)
            for (int x=max(i-halo,0); !hit && x<=min(i+halo,m-1); ++x)
                hit = mask[(z*m+y)*m+x];
    expanded[p] = hit;
}

__device__ int voxel(const int64_t *blocks, int n) {
    const int b = blocks ? int(blocks[blockIdx.x]) : int(blockIdx.x);
    const int t = threadIdx.x, m = n/8;
    return ((b/(m*m)*8+t/64)*n + b/m%m*8+t/8%8)*n + b%m*8+t%8;
}

// Extreme values over this block's voxel centers. Use the same FMA chain
// and nearest-pixel rule as the inner loop, including at the frustum edges.
__device__ float rowBound(float4 row, float3 lo, float3 hi, bool upper) {
    float3 v = {(row.x >= 0.f) == upper ? hi.x : lo.x,
                (row.y >= 0.f) == upper ? hi.y : lo.y,
                (row.z >= 0.f) == upper ? hi.z : lo.z};
    return project(row, v);
}

// Conservative depth bounds over each patch. Include zero (no depth)
// in the minimum so an unobserved pixel can never count as free space.
#ifndef IGS_PATCH
#define IGS_PATCH 32
#endif
constexpr int kPatch = IGS_PATCH;
static_assert(kPatch == 16 || kPatch == 32);
__global__ void depthBounds(const float *depth, int w, int h, int tw, int th, float2 *ranges, const Camera *cams, Grid g, int *occupied) {
    const int tx = blockIdx.x%tw, ty = blockIdx.x/tw, lane = threadIdx.x%32;
    const int x = tx*kPatch + threadIdx.x%kPatch;
    const int yStart = ty*kPatch+threadIdx.x/kPatch;
    float lo = CUDART_INF_F, hi = 0.f;
    if (x < w) {
        for (int y=yStart; y<min(h,(ty+1)*kPatch); y+=256/kPatch) {
            const float z = depth[(size_t(blockIdx.y)*h+y)*w+x];
            lo = fminf(lo, z > 0.f ? z : 0.f);
            hi = fmaxf(hi, z);
            if (z > 0.f) observe(cams[blockIdx.y], z, x, y, g, occupied);
        }
    }
    __shared__ float2 partial[8];
#if __CUDA_ARCH__ >= 800
    // All depths surviving the masks are nonnegative. Their positive float
    // representations (including +infinity) are monotone as unsigned ints.
    lo = __uint_as_float(__reduce_min_sync(0xffffffffu, __float_as_uint(lo)));
    hi = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(hi)));
#else
    #pragma unroll
    for (int s=16; s; s>>=1) {
        lo = fminf(lo, __shfl_down_sync(0xffffffffu, lo, s));
        hi = fmaxf(hi, __shfl_down_sync(0xffffffffu, hi, s));
    }
#endif
    if (!lane) partial[threadIdx.x/32] = make_float2(lo, hi);
    __syncthreads();
    if (!threadIdx.x) {
        #pragma unroll
        for (int i=1; i<8; ++i) {
            lo = fminf(lo, partial[i].x);
            hi = fmaxf(hi, partial[i].y);
        }
        ranges[4*size_t(blockIdx.y)*tw*th+blockIdx.x] = make_float2(lo, hi);
    }
}

// Bound x/z or y/z by accounting for the sign of each interval endpoint.
// Clamp before rounding to keep projections near the eye within int range.
__device__ int2 pixelSpan(float4 row, float3 lo, float3 hi, float izNear, float izFar,
                          float focal, float center, int limit) {
    const float a = rowBound(row, lo, hi, false), b = rowBound(row, lo, hi, true);
    const float left = a*(a < 0.f ? izNear : izFar)*focal + center;
    const float right = b*(b > 0.f ? izNear : izFar)*focal + center;
    return make_int2(__float2int_rn(fminf(float(limit), fmaxf(-1.f, left))),
                     __float2int_rn(fminf(float(limit), fmaxf(-1.f, right))));
}

__device__ __forceinline__ float2 combine(float2 a,float2 b) {
    return {fminf(a.x,b.x),fmaxf(a.y,b.y)};
}
__global__ void buildRangeTable(float2 *ranges, int tw,int th) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int n=tw*th;
    if(i>=n) return;
    float2 *data=ranges+size_t(blockIdx.y)*(4*n);
    // Edge entries whose footprint would cross a row are never queried.
    const float2 a=data[i], b=data[min(i+1,n-1)];
    const float2 c=data[min(i+tw,n-1)], d=data[min(i+tw+1,n-1)];
    data[n+i]=combine(a,b);
    data[n*2+i]=combine(a,c);
    data[n*3+i]=combine(combine(a,b),combine(c,d));
}
enum BlockObservation { Skip, Sample, FreeSpace };

__device__ BlockObservation classifyView(const Camera &cam, float3 lo, float3 hi, int w, int h,
                                         float trunc, const float2 *ranges) {
    const float zFar = rowBound(cam.c, lo, hi, true);
    if (!(zFar > 0.f)) return Skip;
    const float zNear = rowBound(cam.c, lo, hi, false);
    if (zNear < 1.e-5f) return Sample;
    const float izNear = __frcp_rn(zNear), izFar = __frcp_rn(zFar);
    const int2 x = pixelSpan(cam.a, lo, hi, izNear, izFar, cam.intr.x, cam.intr.z, w);
    const int2 y = pixelSpan(cam.b, lo, hi, izNear, izFar, cam.intr.y, cam.intr.w, h);
    if (x.x >= w || x.y < 0 || y.x >= h || y.y < 0) return Skip;
    const bool inside = x.x >= 0 && x.y < w && y.x >= 0 && y.y < h;
    const int u0 = max(0,x.x)/kPatch, u1 = min(w-1,x.y)/kPatch;
    const int v0 = max(0,y.x)/kPatch, v1 = min(h-1,y.y)/kPatch;
    // Bound work per thread. Larger footprints use the exact per-voxel path.
    constexpr int kSpan = 4;
    if (u1-u0 >= kSpan || v1-v0 >= kSpan) return Sample;
    const int tw = (w+kPatch-1)/kPatch;
    float minDepth = CUDART_INF_F, maxDepth = 0.f;
    const int twth = tw*((h+kPatch-1)/kPatch);
    // A footprint spanning 1..4 patches is exactly the union of its
    // four corner rectangles. Each rectangle has extent min(span, 2)
    // per dimension. Overlap is harmless for min/max.
    const int dx=u1>u0,dy=v1>v0;
    const float2 *table=ranges+(dx+dy*2)*twth;
    const int endX=u1-dx,endY=v1-dy;
    #pragma unroll
    for (int k=0;k<4;++k){
        const int x=(k&1)?endX:u0,y=(k&2)?endY:v0;
        const float2 d=table[y*tw+x];
        minDepth=fminf(minDepth,d.x);
        maxDepth=fmaxf(maxDepth,d.y);
    }
    if (maxDepth <= 0.f || maxDepth-zNear < -trunc) return Skip;
    // The ray-length factor is at least one. Every voxel then contributes
    // exactly +1 to the TSDF, and no color. Retain the original addition order.
    return inside && minDepth-zFar >= trunc ? FreeSpace : Sample;
}

__global__ void integrate(const Camera *__restrict__ cams, const float *__restrict__ depth,
        const uchar3 *__restrict__ colors, int views, int w, int h, Grid g, float trunc,
        int minViews, const int64_t *blocks, float *field, uchar4 *rgb, const float2 *ranges) {
    const int n = g.n, p = voxel(blocks,n);
    const float3 point = {g.lo.x+(p%n+.5f)*g.pitch, g.lo.y+(p/n%n+.5f)*g.pitch,
                          g.lo.z+(p/(n*n)+.5f)*g.pitch};
    float s = 0, r = 0, green = 0, b = 0, cw = 0;
    int count = 0;
    const int x0 = (p%n) & ~7, y0 = (p/n%n) & ~7, z0 = (p/(n*n)) & ~7;
    const float3 lo = {g.lo.x+(x0+.5f)*g.pitch, g.lo.y+(y0+.5f)*g.pitch, g.lo.z+(z0+.5f)*g.pitch};
    const float3 hi = {g.lo.x+(x0+7.5f)*g.pitch, g.lo.y+(y0+7.5f)*g.pitch, g.lo.z+(z0+7.5f)*g.pitch};
    // One thread per camera, shared by all 512 voxels. Visit set bits
    // in ascending order so all floating-point reductions keep their order.
    __shared__ unsigned keep[16], freeSpace[16];
    const size_t patches = size_t((w+kPatch-1)/kPatch)*((h+kPatch-1)/kPatch);
    for (int base=0; base<views; base+=512) {
        const int view = base+threadIdx.x;
        BlockObservation observation = Skip;
        if (view < views)
            observation = ranges ? classifyView(cams[view], lo, hi, w, h, trunc, ranges+size_t(4)*view*patches) : Sample;
        const unsigned mask = __ballot_sync(0xffffffffu, observation != Skip);
        const unsigned freeBits = __ballot_sync(0xffffffffu, observation == FreeSpace);
        if (base) __syncthreads();
        if (threadIdx.x%32 == 0) {
            keep[threadIdx.x/32] = mask;
            freeSpace[threadIdx.x/32] = freeBits;
        }
        __syncthreads();
        for (int j=0; j<16 && base+32*j<views; ++j) {
            for (unsigned bits=keep[j]; bits; bits &= bits-1) {
                if ((bits & -bits) & freeSpace[j]) {
                    ++count;
                    s += 1.f;
                    continue;
                }
                const int i = base+32*j+__ffs(bits)-1;
                const Camera c = cams[i];
                const float z = project(c.c, point);
                if (!(z > 0)) continue;
                const float iz = __frcp_rn(z);
                const float x = project(c.a, point)*iz, y = project(c.b, point)*iz;
                const int u = __float2int_rn(x*c.intr.x+c.intr.z);
                const int v = __float2int_rn(y*c.intr.y+c.intr.w);
                if (unsigned(u)>=w || unsigned(v)>=h) continue;
                const size_t q = (size_t(i)*h+v)*w+u;
                const float d = depth[q];
                if (!(d>0) || d-z < -trunc) continue;
                const float sdf = (d-z)*sqrtf(1+x*x+y*y);
                if (sdf < -trunc) continue;
                ++count;
                s += fminf(1.f, sdf/trunc);
                if (sdf < trunc) {
                    const uchar3 a = colors[q];
                    r += a.x; green += a.y; b += a.z; cw += 1.f;
                }
            }
        }
    }
    field[p] = count >= minViews ? s/count : 2.f;
    const float inv = 1.f/fmaxf(cw,1.f);
    rgb[p] = make_uchar4(__float2uint_rn(r*inv), __float2uint_rn(green*inv),
                         __float2uint_rn(b*inv), cw>0);
}

// Exact, stored-grid index arithmetic. 8^3 threads, x fastest; computing
// block coordinates once avoids dividing full linear voxel indices repeatedly.
struct Voxel {
    int x, y, z, p;
};
__device__ __forceinline__ Voxel locate(const int64_t *blocks, int n) {
    const int t = int(threadIdx.x), m = n/8;
    const int b = blocks ? int(blocks[blockIdx.x]) : int(blockIdx.x);
    const int yz = b/m, bz = yz/m;
    const int x = (b - yz*m)*8 + (t&7);
    const int y = (yz - bz*m)*8 + ((t>>3)&7);
    const int z = bz*8 + (t>>6);
    return {x,y,z,(z*n+y)*n+x};
}

struct Observation {
    float dz, x, y;
    unsigned q;
};
constexpr unsigned kOutside = 0xffffffffu;
constexpr unsigned kFree = 0xfffffffeu;

__device__ __forceinline__ Observation projectDepth(
        const Camera *__restrict__ cams, const float *__restrict__ depth,
        int i, bool freeSpace, int w, int h, float3 point) {
    if (freeSpace) return {0.f,0.f,0.f,kFree};
    const Camera c = cams[i];
    const float z = project(c.c,point);
    if (!(z > 0.f)) return {0.f,0.f,0.f,kOutside};
    const float iz = __frcp_rn(z);
    const float x = project(c.a,point)*iz, y = project(c.b,point)*iz;
    const int u = __float2int_rn(x*c.intr.x+c.intr.z);
    const int v = __float2int_rn(y*c.intr.y+c.intr.w);
    if (unsigned(u)>=w || unsigned(v)>=h) return {0.f,0.f,0.f,kOutside};
    const unsigned q = (unsigned(i)*h+v)*w+u;
    const float d = depth[q];
    return {d-z,x,y,d>0.f ? q : kOutside};
}

struct Fusion {
    float sum=0, r=0, g=0, b=0, weight=0;
    int count=0;

    __device__ __forceinline__ void add(Observation a, float trunc,
                                        const uchar3 *__restrict__ colors) {
        if (a.q == kFree) {
            ++count;
            sum += 1.f;
            return;
        }
        if (a.q == kOutside || a.dz < -trunc) return;
        const float sdf = a.dz*sqrtf(1+a.x*a.x+a.y*a.y);
        if (sdf < -trunc) return;
        ++count;
        sum += fminf(1.f,sdf/trunc);
        if (sdf < trunc) {
            const uchar3 c = colors[a.q];
            r += c.x; g += c.y; b += c.z; weight += 1.f;
        }
    }
};

// Each CTA owns one complete, disjoint slab and its eight camera words.
// Each thread checks one camera, then integrates a single voxel.
constexpr int kSlabY = 8;
constexpr int kSlabThreads = 8*kSlabY*4;
constexpr int kSlabsPerBlock = 512/kSlabThreads;
__device__ __forceinline__ Voxel slabVoxel(const int64_t *blocks, int n) {
    const int id = int(blockIdx.x)/kSlabsPerBlock;
    const int slab = int(blockIdx.x)%kSlabsPerBlock;
    const int t = threadIdx.x;
    const int b = blocks ? int(blocks[id]) : id;
    const int m=n/8, yz=b/m, bz=yz/m;
    const int x = (b-yz*m)*8 + (t&7);
    const int y = (yz-bz*m)*8 + (slab%(8/kSlabY))*kSlabY + ((t>>3)%kSlabY);
    const int z = bz*8 + (slab/(8/kSlabY))*4 + (t/(8*kSlabY));
    return {x,y,z,(z*n+y)*n+x};
}

__global__ void integrateSmall(const Camera *__restrict__ cams, const float *__restrict__ depth,
        const uchar3 *__restrict__ colors, int views, int w, int h, Grid grid, float trunc,
        int minViews, const int64_t *__restrict__ blocks, float *__restrict__ field,
        uchar4 *__restrict__ rgb, const float2 *__restrict__ ranges) {
    const Voxel v = slabVoxel(blocks,grid.n);
    const float3 point = {grid.lo.x+(v.x+.5f)*grid.pitch,
                          grid.lo.y+(v.y+.5f)*grid.pitch,
                          grid.lo.z+(v.z+.5f)*grid.pitch};
    const int x0=v.x&~7, y0=v.y&~(kSlabY-1), z0=v.z&~3;
    const float3 lo = {grid.lo.x+(x0+.5f)*grid.pitch, grid.lo.y+(y0+.5f)*grid.pitch,
                       grid.lo.z+(z0+.5f)*grid.pitch};
    const float3 hi = {grid.lo.x+(x0+7.5f)*grid.pitch, grid.lo.y+(y0+(kSlabY-.5f))*grid.pitch,
                       grid.lo.z+(z0+3.5f)*grid.pitch};
    const unsigned patches = ((w+kPatch-1)/kPatch)*((h+kPatch-1)/kPatch);
    __shared__ uint2 masks[8];
    static_assert(kSlabThreads == 256);
    {
        const int view = int(threadIdx.x);
        BlockObservation obs=Skip;
        if (view<views)
            obs=classifyView(cams[view],lo,hi,w,h,trunc,ranges+size_t(4)*view*patches);
        const unsigned keep=__ballot_sync(0xffffffffu,obs!=Skip);
        const unsigned freeSpace=__ballot_sync(0xffffffffu,obs==FreeSpace);
        if (!(threadIdx.x&31)) masks[view>>5]=make_uint2(keep,freeSpace);
    }
    __syncthreads();

    Fusion f;
    for (int j=0; j<(views+31)/32; ++j) {
        const uint2 mask=masks[j];
        unsigned bits=mask.x;
        if (!bits) continue;
        // While the sum equals the count it is an exact small integer.
        // All leading free-space additions are +1 and stay exact (<=256).
        // After a non-integral sum, preserve each individual addition.
        const unsigned sample=bits & ~mask.y;
        const unsigned prefix=(sample & -sample)-1u;
        if (float(f.count)==f.sum) {
            f.count += __popc(bits & prefix);
            f.sum = float(f.count);
            bits &= ~prefix;
        }
        while (bits) {
            const unsigned first = bits & -bits;
            const int i = 32*j+__ffs(bits)-1;
            bits &= bits-1;
            const auto a = projectDepth(cams,depth,i,(first&mask.y)!=0,w,h,point);
            // The second depth address has no dependence on a. Accumulate
            // a and b in that order, even when a is free space or invalid.
            if (bits) {
                const unsigned second = bits & -bits;
                const int k = 32*j+__ffs(bits)-1;
                bits &= bits-1;
                const auto b = projectDepth(cams,depth,k,(second&mask.y)!=0,w,h,point);
                f.add(a,trunc,colors);
                f.add(b,trunc,colors);
                continue;
            }
            f.add(a,trunc,colors);
        }
    }
    field[v.p] = f.count>=minViews ? f.sum/f.count : 2.f;
    const float inv=1.f/fmaxf(f.weight,1.f);
    rgb[v.p] = make_uchar4(__float2uint_rn(f.r*inv),__float2uint_rn(f.g*inv),
                          __float2uint_rn(f.b*inv), f.weight>0);
}

__device__ int offset(int bit, int n) {
    return (bit&1) + ((bit>>1)&1)*n + (bit>>2)*n*n;
}

// One surface-nets vertex per sign-changing cell with eight observed corners.
__device__ __forceinline__ bool isCell(const float *field, int n, const int64_t *blocks,
                         const uint8_t *expanded, Voxel voxelId) {
    const int p=voxelId.p;
    if (expanded) {
        // Each warp gathers the eight possible source blocks before any lane exits.
        // Bit dx+2*dy+4*dz names the block at that offset from the cell's block.
        const int t = threadIdx.x, lane = t & 31, m = n/8;
        const int q = int(blocks[blockIdx.x]) + offset(lane,m);
        const unsigned active = __ballot_sync(0xffffffffu, lane < 8 && q < m*m*m && expanded[q]);
        // Only local coordinate 7 crosses a block boundary on a given axis.
        unsigned need = 0xffu;
        if (t%8 != 7) need &= 0x55u;
        if (t/8%8 != 7) need &= 0x33u;
        if (t/64 != 7) need &= 0x0fu;
        if ((active & need) != need) return false;
    }
    if (voxelId.x==n-1 || voxelId.y==n-1 || voxelId.z==n-1) return false;
    float lo=2.f, hi=-2.f;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        const float v = field[p+offset(i,n)];
        lo = fminf(lo,v);
        hi = fmaxf(hi,v);
    }
    return lo<0.f && hi>=0.f && hi<=1.f;
}


__global__ void classify(const float *field, int n, const int64_t *blocks,
                         const uint8_t *expanded, uint8_t *valid) {
    const auto v = locate(blocks,n);
    const int p = v.p;
    const bool cell = isCell(field,n,blocks,expanded,v);
    const unsigned bits = __ballot_sync(0xffffffffu,cell);
    if ((threadIdx.x & 7) == 0) {
        const uint8_t row = uint8_t(bits >> (threadIdx.x & 31));
        if (row) valid[p >> 3] = row;
    }
}

// One warp owns 32 consecutive 32-bit words, i.e. 1024 grid positions.
// CUDA is little-endian. Prefix sums never exceed 1024^3 (signed int).
__global__ void countCells(const unsigned *valid, int words, int *counts) {
    const int i = int(blockIdx.x)*256+threadIdx.x;
    if (i/32 >= (words+31)/32) return;
    const unsigned bits = i < words ? valid[i] : 0u;
    int sum = __popc(bits);
#if __CUDA_ARCH__ >= 800
    sum = __reduce_add_sync(0xffffffffu, sum);
#else
    #pragma unroll
    for (int s=16; s; s>>=1) sum += __shfl_down_sync(0xffffffffu,sum,s);
#endif
    if (!(i&31)) counts[i/32] = sum;
}

__global__ void writeCells(const unsigned *valid, int words, const int *ends,
                           int64_t *cells) {
    const int i = int(blockIdx.x)*256+threadIdx.x;
    const int group = i/32, lane = i&31;
    if (group >= (words+31)/32) return;
    const int start = group ? ends[group-1] : 0;
    if (start == ends[group]) return;
    unsigned bits = i < words ? valid[i] : 0u;
    const int count = __popc(bits);
    int inclusive = count;
    #pragma unroll
    for (int s=1; s<32; s<<=1) {
        const int prev = __shfl_up_sync(0xffffffffu,inclusive,s);
        if (lane >= s) inclusive += prev;
    }
    // All offsets are assigned in ascending voxel order, matching nonzero.
    int out = start + inclusive - count;
    for (; bits; bits &= bits-1) cells[out++] = i*32 + __ffs(bits)-1;
}

__device__ __forceinline__ bool hasCell(const uint8_t *valid, int p) {
    return (valid[p>>3] >> (p&7)) & 1;
}

__global__ void vertices(const int64_t *cells, int num, const float *field, const uchar4 *rgb,
                         Grid g, int *index, float3 *points, uchar3 *color) {
    const int id = blockDim.x * blockIdx.x + threadIdx.x;
    if (id>=num) return;
    const int p = int(cells[id]), n = g.n;
    index[p] = id;
    float f[8], x=0, y=0, z=0, count=0;
    int r=0, green=0, b=0, weight=0;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        const int q = p+offset(i,n);
        f[i] = field[q];
        const uchar4 c = rgb[q];
        r+=c.x; green+=c.y; b+=c.z; weight+=c.w;
    }
    #pragma unroll
    for (int i=0; i<8; ++i) {
        #pragma unroll
        for (int j=1; j<=4; j*=2) {
            if ((i&j) || ((f[i]<0)==(f[i|j]<0))) continue;
            const float t = f[i]/(f[i]-f[i|j]);
            x += (i&1) + (j==1 ? t : 0.f);
            y += ((i>>1)&1) + (j==2 ? t : 0.f);
            z += (i>>2) + (j==4 ? t : 0.f);
            ++count;
        }
    }
    points[id] = make_float3(g.lo.x+(p%n+.5f+x/count)*g.pitch,
                             g.lo.y+(p/n%n+.5f+y/count)*g.pitch,
                             g.lo.z+(p/(n*n)+.5f+z/count)*g.pitch);
    weight = max(1,weight);
    color[id] = make_uchar3(r/weight, green/weight, b/weight);
}

__global__ void faces(const int64_t *cells, int num, const float *field, const int *index,
                      const uint8_t *valid, int n, int3 *triangles, int *total) {
    const int id = blockDim.x * blockIdx.x + threadIdx.x;
    if (id>=num) return;
    const int p = int(cells[id]), stride[3] = {1,n,n*n}, coord[3]={p%n,p/n%n,p/(n*n)};
    #pragma unroll
    for (int a=0; a<3; ++a) {
        const int b=(a+1)%3, c=(a+2)%3;
        if (!coord[b] || !coord[c] || (field[p]<0)==(field[p+stride[a]]<0)) continue;
        // vertices writes index only for cells selected by the binary valid mask.
        const int u=p-stride[b], v=p-stride[b]-stride[c], w=p-stride[c];
        if (!(hasCell(valid,u) & hasCell(valid,v) & hasCell(valid,w))) continue;
        const int i=index[u], j=index[v], k=index[w];
        const int start = atomicAdd(total,2);
        // The positive side of the TSDF faces free space.
        triangles[start] = make_int3(id,field[p]<0?i:k,j);
        triangles[start+1] = make_int3(id,j,field[p]<0?k:i);
    }
}
}

extern "C" int pack_maps(const float *map, float *depth, uchar3 *colors, int pixels,
        int view, int plane, float alphaMin, float maxDepth, cudaStream_t stream) {
    const size_t base = size_t(view) * pixels;
    packMaps<<<(pixels+255)/256,256,0,stream>>>(map, depth+base, colors+base, pixels, plane, alphaMin, maxDepth);
    return cudaGetLastError();
}

extern "C" int mask_blocks(const Camera *cams, const float *depth, int v, int w, int h,
        Grid grid, int halo, int *mask, uint8_t *expanded, float2 *ranges, cudaStream_t stream) {
    const int tw=(w+kPatch-1)/kPatch, th=(h+kPatch-1)/kPatch;
    depthBounds<<<dim3(tw*th,v),256,0,stream>>>(depth,w,h,tw,th,ranges,cams,grid,mask);
    buildRangeTable<<<dim3((tw*th+255)/256,v),256,0,stream>>>(ranges,tw,th);
    const int m=grid.n/8;
    expand<<<(m*m*m+255)/256,256,0,stream>>>(mask,m,halo,expanded);
    return cudaGetLastError();
}

extern "C" int fuse(const Camera *cams, const float *depth, const uchar3 *rgb,
        int v, int w, int h, Grid grid, float trunc, int minViews, const int64_t *blocks,
        int count, float *field, uchar4 *color, float2 *ranges, cudaStream_t stream) {
    // The last two unsigned indices are reserved as kFree and kOutside.
    if (ranges && v<=256 && size_t(v)*w*h<=kFree) {
        integrateSmall<<<count*kSlabsPerBlock,kSlabThreads,0,stream>>>(
            cams,depth,rgb,v,w,h,grid,trunc,minViews,blocks,field,color,ranges);
    } else {
        integrate<<<count,512,0,stream>>>(cams,depth,rgb,v,w,h,grid,trunc,minViews,blocks,field,color,ranges);
    }
    return cudaGetLastError();
}

extern "C" int mesh_cells(const float *field, int n, const int64_t *blocks, int count,
        const uint8_t *expanded, uint8_t *valid, int *counts, cudaStream_t stream) {
    classify<<<count,512,0,stream>>>(field,n,blocks,expanded,valid);
    const int words = n*n*n/32;
    countCells<<<(words+255)/256,256,0,stream>>>(
        reinterpret_cast<const unsigned *>(valid), words, counts);
    return cudaGetLastError();
}

extern "C" int mesh_verts(const int64_t *cells, int num, const float *field, const uchar4 *rgb,
        Grid grid, const uint8_t *valid, int *index, float3 *points, uchar3 *color, int3 *triangles,
        int *total, cudaStream_t stream) {
    vertices<<<(num+255)/256,256,0,stream>>>(cells,num,field,rgb,grid,index,points,color);
    faces<<<(num+255)/256,256,0,stream>>>(cells,num,field,index,valid,grid.n,triangles,total);
    return cudaGetLastError();
}

namespace {
// PLY records are packed (15 bytes/vertex, 13 bytes/triangle). Emit every
// unaligned word as bytes to avoid relying on alignment at the next record.
__device__ void little32(uint8_t *out, uint32_t x) {
    #pragma unroll
    for (int i=0; i<4; ++i) out[i] = uint8_t(x >> (8*i));
}

__global__ void packPly(const float3 *xyz, const uchar3 *color, int nv, const int3 *tri,
                        int nf, uint8_t *out, int *error) {
    const int id = blockIdx.x*blockDim.x+threadIdx.x;
    if (id < nv) {
        const float3 p = xyz[id];
        if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) atomicExch(error,1);
        const uchar3 c = color[id];
        uint8_t *dst = out+size_t(id)*15;
        little32(dst,__float_as_uint(p.x));
        little32(dst+4,__float_as_uint(p.y));
        little32(dst+8,__float_as_uint(p.z));
        dst[12] = c.x; dst[13] = c.y; dst[14] = c.z;
    } else if (id-nv < nf) {
        const int3 t = tri[id-nv];
        if (unsigned(t.x)>=nv || unsigned(t.y)>=nv || unsigned(t.z)>=nv ||
            t.x==t.y || t.x==t.z || t.y==t.z) atomicExch(error,1);
        uint8_t *dst = out+size_t(nv)*15+size_t(id-nv)*13;
        dst[0] = 3;
        little32(dst+1,t.x);
        little32(dst+5,t.y);
        little32(dst+9,t.z);
    }
}
}

extern "C" int pack_ply(const float3 *xyz, const uchar3 *color, int nv, const int3 *tri,
                         int nf, uint8_t *out, int *error, cudaStream_t stream) {
    packPly<<<(nv+nf+255)/256,256,0,stream>>>(xyz,color,nv,tri,nf,out,error);
    return cudaGetLastError();
}

extern "C" int emit_cells(const uint8_t *valid, int n, const int *ends,
                          int64_t *cells, cudaStream_t stream) {
    const int words = n*n*n/32;
    writeCells<<<(words+255)/256,256,0,stream>>>(
        reinterpret_cast<const unsigned *>(valid), words, ends, cells);
    return cudaGetLastError();
}

// SelfFence needs only one order statistic per view. For finite, nonnegative
// angles, unsigned float bits have the same ordering as the angle itself.
namespace {
constexpr int tiles = 32;
__global__ void angleBins(const float* angles, const bool* valid, int pixels,
                          const unsigned* prefix, int shift, int* bins) {
    __shared__ int counts[256];
    int lane = threadIdx.x, view = blockIdx.y;
    counts[lane] = 0;
    __syncthreads();
    unsigned mask = shift == 24 ? 0u : ~0u << (shift + 8);
    unsigned target = shift == 24 ? 0u : prefix[view];
    for (int i = blockIdx.x * 256 + lane; i < pixels; i += tiles * 256) {
        size_t idx = size_t(view) * pixels + i;
        unsigned key = __float_as_uint(angles[idx]);
        if (valid[idx] && (key & mask) == target)
            atomicAdd(&counts[(key >> shift) & 255], 1);
    }
    __syncthreads();
    bins[(view * tiles + blockIdx.x) * 256 + lane] = counts[lane];
}

__global__ void selectBin(const int* bins, int* ranks, unsigned* prefix, int shift) {
    int view = blockIdx.x, lane = threadIdx.x;
    __shared__ int sums[256], rank;
    __shared__ unsigned previous;
    int count = 0;
    for (int i = 0; i < tiles; ++i)
        count += bins[(view * tiles + i) * 256 + lane];
    if (!lane) {
        rank = ranks[view];
        previous = shift == 24 ? 0u : prefix[view];
    }
    sums[lane] = count;
    __syncthreads();
    for (int delta = 1; delta < 256; delta *= 2) {
        int add = lane >= delta ? sums[lane - delta] : 0;
        __syncthreads();
        sums[lane] += add;
        __syncthreads();
    }
    int below = sums[lane] - count;
    if (below <= rank && rank < sums[lane]) {
        ranks[view] = rank - below;
        prefix[view] = previous | (unsigned(lane) << shift);
    } else if (!lane && !sums[255]) {
        prefix[view] = 0; // empty view: threshold is overridden by caller
    }
}
}

extern "C" int angle_median(const float* angles, const bool* valid, int views, int pixels,
                            int* ranks, unsigned* prefix, int* bins, cudaStream_t stream) {
    for (int shift = 24; shift >= 0; shift -= 8) {
        angleBins<<<dim3(tiles, views), 256, 0, stream>>>(angles, valid, pixels, prefix, shift, bins);
        selectBin<<<views, 256, 0, stream>>>(bins, ranks, prefix, shift);
    }
    return cudaGetLastError();
}
