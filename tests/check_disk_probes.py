"""Compile probe helpers on CPU and compare with the former 3x3x3 disk layout."""

import os
from pathlib import Path
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parents[1] / "instantgs/training/densification"


def part(name, start, end):
    text = (SOURCE / name).read_text()
    left = text.index(start)
    return text[left:text.index(end, left)]


PRELUDE = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#define __device__
#define __forceinline__ inline
#define __align__(n) alignas(n)
constexpr int kMaxBatchViews = 8;
float rcpApprox(float x) { return 1.f / x; }

// Emulate XOR shuffles by replaying each lane. One more shuffle is valid
// after each replay because it can then read its peer's previous state.
int lane, floatStep, bitStep;
float sums[6][8];
unsigned masks[3][8];
float __shfl_xor_sync(unsigned, float x, int offset, int lanes) {
    assert(lanes == 8 && floatStep < 6);
    sums[floatStep][lane] = x;
    return sums[floatStep++][lane ^ offset];
}
unsigned __shfl_xor_sync(unsigned, unsigned x, int offset, int lanes) {
    assert(lanes == 8 && bitStep < 3);
    masks[bitStep][lane] = x;
    return masks[bitStep++][lane ^ offset];
}
"""

TEST = r"""
static_assert(kProbeCells == 9 && kSplitParentLanes == 8);
static_assert(kProbeCells * (sizeof(ProbeCount) + sizeof(float)) == 72);

void checkScatter() {
    // Use a middle slot so the old 27-cell stride or an extra write is visible.
    ProbeCount counts[3*kProbeCells] = {};
    float losses[3*kProbeCells] = {};
    constexpr int passes = (kProbeCells + kGroup - 1) / kGroup;
    for (int l = 0; l < kGroup; ++l) {
        unsigned packed = 0;
        float values[passes] = {};
        for (int k = 0; k < passes; ++k) {
            int id = l + kGroup * k;
            if (id >= kProbeCells) continue;
            assert(probeCellX(id) == id / 3 && probeCellY(id) == id % 3);
            packed |= 4u << (4*k);
            packed |= (id % 4u) << (16 + 4*k);
            values[k] = id + .25f;
        }
        updateProbeStats(1, l, packed, values, counts, losses);
        updateProbeStats(1, l, packed, values, counts, losses);
    }
    for (int i = 0; i < 3*kProbeCells; ++i) {
        int id = i % kProbeCells;
        bool used = i / kProbeCells == 1;
        assert(counts[i].seen == (used ? 8 : 0));
        assert(counts[i].high == (used ? 2*(id % 4) : 0));
        assert(losses[i] == (used ? id + .25f : 0.f));
    }
}

unsigned oldMask(const ProbeCount* counts, const float* loss, float threshold) {
    // Count every original normal-axis copy, in the original lane order.
    float sum[8] = {}, seen = 0.f;
    for (int old = 0; old < 27; ++old) {
        int i = old / 3;
        if (!counts[i].seen) continue;
        sum[old % 8] += loss[i] * rcpApprox(counts[i].seen);
        ++seen;
    }
    for (int step = 4; step; step /= 2)
        for (int i = 0; i < step; ++i) sum[i] += sum[i + step];
    float mean = sum[0] * rcpApprox(std::max(1.f, seen));
    unsigned keep = 0;
    for (int i = 0; i < 9; ++i) {
        if (!counts[i].seen) continue;
        float inv = rcpApprox(counts[i].seen);
        float rel = mean > 1.e-12f ? loss[i] * inv * rcpApprox(mean) : 1.f;
        if (counts[i].high * inv > .6f && rel >= threshold) keep |= 1u << i;
    }
    return keep;
}

void checkThresholds() {
    std::mt19937 rng(903);
    for (int t = 0; t < 5000; ++t) {
        ProbeCount counts[9] = {};
        float loss[9] = {};
        for (int i = 0; i < 9; ++i) {
            counts[i].seen = t == 0 ? 0 : rng() % 32;
            counts[i].high = rng() % (counts[i].seen + 1);
            loss[i] = t % 7 == 0 ? 0.f : t % 3 == 0 ? float(counts[i].seen) : rng() * 1.e-8f;
        }
        float threshold = t % 3 == 0 ? 1.f : .7f;
        unsigned expected = oldMask(counts, loss, threshold);
        for (int replay = 0; replay < 10; ++replay)
            for (lane = 0; lane < 8; ++lane) {
                floatStep = bitStep = 0;
                auto actual = probeKeepBits<8>(counts, loss, lane, 255, .6f, threshold, 1.e-12f);
                if (replay == 9) assert(actual == expected);
            }
    }
}

int region(int child, int n) {
    return child < n / 2 ? 0 : child >= (n+1)/2 ? 2 : 1;
}

int main() {
    checkScatter();
    checkThresholds();
    int cases = 0;
    for (unsigned mask = 0; mask < 512; ++mask)
        for (int nx = 1; nx <= 16; ++nx)
            for (int ny = 1; ny <= 16; ++ny) {
                int rank = 0;
                for (int ix = 0; ix < nx; ++ix) for (int iy = 0; iy < ny; ++iy) {
                    int cell = region(ix, nx) * 3 + region(iy, ny);
                    if ((mask >> cell) & 1u)
                        assert(keptCellFlat(mask, nx, ny, rank++) == ix * ny + iy);
                }
                assert(keptChildCount(mask, nx, ny) == rank);
                ++cases;
            }
    std::printf("9 probes, 72 bytes per slot, 5000 threshold tests and %d child grids passed\n", cases);
}
"""


def main():
    code = "\n".join([
        PRELUDE,
        part("statistics_kernels.h", "struct __align__(4) ProbeCount", "template <typename Integer>"),
        part("statistics_kernels.cu", "constexpr int kGroup", "constexpr int kRotationFloats"),
        part("statistics_kernels.cu", "template <int PIDS>", "template <int B, int COLS>"),
        part("densification_kernels.h", "constexpr int kSplitParentLanes", "static_assert(32 % kSplitParentLanes"),
        part("densification_kernels.cu", "template <typename Count>", "template <bool FULL_GRID>"),
        part("densification_kernels.cu", "__device__ __forceinline__ int keptCellFlat",
             "__device__ __forceinline__ float3 offsetSplitCentre"),
        TEST,
    ])
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / "disk_probes"
        subprocess.run([os.environ.get("CXX", "c++"), "-O2", "-ffp-contract=off", "-std=c++17",
                        "-x", "c++", "-", "-o", str(exe)], input=code, text=True, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
