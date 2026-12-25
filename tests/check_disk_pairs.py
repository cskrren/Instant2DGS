"""Estimate tile-pair counts on a real compact disk PLY using the CPU math harness.

Example: python tests/check_disk_pairs.py -m eval/bicycle --test-views 0 12
Without --test-views, process the entire test split. Counts are for the saved
checkpoint at render resolution. GPU fast math and parallel scheduling can
differ slightly. This is a binning diagnostic, not a training benchmark.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from check_disk_projection import host_code

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.system_utils import point_cloud_path, search_for_max_iteration


RUN = r"""
#include <fstream>
#include <iostream>

#pragma pack(push,1)
struct CompactDisk {
    float3 xyz;
    float dc[3];
    signed char sh[45];
    float opacity, sx, sy;
    vec4 q;
};
#pragma pack(pop)
static_assert(sizeof(CompactDisk)==97);

int main(int argc, char** argv) {
    if(argc!=4) return 1;
    ifstream in(argv[1],ios::binary);
    in.seekg(stoll(argv[2]));
    vector<CompactDisk> disks(stoull(argv[3]));
    if(!in.read((char*)disks.data(), disks.size()*sizeof(CompactDisk))) return 2;
    int i,W,H;
    float tx,ty,V[16],compact;
    cout << "test,active,full_before,full_offscreen,full_over_1000_tiles,full_after,compact_before,compact_after" << endl;
    while(cin>>i>>W>>H>>tx>>ty>>compact) {
        for(auto& x:V) cin>>x;
        const dim3 grid={unsigned(W+15)/16,unsigned(H+7)/8,1};
        const float2 last={float(W-1),float(H-1)};
        ViewIntrinsics intr=viewIntrinsics(W,H,tx,ty);
        uint64_t active=0,before=0,offscreen=0,large=0,after=0,smallBefore=0,smallAfter=0;
        for(const auto& d:disks) {
            const float3 p=transformPoint4x3(d.xyz,V);
            if(!(p.z>kNearPlane))continue;
            const float iz=1/p.z;
            const auto proj=projectDisk(p,iz,intr,vec3(expf(d.sx),expf(d.sy),0),
                                        quatToRotation(activateRotation(d.q)),V);
            Mean2DConicOpacity g{};
            g.xy={fmaf(intr.focal_x*p.x,iz,.5f*last.x),fmaf(intr.focal_y*p.y,iz,.5f*last.y)};
            g.M=proj.M; g.w=proj.w; g.z=p.z;
            float alpha=1/(1+expf(-d.opacity));
            if(alpha<.003f)continue;
            // Round the normalized positive opacity to the FP16 significand.
            int exp2=0;
            const float mantissa=frexpf(alpha,&exp2);
            g.conic_c_opacity.y=ldexpf(nearbyintf(mantissa*2048.f),exp2-11);
            if(g.conic_c_opacity.y*1.01f*kInverseMinAlpha<1)continue;
            const float4 conic=diskTileConic(g);
            auto count=[&](float box) {
                const auto walk=prepareTileWalk(g.xy,conic,grid,box,last);
                return walk.valid?processTiles<Count>(walk,conic,g.xy,grid,PairKeyEmit{}):0u;
            };
            const unsigned n=count(1.f);
            if(!n) continue;
            active++;
            before+=n;
            if(g.xy.x<0||g.xy.y<0||g.xy.x>last.x||g.xy.y>last.y) offscreen+=n;
            if(n>1000)large+=n;
            const unsigned nCompact=count(compact);
            smallBefore+=nCompact;
            if(diskOutsideFrame(g,last))continue;
            after+=n;
            smallAfter+=nCompact;
        }
        cout<<i<<","<<active<<","<<before<<","<<offscreen<<","<<large<<","<<after<<","
            <<smallBefore<<","<<smallAfter<<endl;
    }
}
"""


def packed_header(ply):
    with ply.open("rb") as f:
        lines = []
        while True:
            line = f.readline()
            if not line or f.tell() > 65536:
                raise ValueError(f"Invalid PLY header in {ply}")
            if line.strip() == b"end_header":
                break
            lines.append(line.decode("ascii").strip())
        start = next(i for i, line in enumerate(lines) if line.startswith("element vertex "))
        names = ["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)]
        expected = [f"property float {name}" for name in names]
        expected += [f"property char f_rest_{i}" for i in range(45)]
        expected += [f"property float {name}" for name in
                     ["opacity", "scale_0", "scale_1", "rot_0", "rot_1", "rot_2", "rot_3"]]
        if "format binary_little_endian 1.0" not in lines or lines[start+1:start+1+len(expected)] != expected:
            raise ValueError("Only the compact InstantGS-2D binary PLY format is supported")
        return f.tell(), int(lines[start].split()[-1])


def camera_line(i, camera, size, compact):
    # cameras.json stores the camera-to-world rotation and camera position.
    c, r = camera["position"], camera["rotation"]
    t = [-sum(c[k] * r[k][j] for k in range(3)) for j in range(3)]
    view = [x for row in r for x in (*row, 0.)] + t + [1.]
    tx = camera["width"] / (2 * camera["fx"])
    ty = camera["height"] / (2 * camera["fy"])
    return " ".join(map(str, [i, *size, tx, ty, compact, *view]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", type=Path, required=True)
    parser.add_argument("--test-views", type=int, nargs="+")
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--compact-box-mult", type=float, default=.25)
    args = parser.parse_args()
    root = args.model
    config = json.loads((root / "config.json").read_text())
    if not config.get("eval"):
        parser.error("the input checkpoint must use the held-out split")
    it = search_for_max_iteration(root)
    ply = Path(point_cloud_path(root, it))
    offset, count = packed_header(ply)
    cameras = json.loads((root / "cameras.json").read_text())
    views = range((len(cameras) + 7) // 8)
    if any(i not in views for i in (args.test_views or [])):
        parser.error(f"test indices must be in [0, {len(views)-1}]")
    size = args.size
    if size is None:
        png = root / "test" / f"ours_{it}" / "gt" / "00000.png"
        if not png.is_file():
            parser.error("no test PNG found, provide --size WIDTH HEIGHT")
        with png.open("rb") as f:
            size = struct.unpack(">II", f.read(24)[16:])
    rows = [camera_line(i, cameras[i], size, args.compact_box_mult) for i in (args.test_views or views)]
    print(f"{count} disks, render size {size[0]}x{size[1]}, compact multiplier {args.compact_box_mult}",
          file=sys.stderr)
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / "disk_pairs"
        subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-x", "c++", "-", "-o", str(exe)],
                       input=host_code() + RUN, text=True, check=True)
        subprocess.run([str(exe), str(ply), str(offset), str(count)], input="\n".join(rows), text=True, check=True)


if __name__ == "__main__":
    main()
