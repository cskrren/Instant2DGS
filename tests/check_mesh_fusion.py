"""GPU plane regression and binary PLY checks, optionally compare real meshes with SciPy."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def read_mesh(path):
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line or len(header) > 100:
                raise ValueError("Malformed PLY header")
            header.append(line.decode().strip())
            if header[-1] == "end_header":
                break
        assert header[:2] == ["ply", "format binary_little_endian 1.0"]
        nv = int(next(s for s in header if s.startswith("element vertex ")).split()[-1])
        nf = int(next(s for s in header if s.startswith("element face ")).split()[-1])
        precision = "<f8" if "property double x" in header else "<f4"
        vert = np.fromfile(f, dtype=[("p", precision, 3), ("c", "u1", 3)], count=nv)
        tri = np.fromfile(f, dtype=[("n", "u1"), ("idx", "<i4", 3)], count=nf)
        assert len(vert) == nv and len(tri) == nf and not f.read(1)
    p, c, t = vert["p"].copy(), vert["c"].copy(), tri["idx"].copy()
    assert nv and nf and np.isfinite(p).all() and (tri["n"] == 3).all()
    assert t.min() >= 0 and t.max() < nv and (t != np.roll(t, 1, axis=1)).all()
    return p, c, t


def canonical(t):
    return t[np.lexsort(t.T)]


def compare(candidate, baseline, exact=False):
    p, c, t = read_mesh(candidate)
    other, other_c, other_t = read_mesh(baseline)
    voxel = json.loads(Path(candidate).with_suffix(".json").read_text())["runs"][0]["voxel_size"]
    result = dict(candidate=Path(candidate).stem, baseline=Path(baseline).stem, vertices=len(p),
                  triangles=len(t), baseline_vertices=len(other), baseline_triangles=len(other_t))
    if exact:
        assert np.array_equal(p, other) and np.array_equal(c, other_c)
        assert np.array_equal(canonical(t), canonical(other_t))
        result["identical_except_triangle_order"] = True
    else:
        from scipy.spatial import cKDTree

        def metrics(x, y):
            dist = cKDTree(y).query(x, workers=8)[0]/voxel
            return dict(mean_voxels=float(dist.mean()), median_voxels=float(np.median(dist)),
                        p95_voxels=float(np.quantile(dist, .95)), within_2=float((dist <= 2).mean()))
        result.update(forward=metrics(p, other), reverse=metrics(other, p))
    print(json.dumps(result))


def fast_paths():
    """Check rounding, culling past the first view mask, and partial PLY chunks."""
    import tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from mesh_2d import fuse_gpu, load_cuda, render_maps, write_ply

    lib = load_cuda()
    pose = np.eye(4, dtype=np.float32)
    cam = dict(W=32, H=32, fx=40., fy=40., world_to_camera=pose)
    image = torch.rand((6, 32, 32), device="cuda")
    image[0, 0, :4] = torch.tensor([.5, 1.5, 12.5, 255.], device="cuda") / 255.
    image[3:6, 1, :4] = torch.tensor([float("nan"), 0., .5, 1.], device="cuda")

    def render(i, *, out):
        return out.copy_(image if not i else image.flip(2))

    for mode in ("expected", "median"):
        args = (render, [cam, cam], mode, .5, 1.)
        a, b = render_maps(*args)
        x, y = render_maps(*args, lib=lib)
        assert torch.equal(a, x) and torch.equal(b, y)

    away = pose.copy()
    away[0, 3] = 100.
    cameras = [cam] + [dict(cam, world_to_camera=away)] * 511 + [cam]
    depth = torch.full((len(cameras), 32, 32), 2., device="cuda")
    rgb = torch.zeros((*depth.shape, 3), dtype=torch.uint8, device="cuda")
    rgb[0].fill_(80)
    rgb[-1].fill_(120)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/"check.ply"
        fuse_gpu(lib, cameras, depth, rgb, [0., 0., 2.], 1., 16, 8., 2, path)
        xyz, colors, _ = read_mesh(path)
        assert len(xyz) == 15**2 and (colors == 100).all()
        # A non-aligned last chunk must not repeat the end of an earlier one.
        nv, nf = 230001, 400002
        packed = torch.randint(256, (nv*15+nf*13,), device="cuda", dtype=torch.uint8)
        write_ply(path, packed, nv, nf)
        assert path.read_bytes().split(b"end_header\n", 1)[1] == packed.cpu().numpy().tobytes()
    print("Map packing, 513-view culling and streamed PLY passed")


def depth_culling(patch):
    """Compare every voxel to unculled projection, including cropped patches."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from mesh_2d import Grid, camera_tensor, launch, load_cuda

    rng = np.random.default_rng(83)
    lib = load_cuda(patch)
    for views, h, w, n in [(3, 19, 27, 24), (37, 131, 199, 48), (515, 33, 68, 16)]:
        cameras = []
        for i in range(views):
            pose = np.eye(4, dtype=np.float32)
            if i > 0:
                pose[:3,:3] = np.linalg.qr(rng.normal(size=(3,3)))[0]
                pose[:3,3] = rng.uniform([-.8,-.8,-.3], [.8,.8,3.])
            cameras.append(dict(W=w, H=h, fx=w, fy=h, world_to_camera=pose))
        cams = camera_tensor(cameras)
        depth = torch.as_tensor(rng.choice([0., .25, .75, 1., 1.5, 3.], (views, h, w)),
                                device="cuda", dtype=torch.float32)
        depth[::3].fill_(3.)
        depth[1::5].fill_(.125)
        depth[2::5].zero_()
        rgb = torch.randint(256, (*depth.shape, 3), dtype=torch.uint8, device="cuda")
        grid = Grid(-.5, -.5, -.5, 1./n, n)
        ranges = torch.empty((4*views, (h+patch-1)//patch, (w+patch-1)//patch, 2), device="cuda")
        mask = torch.zeros((n//8)**3, dtype=torch.int32, device="cuda")
        expanded = torch.empty_like(mask, dtype=torch.uint8)
        # Construct the table but process the full grid in both runs. This
        # isolates the patch test, independent of sparse block selection.
        launch(lib.mask_blocks, cams, depth, views, w, h, grid, 1, mask, expanded, ranges)
        out = []
        for table in (None, ranges):
            field = torch.empty(n**3, device="cuda", dtype=torch.float32)
            color = torch.empty_like(field, dtype=torch.int32)
            launch(lib.fuse, cams, depth, rgb, views, w, h, grid, .125, 1,
                   None, (n//8)**3, field, color, table)
            out.append((field, color))
        assert all(torch.equal(a, b) for a, b in zip(*out)), (views, h, w)
    print(f"Depth-range culling ({patch}px) matches unculled TSDF and colors")


def plane():
    import tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from mesh_2d import fuse_gpu, load_cuda

    lib = load_cuda()
    h, w, n = 128, 192, 64
    cameras = []
    for x in [-.1, .1]:
        pose = np.eye(4, dtype=np.float32)
        pose[0, 3] = -x
        cameras.append(dict(W=w, H=h, fx=190., fy=190., world_to_camera=pose))
    depth = torch.full((2, h, w), 2., device="cuda")
    rgb = torch.tensor([234, 17, 91], device="cuda", dtype=torch.uint8).expand(2, h, w, 3).contiguous()
    with tempfile.TemporaryDirectory() as d:
        for dense in (False, True):
            path = Path(d) / f"test-{dense}.ply"
            out = fuse_gpu(lib, cameras, depth, rgb, [0., 0., 2.], 1., n, 5., 2, path, dense)
            assert out["vertices"] == (n-1)**2 and out["faces"] == 2*(n-2)**2
            assert out["total_s"] >= out["integrate_s"] + out["extract_s"]
            assert "pack_s" in out
            timed = fuse_gpu(lib, cameras, depth, rgb, [0., 0., 2.], 1., n, 5., 2, None, dense)
            assert "pack_s" not in timed and "output" not in timed
            assert all(out[key] == timed[key] for key in ("vertices", "faces"))
            p, c, t = read_mesh(path)
            assert abs(p[:, 2] - 2).max() < 1.e-5
            assert (c == [234, 17, 91]).all()
            normal = np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]])
            assert (normal[:, 2] < 0).all()
            depth[1].zero_()
            try:
                fuse_gpu(lib, cameras, depth, rgb, [0., 0., 2.], 1., n, 5., 2, path, dense)
            except ValueError as e:
                assert "occupied cells" in str(e)
            else:
                raise AssertionError("min_views ignored")
            depth[1].fill_(2.)
    print("Two-camera plane: depth, RGB, winding, support threshold and PLY passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", nargs=2, metavar=("CANDIDATE", "BASELINE"))
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare, exact=args.exact)
    else:
        plane()
        fast_paths()
        depth_culling(16)
        depth_culling(32)
