"""Compare native mesh writes against rendering six planes and calling pack_maps."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mesh_2d import launch, load_cuda, render_maps
from mesh_views import native_views


def check_invalid(render, camera, depth, colors):
    h, w = depth.shape
    cases = [
        ("depth shape", depth.view(h, w, 1), colors),
        ("RGB shape", depth, colors.view(3, h, w)),
        ("depth dtype", depth.double(), colors),
        ("RGB dtype", depth, colors.short()),
        ("depth strides", depth.new_empty((h, w, 2))[..., 0], colors),
        ("RGB strides", depth, colors.new_empty((h, w, 4))[..., :3]),
        ("overlapping outputs", depth, depth.view(torch.uint8).flatten()[:h*w*3].view(h, w, 3)),
    ]
    for name, d, c in cases:
        try:
            render(camera, d, c, 0., 1.)
        except (ValueError, TypeError, RuntimeError):
            continue
        raise AssertionError(f"render_mesh accepted invalid {name}")


def check_queue(model_path, iteration):
    """Exercise stream scheduling, ring wraparound and bounded overflow recovery."""
    import _instantgs

    run, cameras = native_views(model_path, iteration, 12, lanes=3)
    h, w = cameras[0]["H"], cameras[0]["W"]
    if not all((c["H"], c["W"]) == (h, w) for c in cameras):
        return
    expected = torch.empty((len(cameras), h, w), device="cuda", dtype=torch.float32)
    rgb = torch.empty((*expected.shape, 3), device="cuda", dtype=torch.uint8)
    for camera, d, c in zip(run.views, expected.unbind(), rgb.unbind(), strict=True):
        run.state.render_mesh(camera, d, c, 0., 1.e6)
    depth, colors = torch.empty_like(expected), torch.empty_like(rgb)

    def compare():
        depth.fill_(-1.)
        torch.bitwise_not(rgb, out=colors)
        run.render_mesh(depth, colors, 0., 1.e6)
        assert torch.equal(depth.view(torch.int32), expected.view(torch.int32))
        assert torch.equal(colors, rgb)

    for _ in range(6):
        compare()

    consume = _instantgs.mesh_overflowed
    calls = 0

    def replay_first(ticket):
        nonlocal calls
        calls += 1
        return consume(ticket) or calls == 1

    retries = run.retries
    with patch.object(_instantgs, "mesh_overflowed", replay_first):
        compare()
    assert calls and run.retries > retries

    def persistent_overflow(ticket):
        consume(ticket)
        return True

    with patch.object(_instantgs, "mesh_overflowed", persistent_overflow):
        try:
            compare()
        except RuntimeError as error:
            if "capacity exceeded" not in str(error):
                raise
        else:
            raise AssertionError("Failed to report repeated overflows")
    torch.cuda.synchronize()
    print("Queued median output and bounded overflow recovery passed")


@torch.no_grad()
def check(model_path, iteration):
    lib = load_cuda()
    run, cameras = native_views(model_path, iteration, 3)
    assert len(cameras) >= 2, "Use a checkpoint with at least two training views"
    images = [run(i) for i in range(len(cameras))]
    thresholds = []
    outputs = {}
    for image in images:
        _, h, w = image.shape
        assert torch.isfinite(image).all()
        max_z, max_alpha = image[5].max().item(), image[4].max().item()
        assert max_z > 0 and 0 < max_alpha <= 1
        # Test inclusive alpha and exclusive depth boundaries at actual pixel values.
        thresholds.append([(0., 2*max_z), (max_alpha, 2*max_z), (0., max_z), (0., 2*max_z)])
        if (h, w) not in outputs:
            outputs[h, w] = (image.new_empty((2, h, w)), image.new_empty((2, h, w, 3), dtype=torch.uint8))

    primary = torch.cuda.current_stream()
    alternate = torch.cuda.Stream()
    previous = primary
    for step, stream in enumerate((primary, alternate, alternate, primary)):
        if stream != previous:
            stream.wait_stream(previous)
        with torch.cuda.stream(stream):
            for i, image in enumerate(images):
                _, h, w = image.shape
                # Reuse both storage slots across cameras and graph replays.
                slot = (i + step) % 2
                depths, rgb = outputs[h, w]
                d, c = depths[slot], rgb[slot]
                expected_d, expected_c = torch.empty_like(d), torch.empty_like(c)
                alpha_min, max_depth = thresholds[i][step]
                launch(lib.pack_maps, image, expected_d, expected_c, h*w, 0, 5, alpha_min, max_depth)
                # Missing stores (including masked depths or background RGB) must fail.
                depths.fill_(float("nan"))
                rgb.fill_(17)
                torch.bitwise_not(expected_c, out=c)
                run.state.render_mesh(run.views[i], d, c, alpha_min, max_depth)
                torch.testing.assert_close(d, expected_d, rtol=0, atol=0)
                torch.testing.assert_close(c, expected_c, rtol=0, atol=0)
                assert depths[1-slot].isnan().all() and (rgb[1-slot] == 17).all()
        previous = stream

    h, w = images[0].shape[-2:]
    depths, rgb = outputs[h, w]
    check_invalid(run.state.render_mesh, run.views[0], depths[0], rgb[0])
    if all((c["H"], c["W"]) == (h, w) for c in cameras):
        def six_planes(i, *, out):
            return run(i, out=out)

        for mode in ("median", "expected", "median"):
            args = (cameras, mode, 0.25, thresholds[0][0][1])
            baseline = render_maps(six_planes, *args, lib=lib)
            # A sentinel without pack_maps ensures native median takes the fast path.
            actual = render_maps(run, *args, lib=object() if mode == "median" else lib)
            torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    torch.cuda.synchronize()
    print(f"Direct mesh output matched pack_maps exactly for {len(cameras)} views, 4 passes and 2 streams")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=-1)
    args = parser.parse_args()
    check(args.model, args.iteration)
    with torch.no_grad():
        check_queue(args.model, args.iteration)
