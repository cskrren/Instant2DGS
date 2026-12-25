"""Time an external 2DGS training loop without changing the reference checkout."""
import json
from pathlib import Path
import sys
from time import perf_counter


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: time_reference.py /path/to/2dgs/train.py [train options]")
    script = Path(sys.argv[1]).resolve(strict=True)
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path.insert(0, str(script.parent))
    import torch
    from scene import Scene

    def clock():
        torch.cuda.synchronize()
        return perf_counter()

    start = None

    def start_clock():
        nonlocal start
        start = clock()

    save = Scene.save

    def timed_save(scene, iteration):
        nonlocal start
        stop = clock()
        record = dict(iteration=iteration, seconds=stop - start,
                      gaussians=len(scene.gaussians.get_xyz))
        print("Training loop", record, flush=True)
        with (Path(scene.model_path) / "algorithm.jsonl").open("a") as stream:
            print(json.dumps(record), file=stream)
        save(scene, iteration)
        start += clock() - stop

    # The pinned training entry point has a single iteration loop.
    source = script.read_text()
    marker = "    for iteration in range("
    if source.count(marker) != 1:
        raise RuntimeError("Unknown training loop. Use the 2DGS revision in benchmarks/README.md.")
    source = source.replace(marker, "    start_clock()\n" + marker)
    Scene.save = timed_save
    exec(compile(source, str(script), "exec"),
         dict(__file__=str(script), __name__="__main__", start_clock=start_clock))


if __name__ == "__main__":
    main()
