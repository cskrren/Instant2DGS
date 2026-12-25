"""Sample GPU kernels from an actual live sprint graph. Run separately from benchmarks."""
import collections
import gzip
import json
import tempfile
from pathlib import Path
import torch


def trace_step(graph, out, steps, params, original, state):
    count = min(steps, 128)
    with torch.no_grad():
        for x, value in zip(params, original):
            x.copy_(value)
        for x in state:
            x.zero_()
        for _ in range((steps-count)//2):
            graph.replay()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                              torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(count):
                graph.replay()
            torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/'gpu.json'
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_bytes())['traceEvents']
    kernels = sorted((e for e in events if e.get('cat') in ('kernel','gpu_memset','gpu_memcpy')
                      and e.get('dur',0)>0),key=lambda e:e['ts'])
    if not kernels:
        raise RuntimeError('No CUDA activity recorded')
    names, rows = {}, []
    cost = collections.Counter()
    t0 = kernels[0]['ts']
    for e in kernels:
        i = names.setdefault(e['name'],len(names))
        rows.append([round(e['ts']-t0,3),e['dur'],i,e['tid']])
        cost[i] += e['dur']
    with gzip.open(out/'trace.json.gz','wt') as f:
        json.dump(dict(begin=(steps-count)//2,steps=count,device=torch.cuda.get_device_name(),
                       units='us',names=list(names),events=rows),f)
    for i,total in cost.most_common(24):
        print('kernel-us',round(total/count,3),list(names)[i][:128],flush=True)
