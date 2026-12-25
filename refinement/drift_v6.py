"""Optional diagnostic for the 800-step Sprint schedule under ./sprint.

Run as GG_DRIFT=1 ./sprint scan24 NEW_TAG. The instrumented function exists
only in this process. Optional GG_PROBE_MESH=1 exports two meshes for DTU.
GG_ORDERED_RASTER=1 selects the ORDERED=1 single-stream extensions. Times in subdirectories include
instrumentation and must not be used in performance comparisons.
Set GG_ORDERED_NORMAL=1 after ORDERED=1 bash refinement/build.sh to isolate the
four-neighbor normal-loss accumulation from rasterizer backward drift.
"""
import ctypes as ct
import csv
import hashlib
import inspect
import json
import os
import random
import re
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch

from live_joint import ThreadPoolExecutor, fit, geometry, root, mesh
from pipeline_views import extension, PipelineViews
from quality_v5 import disk_hash
from train_caps import sprint_capacity


STEPS = (1, 2, 10, 100, 400, 800)
PAIRS = ('ar', 'ds', 'ab', 'cd', 'ac', 'bd', 'ad', 'rs')
FIELDS = ('rgb', 'depth', 'normal', 'loss_grad_depth',
          'grad_xyz', 'grad_scale', 'grad_opacity', 'grad_rotation', 'xyz')


def digest(tensors):
    h = hashlib.sha256()
    for v in tensors:
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Probe:
    def bind(self, outputs, start, schedule):
        # These references keep graph output buffers live across replays.
        # No copies, callbacks or reductions are added to the captured graph.
        if len(outputs) != len(FIELDS):
            raise ValueError('Unexpected direct VJP signature')
        self.outputs = outputs
        self.start = start
        self.schedule = schedule

    @torch.no_grad()
    def replay(self, graph, length):
        if length != STEPS[-1]:
            raise ValueError('Expected one 800-step replay block')
        self.samples = {}
        last = 0
        for step in STEPS:
            for _ in range(step - last):
                graph.replay()
            # D2D copies on the same stream, outside the graph. Snapshot
            # forward and VJP before update, parameters immediately after.
            self.samples[step] = tuple(t.clone() for t in self.outputs)
            last = step

    def finish(self):
        samples = {}
        for step, data in self.samples.items():
            samples[step] = {k: v.detach().cpu().numpy() for k, v in zip(FIELDS, data)}
            if any(a.dtype != np.float32 or not np.isfinite(a).all()
                   for a in samples[step].values()):
                raise ValueError(f'Unexpected tensor at step {step}')
        xyz0 = self.start[0].detach().cpu().numpy()
        for sample in samples.values():
            sample['xyz_update'] = sample['xyz'] - xyz0
        return samples, digest(self.start), digest(self.schedule)


def instrument(gg, probe):
    src = inspect.getsource(gg.run)
    # Fail closed on a source change. Reuse the same graph preparation,
    # state reset, seeded schedules, retry policy and kernels as Sprint.
    edits = [
        ('        counter.add_(1)',
         '        counter.add_(1)\n'
         '        return (col,d,norm,dg,*grads,xyz)'),
        ('                try:one()\n                finally:graph.capture_end()',
         '                try:outputs=one()\n                finally:graph.capture_end()\n'
         '                _probe.bind(outputs,(*original,filter3,stub.get_features),'
         '(record,idx,phase_bank))'),
        ('                    for _ in range(length):graph.replay()',
         '                    _probe.replay(graph,length)'),
    ]
    for before, after in edits:
        if src.count(before) != 1:
            raise RuntimeError(f'Unexpected refine.py code around {before!r}')
        src = src.replace(before, after)
    env = dict(vars(gg), _probe=probe)
    if os.getenv('GG_ORDERED_NORMAL') == '1':
        # Only the isolated run() receives this function table. The original
        # ctypes library is also used by the normal Sprint entry point.
        ordered = ct.CDLL(str(Path(__file__).resolve().parent/'libordered_normals_v6.so')).normals_ordered_v6
        ordered.restype = None
        ordered.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, *([ct.c_void_p]*6), ct.c_float]
        keep = ('prep', 'step', 'patch', 'gate', 'joint_inputs', 'joint_output')
        env['lib'] = SimpleNamespace(normals=ordered, **{k: getattr(gg.lib, k) for k in keep})
    exec(compile(src, '<drift_v6:refine.run>', 'exec'), env)
    return env['run']


def metrics(a, b):
    if a.shape != b.shape:
        raise ValueError('Shapes differ')
    delta = b.astype(np.float64) - a
    ref = float(np.sqrt(np.einsum('i,i->', a.ravel(), a.ravel(), dtype=np.float64)))
    diff = float(np.sqrt(np.einsum('i,i->', delta.ravel(), delta.ravel())))
    return dict(abs_l2=diff, ref_l2=ref, rel_l2=diff/ref if ref else (0. if not diff else None),
                max_abs=float(np.max(np.abs(delta))), elements=int(a.size),
                bit_diff=int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32))))


def compare(scene, tag):
    if os.getenv('GG_ORDERED_NORMAL', '0') not in ('0', '1'):
        raise ValueError('GG_ORDERED_NORMAL must be 0 or 1')
    ordered = os.getenv('GG_ORDERED_NORMAL') == '1'
    fixed = os.getenv('GG_ORDERED_RASTER') == '1'
    kernels = ('zordx2','zordfixedx2') if fixed else ('zfastx2','zfixedx2')
    if ordered and not (Path(__file__).resolve().parent/'libordered_normals_v6.so').is_file():
        raise FileNotFoundError('Run ORDERED=1 bash refinement/build.sh before enabling GG_ORDERED_NORMAL')
    if not re.fullmatch(r'scan[0-9]+', scene) or not re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_-]*', tag):
        raise ValueError('Expected a scan and a fresh experiment label')
    if (os.getenv('IG2_STEPS') != '640' or os.getenv('GG_DISKS') or
            os.getenv('GG_TIED', '0') != '0' or os.getenv('GG_DIRECT') != '1' or
            os.getenv('JOINT') != '1'):
        raise ValueError('Use live 640-step Sprint with direct joint VJP')
    for k in ('GG_TRACE', 'DETAIL', 'GG_SCHEDULE', 'DENSE_VARIANTS', 'GG_TRAIN_INITIAL'):
        os.environ.pop(k, None)
    seed, limit = int(os.environ['GG_SEED']), int(os.environ['GG_CAP'])
    small = sprint_capacity(scene, limit)
    if fixed and limit>524288:raise ValueError('Diagnostic sort capacity exceeded')
    if not 0 < small < limit:
        raise ValueError('Need two distinct capacities for the factorial test')
    os.environ.update(REPS='1', NO_SAVE='1', SPLITS=kernels[0])
    export = os.getenv('GG_PROBE_MESH')=='1'
    dest = root/'meshes'/scene
    if export:
        if not (fixed and ordered):raise ValueError("Use both ordered kernels for the final mesh probe")
        os.environ.update(GG_COMPARE='0',MESH_REPS='1',MESH_WARMUP='0',
                          GG_VIEW_KERNEL='vmapx1',GG_PATCH='16',GG_LANES='6',GG_PRIORITY='1')
        dest.mkdir(parents=True,exist_ok=True)
        for k in 'ad':
            if (dest/(tag+k+'.ply')).exists() or (root/'scores'/(tag+k)/scene).exists():
                raise FileExistsError('Choose a fresh label for the paired meshes')
    out = root/'fits'/scene/tag
    out.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(1) as pool:
        live, opt, _, masks = fit(scene, out/'disks', pool)
        alpha = masks.result()
    if fixed and live.gaussians.gaussian_parameters.xyz.shape[0]>131072:
        raise ValueError('Diagnostic Gaussian capacity exceeded')
    start = disk_hash(live)
    order = list('abcdrs')
    random.Random(8000*int(scene[4:])+seed).shuffle(order)
    doc = dict(scene=scene, tag=tag, seed=seed, steps=STEPS, order=order, initial_sha256=start,
               ordered_raster=fixed, ordered_normal=ordered, normal_weight=float(os.getenv('NORMAL', '.05')),
               gpu=torch.cuda.get_device_name(), runs={}, comparisons={},
               relative_to='first member of pair', xyz_update='xyz after step minus initial xyz')
    samples = {}
    with geometry() as gg:
        exts = [gg.raster._C, extension(kernels[1])]
        try:
            for key in order:
                frozen, tight = int(key in 'cds'), int(key in 'bds')
                gg.raster._C = exts[frozen]
                os.environ.update(GG_FROZEN=str(frozen), GG_AUTO_SORT=str(tight), GG_CAP=str(limit),
                                  SPLITS=kernels[frozen])
                probe = Probe()
                run = instrument(gg, probe)
                pc = run(scene, tag+'/'+key, 800, 2, 1, disks=live.gaussians, live=live, return_model=True)
                samples[key], init, sched = probe.finish()
                if (start != disk_hash(live) or init != doc.setdefault('gggs_sha256', init) or
                        sched != doc.setdefault('schedule_sha256', sched)):
                    raise RuntimeError('Changed initialization or camera / learning-rate schedule')
                meta = json.loads((out/key/'speed.jsonl').read_text())
                if meta.get('sort_retry') or meta['cap'] != (small if tight else limit):
                    raise RuntimeError('Capacity fallback invalidated the ablation')
                doc['runs'][key] = dict(frozen=frozen, small=tight, kernel=meta['splits'],
                                        cap=meta['cap'], peak=meta['peak'], gaussians=meta['gaussians'])
                if export:
                    if not np.array_equal(samples[key][800]['xyz'],pc._xyz.detach().cpu().numpy()):
                        raise ValueError("Refined model does not match the probe")
                    doc['runs'][key]['geometry_sha256']=digest((pc._xyz,pc._scaling,pc._opacity,pc._rotation))
                    if key in 'ad':
                        os.environ.pop('NO_SAVE')
                        try:
                            views=PipelineViews(pc,gg,2)
                            doc['runs'][key]['mesh']=mesh(live,opt,alpha,dest/(tag+key+'.ply'),views)
                            del views
                        finally:os.environ['NO_SAVE']='1'
                del run, probe, pc
        finally:
            gg.raster._C = exts[0]
    rows = []
    for pair in PAIRS:
        ref, test = [samples[k] for k in pair]
        doc['comparisons'][pair] = {}
        for step in STEPS:
            result = {name: metrics(a, test[step][name]) for name, a in ref[step].items()}
            doc['comparisons'][pair][step] = result
            for name, values in result.items():
                rows.append(dict(scene=scene, seed=seed, pair=pair, step=step, field=name,
                                 ordered_normal=int(ordered), **values))
    with (out/'drift.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/'drift.json').write_text(json.dumps(doc, indent=2, allow_nan=False)+'\n')
    for name in ('rgb', 'depth', 'normal', 'loss_grad_depth', 'grad_xyz', 'xyz_update'):
        print(name, 'relative L2', {
            p: [doc['comparisons'][p][i][name]['rel_l2'] for i in STEPS] for p in ('ar', 'ds', 'ad')
        })


if __name__ == '__main__':
    compare(*sys.argv[1:])
