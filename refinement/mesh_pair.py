"""Paired RGB-D and TSDF timing. Validation and PLY packing are never timed."""
import hashlib
import os
from pathlib import Path
import statistics
import tempfile
import numpy as np
import torch
from mesh_2d import fuse_gpu, now, render_maps, load_cuda


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(ply):
    with open(ply,'rb') as f:
        counts = {}
        for raw in f:
            fields = raw.split()
            if raw.startswith(b'element '):
                counts[fields[1]] = int(fields[2])
            if raw == b'end_header\n':
                break
        n,m = counts[b'vertex'],counts[b'face']
        verts = f.read(n*15)
        faces = np.frombuffer(f.read(),dtype=[('size','u1'),('tri','<i4',(3,))])
    if len(verts)!=15*n or len(faces)!=m or not (faces['size']==3).all():
        raise ValueError('invalid binary mesh')
    tri = faces['tri']
    if int(tri.min())<0 or int(tri.max())>=n:
        raise ValueError('invalid vertex index')
    # Ignore only triangle allocation order. Preserve winding and vertex IDs.
    order = np.lexsort((tri[:,2],tri[:,1],tri[:,0]))
    return dict(vertices_rgb=digest(verts),oriented_faces=digest(tri[order]),vertices=n,faces=m)


def verify(views,ref,cams):
    for lane in views.lanes:
        lane.depth.fill_(float('nan'))
        lane.rgb.fill_(173)
    a,b = ref.maps(cams)
    d,r = views.maps(cams)
    if not torch.equal(a.view(torch.int32),d.view(torch.int32)) or not torch.equal(b,r):
        raise RuntimeError(f'Mismatch in {int((a.view(torch.int32)!=d.view(torch.int32)).sum())} depth, '
                           f'{int((b!=r).sum())} RGB elements')
    if not torch.isfinite(d).all() or int(ref.peak)!=views.peak:
        raise RuntimeError('Nonfinite depth or inconsistent pair count')
    checks = dict(depth=digest(d.cpu().numpy()),rgb=digest(r.cpu().numpy()))
    if views.with_normals:
        if not torch.equal(views.normals, ref.normals):
            raise RuntimeError('Mismatch in rendered normals')
        checks['normals'] = digest(views.normals.cpu().numpy())
    return checks


@torch.no_grad()
def measure(solid,render,cams,bg,packed,out):
    reference = getattr(solid,'reference',None)
    paired = reference is not None
    bench = int(os.getenv('REPS','1'))>1
    repeat = int(os.getenv('MESH_REPS','5' if bench else '1'))
    warm = int(os.getenv('MESH_WARMUP','2' if bench else '0'))
    if repeat<1 or warm<0:
        raise ValueError('Invalid mesh repetitions')
    patch = int(os.getenv('GG_PATCH','16')) if solid is not None and hasattr(solid,'lanes') else 16
    libs = [load_cuda(patch),load_cuda(16)] if paired else [load_cuda(patch)]
    filter_depth = getattr(solid, 'with_normals', False)
    if filter_depth:
        from selffence import camera_rays, depth_mask
        rays = camera_rays(packed, solid.size)
    grid = int(os.getenv('GG_TSDF_GRID', '512'))
    trunc_voxels = 4.5 if grid == 1024 else 4.0
    rows = [[],[]]
    export = {}
    def once(index,output):
        obj = reference if index else solid
        dll = libs[index]
        start = now()
        if obj is None:
            depth,rgb = render_maps(render,cams,'median',0.,3.,lib=dll)
        else:
            depth,rgb = obj.maps(cams)
        depth.masked_fill_(bg,0.)
        if filter_depth:
            keep = depth_mask(depth, rays, obj.normals, None if index else dll)
            depth.masked_fill_(~keep, 0.)
        rendered = now()
        stats = fuse_gpu(dll,packed,depth,rgb,np.zeros(3),2.048,grid,trunc_voxels,1,output,start=rendered)
        if output is not None and not index:
            export.update({k: stats[k] for k in ('pack_s', 'transfer_s', 'write_s')})
            export['through_write_s'] = rendered - start + stats['total_s']
        return dict(render_s=rendered-start,integrate_s=stats['integrate_s'],extract_s=stats['extract_s'],
                    mesh_s=rendered-start+stats['integrate_s']+stats['extract_s'],
                    vertices=stats['vertices'],faces=stats['faces'])

    if paired:
        before = verify(solid,reference,cams)
    for i in range(-warm,repeat):
        for index in ((i%2,1-i%2) if paired else (0,)):
            # Keep export out of paired timings so slow disk I/O cannot
            # change the clock state or thermal conditions between two runs.
            dest = out if not paired and i==repeat-1 and not os.getenv('NO_SAVE') else None
            row = once(index,dest)
            if i>=0:
                rows[index].append(row)
    def summary(samples):
        result = {k:statistics.median(x[k] for x in samples)
                  for k in ('render_s','integrate_s','extract_s','mesh_s')}
        return dict(**result,mesh_samples=[x['mesh_s'] for x in samples],samples=samples,
                    vertices=samples[-1]['vertices'],faces=samples[-1]['faces'],views=len(cams))

    result = summary(rows[0])
    result.update(patch=patch, grid=grid, trunc_voxels=trunc_voxels)
    result['selffence'] = filter_depth
    if hasattr(solid,'lanes'):
        result.update(lanes=solid.n,kernel=solid.key,priority=solid.priority,capacity=solid.cap,
                      peak=solid.peak,retries=solid.retries,compact=solid.compact,spill_retries=solid.spill_retries)
    if paired:
        after = verify(solid,reference,cams)
        if before!=after:
            raise RuntimeError('Non-deterministic RGB-D')
        if len({(x['vertices'],x['faces']) for x in rows[0]+rows[1]})!=1:
            raise RuntimeError('Mesh counts changed across runs')
        result.update(legacy=summary(rows[1]),verified=after)
        if not os.getenv('NO_SAVE'):
            with tempfile.TemporaryDirectory() as temp:
                old = Path(temp)/'original.ply'
                once(1,old)
                once(0,out)
                check = fingerprint(old)
                if check!=fingerprint(out):
                    raise RuntimeError('Mesh vertices, colors or oriented faces changed')
                result['verified'].update(check)
    if export:
        result['export'] = export
    return result
