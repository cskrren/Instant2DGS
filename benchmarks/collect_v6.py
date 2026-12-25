"""Validate Sprint factorial, duplicate controls and DTU diagnostics. Only stdlib required."""
import csv, json, os, random
from statistics import mean, median
from pathlib import Path
from refinement.train_caps import sprint_capacity

ROOT = Path(os.getenv("SPRINT_OUT", Path(__file__).resolve().parents[1] / "output/sprint"))
DEST = ROOT/'v6_results'
SCENES = (24,37,40,55,63,65,69,83,97,105,106,110,114,118,122)
DETAIL = (24,110,118)
LABELS = 'abcdrs'


def write(name, records):
    with (DEST/name).open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def interval(values):
    rng=random.Random(42)
    n=len(values)
    vals=sorted(sum(rng.choices(values,k=n))/n for _ in range(10000))
    return vals[249],vals[9749]


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    def read(rel):
        return json.loads((ROOT/rel).read_text())
    trials,blocks,drift,errors=[],[],[],[]
    script_hashes=set()
    for s in SCENES:
        sc=f'scan{s}'
        for seed in (range(42,46) if s in DETAIL else [42]):
            tag='v6f'+str(seed)
            src=f'fits/{sc}/{tag}'
            rec=read(f'{src}/ablate.json')
            assert (rec['scene'],rec['seed'],sorted(rec['order']))==(sc,seed,list(LABELS))
            assert len(rec['initial_sha256'])==64
            vals,cap={},{}
            for label in LABELS:
                run=tag+label
                m=rec['runs'][label]
                g=read(f'fits/{sc}/{run}/speed.jsonl')
                frozen=int(label in 'cds')
                small=int(label in 'bds')
                assert (m['frozen'],m['small'],m['kernel'],m['lanes'],m['patch'])==(frozen,small,'vmapx1',6,16)
                assert m['peak']<=m['capacity'] and m['retries']==m['spill_retries']==0
                assert (g['seed'],g['scene'],g['tag'],g['steps'],g['plan'])==(seed,sc,run,800,[[0,800]])
                assert g['splits']==('zfastx2','zfixedx2')[frozen] and 0<g['peak']<=g['cap']
                identity=[g[k] for k in ('gpu','gpu_index','gaussians','div','stride','crop','lr','end','scale',
                    'opacity','rot','taper','normal','color','ncc','threshold','gate','fallback','nearest',
                    'init','thickness','floor','tied','direct','joint','fused','stratify','pixels')]
                if label=='a': expected=identity
                assert identity==expected,(sc,run)
                cap[label]=g['cap']
                path=f'scores/{run}/{sc}'
                meta=read(path+'/manifest.json')
                assert (meta['scene'],meta['dataset'],meta['seed'],meta['raw'])==(sc,'dtu',0,True)
                assert meta['mesh'].endswith(f'/meshes/{sc}/{run}.ply')
                script_hashes.add(json.dumps(meta['script_sha256'],sort_keys=True))
                q=read(path+'/results.json')
                assert read(path+'/score.json')==dict(scene=sc,dataset='dtu',metrics=q)
                x,y,z=[q[k] for k in ('mean_d2s','mean_s2d','overall')]
                assert 0<z<20 and abs((x+y)/2-z)<1e-9
                vals[label]=z
                trials.append(dict(scene=sc,seed=seed,config=label,run=run,order=rec['order'].index(label)+1,
                    initial_sha256=rec['initial_sha256'],gaussians=g['gaussians'],gpu=g['gpu'],frozen=frozen,
                    tight=small,cap=g['cap'],peak=g['peak'],kernel=g['splits'],mesh_kernel=m['kernel'],
                    xyz_sha256=m['xyz_sha256'],d2s_mm=x,s2d_mm=y,cd_mm=z))
            assert cap['a']==cap['c']==cap['r'] and cap['b']==cap['d']==cap['s']==sprint_capacity(sc,cap['a'])<cap['a']
            a,b,c,d,r,t=[vals[k] for k in LABELS]
            A,B,C,D=(a+r)/2,b,c,(d+t)/2
            blocks.append(dict(scene=sc,seed=seed,old=A,tight_only=B,skip_only=C,new=D,
                tight_effect=((B-A)+(D-C))/2,skip_effect=((C-A)+(D-B))/2,
                interaction=D-C-B+A,combined=D-A,repeat_old=abs(a-r),repeat_new=abs(d-t),
                single_ab=abs(a-d),signed_single=d-a))
    assert len(script_hashes)==1 and len(trials)==144
    write('trials.csv',trials)
    write('blocks.csv',blocks)
    stats=[]
    for k in list(blocks[0])[2:]:
        vals=[row[k] for row in blocks if row['seed']==42]
        assert len(vals)==15
        lo,hi=interval(vals)
        stats.append(dict(metric=k,mean_mm=mean(vals),median_mm=median(vals),low_mm=lo,high_mm=hi,
            positive=sum(v>0 for v in vals),n=len(vals)))
    write('summary.csv',stats)
    focus=[]
    for s in DETAIL:
        sc=f'scan{s}'
        rows=[row for row in blocks if row['scene']==sc]
        focus.append(dict(scene=sc,**{k:mean(r[k] for r in rows) for k in list(rows[0])[2:]},
                           worse=sum(r['combined']>0 for r in rows)))
        for tag in ('v6drift','v6norm','v6ordered'):
            path=f'fits/{sc}/{tag}/drift'
            j=read(path+'.json')
            assert (j['scene'],j['seed'],bool(j.get('ordered_normal')))==(sc,42,tag!='v6drift')
            assert bool(j.get('ordered_raster'))==(tag=='v6ordered')
            for pair in ('ar','ds','ab','cd','ac','bd','ad','rs'):
                for step,v in j['comparisons'][pair].items():
                    if step=='1':
                        assert not any(v[k]['bit_diff'] for k in ('rgb','depth','normal'))
                        if tag!='v6drift':assert v['loss_grad_depth']['bit_diff']==0
                    drift.append(dict(scene=sc,run=tag,pair=pair,step=step,
                        **{k+'_'+stat:v[k][stat] for k in ('rgb','depth','normal','loss_grad_depth','grad_xyz','xyz_update') for stat in ('bit_diff','rel_l2')}))
        for tag,order in [('v5old','original'),('v5final','original'),('v5final','permuted')]:
            j=json.loads((DEST/f'errors/{sc}_{tag}_{order}.json').read_text())
            assert (j['scene'],j['tag'],j['order'])==(sc,tag,order)
            delta=j['score']['overall']-j['previous']['overall']
            if order=='original':
                assert abs(delta)<1e-9
                sha=j['original_sha256']
            else:assert sha==j['original_sha256']
            for direction in ('d2s','s2d'):
                dist=j[direction]
                assert abs(sum(b['contribution_mm'] for b in dist['bins'])-dist['mean'])<1e-8
                assert abs(dist['mean']-j['score']['mean_'+direction])<1e-8
                far=[b for b in dist['bins'] if b['lower']>=5]
                errors.append(dict(scene=sc,run=tag,order=order,direction=direction,cd_mm=j['score']['overall'],
                    delta_replay=delta,mean_mm=dist['mean'],p50=dist['percentiles'][0],p99=dist['percentiles'][3],
                    far_share=sum(b['share'] for b in far),far_mm=sum(b['contribution_mm'] for b in far)))
    write('focus.csv',focus)
    write('errors.csv',errors)
    write('drift.csv',drift)
    # Ordered diagnostic reruns include the four final parameter tensors, plus
    # two independently exported and evaluated meshes. Never pool with trials.csv.
    ordered=[]
    for s in SCENES:
        sc=f'scan{s}'
        path=f'fits/{sc}/v6pair'
        j=read(path+'/drift.json')
        assert (j['scene'],j['seed'],j['ordered_normal'],j['ordered_raster'])==(sc,42,True,True)
        state=j['runs']
        keys={k:v['geometry_sha256'] for k,v in state.items()}
        assert all(len(x)==64 for x in keys.values())
        cmps=j['comparisons']
        for k in LABELS:
            log=read(f'{path}/{k}/speed.jsonl')
            assert log['steps']==800 and log['peak']<=log['cap'] and log['seed']==42
            assert state[k]['kernel']==('zordfixedx2' if k in 'cds' else 'zordx2')
        def bit_count(pair):
            return sum(field['bit_diff'] for snapshot in cmps[pair].values() for field in snapshot.values())
        scores=[]
        for k in 'ad':
            m=state[k]['mesh']
            assert m['kernel']=='vmapx1' and m['peak']<=m['capacity']
            folder=f'scores/v6pair{k}/{sc}'
            meta=read(folder+'/manifest.json')
            assert (meta['scene'],meta['dataset'],meta['seed'],meta['raw'])==(sc,'dtu',0,True)
            assert meta['mesh'].endswith(f'/meshes/{sc}/v6pair{k}.ply')
            assert json.dumps(meta['script_sha256'],sort_keys=True) in script_hashes
            q=read(folder+'/results.json')
            assert read(folder+'/score.json')==dict(scene=sc,dataset='dtu',metrics=q)
            assert abs((q['mean_d2s']+q['mean_s2d'])/2-q['overall'])<1e-9
            scores.append(q['overall'])
        steps=[int(t) for t,f in cmps['ad'].items() if f['xyz']['bit_diff']]
        ordered.append(dict(scene=sc,initial_sha256=j['initial_sha256'],
            repeat_equal=int(keys['a']==keys['r'] and keys['d']==keys['s']),
            capacity_equal=int(keys['a']==keys['b'] and keys['c']==keys['d']),
            geometry_equal=int(keys['a']==keys['d']),
            repeat_snapshot_diff=bit_count('ar')+bit_count('ds'),
            capacity_snapshot_diff=bit_count('ab')+bit_count('cd'),
            xyz_grad_changed_1=cmps['ad']['1']['grad_xyz']['bit_diff'],
            xyz_grad_rel_1=cmps['ad']['1']['grad_xyz']['rel_l2'],
            first_xyz_snapshot_changed=min(steps) if steps else '',
            xyz_changed_800=cmps['ad']['800']['xyz']['bit_diff'],
            old_cd_mm=scores[0],new_cd_mm=scores[1],delta_mm=scores[1]-scores[0]))
    write('ordered.csv',ordered)
    print('Ordered diagnostic, 30 scores, 15 pairs:',mean(r['old_cd_mm'] for r in ordered),
          mean(r['new_cd_mm'] for r in ordered),interval([r['delta_mm'] for r in ordered]))
    print(f'Validated {len(trials)} scores, {len(blocks)} blocks, {len(drift)} drift snapshots, {len(errors)//2} re-evaluations')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    main()
