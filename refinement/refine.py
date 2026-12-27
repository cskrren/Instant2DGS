"""Graph-replayed GGGS geometry refinement on live Instant2DGS parameters."""
import os,sys,math,copy,random,json,time,ctypes as ct
from pathlib import Path
from argparse import ArgumentParser
from types import SimpleNamespace
import torch
import torch.nn.functional as F
try:
    import open3d
except ModuleNotFoundError as exc:
    if exc.name != 'open3d':
        raise
    import pybind as open3d
    sys.modules['open3d'] = open3d
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/('capture'+os.getenv('SPLITS','2'))),os.environ['GGGS_ROOT']]
from scene import Scene,GaussianModel
from gaussian_renderer import render
from arguments import ModelParams,PipelineParams
import diff_gaussian_rasterization as raster
assert Path(raster.__file__).parents[1].name.startswith('capture')
variants=os.getenv("DENSE_VARIANTS","")
use_joint=os.getenv("JOINT","0")=="1"
if variants or use_joint:
    if os.getenv("SPLITS") == "zbothx2":
        from ncc_v7 import joint_loss
    else:
        from joint import joint_loss
lib=ct.CDLL(str(root/'libjoint.so'))
ptr=ct.c_void_p
for f in (lib.prep,lib.step,lib.patch,lib.gate,lib.normals,lib.target):f.restype=None
def launch(fn,*args):
    fn(ptr(torch.cuda.current_stream().cuda_stream),*(ptr(t.data_ptr()) if torch.is_tensor(t) else t for t in args))
def now():
    torch.cuda.synchronize()
    return time.perf_counter()

def run(scene,tag,steps=500,div=1,stride=4,*,disks=None,return_model=False,live=None):
    os.environ['GG_STRIDE']=str(stride)
    assert stride in (1,2,4)
    cap=int(os.environ.setdefault('GG_CAP','600000'))
    out=Path(os.environ['SPRINT_OUT'])/'fits'/scene/tag
    out.mkdir(parents=True,exist_ok=True)
    if (out/'speed.jsonl').exists(): raise FileExistsError("use a new tag for each experiment")
    p=ArgumentParser();m=ModelParams(p);r=PipelineParams(p)
    args=p.parse_args(['-m',str(out),'-s',str(Path(os.environ['DTU'])/scene),'-r','2','--use_decoupled_appearance','3'])
    ds,pipe=m.extract(args),r.extract(args)
    pc=GaussianModel(ds.sh_degree,ds.sg_degree)
    if disks is None and os.getenv('GG_DISKS'):
        disks=Path(os.environ['GG_DISKS'])
    thickness=float(os.getenv('GG_THICKNESS','.25'))
    floor=float(os.getenv('GG_FLOOR','1'))
    tied=os.getenv("GG_TIED","0")=="1"
    step_fn,step_args=lib.step,()
    fused_adam = os.environ.get("SPLITS") == "zbothx2"
    if fused_adam:
        if tied or variants or not use_joint or stride != 1 or os.getenv("GG_DIRECT") != "1":
            raise ValueError("v1.0 requires fixed-count direct joint refinement")
        optimizer = ct.CDLL(str(root / "libadam_v7.so"))
        step_fn = optimizer.step
        step_fn.restype = None
        step_fn.argtypes = [ptr, ct.c_int] + [ptr] * 15
    if tied:
        if disks is None:raise ValueError('GG_TIED needs a two-scale disk initialization')
        disk_lib=ct.CDLL(str(root/'libdisk.so'))
        step_fn=disk_lib.diskstep
        step_fn.restype=None
        step_args=(ct.c_float(thickness),ct.c_float(floor))
    def warm(pcd,spatial):
        pc.spatial_lr_scale=spatial
        if disks is None:pc.load_ply(str(out.parent/'warm.ply'))
        else:
            from surfel_init import init_gggs
            init_gggs(pc,disks,thickness=thickness)
    pc.create_from_pcd=warm
    if live is None:sc=Scene(ds,pc,shuffle=False)
    else:
        from live_cameras import attach
        sc=attach(live,pc,ds,out)
    cams=sc.getTrainCameras()
    pc.compute_3D_filter(cameras=cams)
    if disks is not None and floor:
        from surfel_init import floor_normal
        floor_normal(pc,floor)
    ref=copy.copy(cams[0])
    H,W=ref.image_height,ref.image_width
    assert all(c.image_height==H and c.image_width==W and abs(c.Fx-ref.Fx)<1e-3 and abs(c.Fy-ref.Fy)<1e-3 and c.nearest_id for c in cams)
    crop=int(os.environ['SPLITS'].split('x')[-1]) if 'x' in os.getenv('SPLITS','') else 1
    h,w=H//(div*crop),W//(div*crop)
    ref.FoVx=2*math.atan(math.tan(ref.FoVx/2)/crop)
    ref.FoVy=2*math.atan(math.tan(ref.FoVy/2)/crop)
    hh,ww=h//stride,w//stride
    ref.image_height,ref.image_width=h,w
    dev='cuda'
    rgb=torch.stack([c.original_image for c in cams]).contiguous()
    gray=torch.stack([c.gray_image.squeeze() for c in cams]).contiguous()
    views=torch.stack([c.world_view_transform for c in cams])
    projs=torch.stack([c.full_proj_transform for c in cams])
    origins=torch.stack([c.camera_center for c in cams])
    schedule_seed=int(os.getenv("GG_SEED","42"))
    random.seed(schedule_seed)
    pairs=[];phases=[];lr=[]
    count=int(os.getenv('NEAR','8'))
    base=float(os.getenv('LR','0.00010'))
    end=float(os.getenv('END','0.000012'))
    scale=float(os.getenv('SCALE','0.012'))
    opac=float(os.getenv('OPAC','0.10'))
    rot=float(os.getenv('ROT','0.004'))
    taper=float(os.getenv('TAPER','0.6'))
    normal_w=float(os.getenv('NORMAL','0.05'))
    color_w=float(os.getenv('COLOR','0.55'))
    ncc_w=float(os.getenv('NCC','0.6'))
    threshold=float(os.getenv('MINCC','.1'))
    queue=[]
    stratify=os.getenv("STRATIFY","0")=="1"
    cells=[[] for _ in cams]
    strat_rng=random.Random(97)
    for i in range(steps):
        if not queue:
            queue=list(range(len(cams))); random.shuffle(queue)
        c=queue.pop();n=random.choice(cams[c].nearest_id[:count])
        pairs.append([c,int(n)])
        j=random.randrange(stride**2*crop**2)
        if stratify:
            if not cells[c]:
                cells[c]=list(range(crop**2))
                strat_rng.shuffle(cells[c])
            j=cells[c].pop()*stride**2+(j%stride**2)
        phases.append(j)
        t=i/steps
        a=1-taper*max(0.,(t-.55)/.45)
        lr.append([base*(end/base)**t*sc.cameras_extent,scale*a,opac*a,rot*a,1/(1-.9**(i+1)),1/(1-.999**(i+1))])
    idx=torch.tensor(pairs,dtype=torch.long,device=dev)
    cam=idx[:,0];nbr=idx[:,1]
    R=views[:,:3,:3];T=views[:,3,:3]
    Rn=(R[nbr].transpose(1,2)@R[cam]).contiguous()
    Tn=(T[nbr]-(Rn@T[cam,:,None]).squeeze(-1)).contiguous()
    phase_bank=torch.tensor(phases,device=dev,dtype=torch.int64)
    cell=phase_bank//(stride**2)
    offsets=torch.stack((cell%crop,cell//crop),dim=1).float()-(crop-1)*.5
    crop_proj=projs[cam].clone()
    crop_proj[:,:,:2]=crop*crop_proj[:,:,:2]-2*offsets[:,None,:]*crop_proj[:,:,3:4]
    shift=offsets*torch.tensor([w,h],device=dev)
    record=torch.cat((views[cam].flatten(1),crop_proj.flatten(1),origins[cam],Rn.transpose(1,2).flatten(1),Tn,
        torch.tensor(lr,device=dev,dtype=torch.float32),torch.zeros(steps,3,device=dev),(phase_bank%stride**2)[:,None],shift,phase_bank[:,None]),dim=1)
    counter=torch.zeros(1,device=dev,dtype=torch.long)
    psize=len(pc.get_xyz)
    xyz,s,o,q=[v.detach().contiguous() for v in (pc._xyz,pc._scaling,pc._opacity,pc._rotation)]
    filter3=pc.filter_3D.contiguous()
    original=[x.clone() for x in (xyz,s,o,q)]
    xyz.requires_grad_(True)
    sca,opa,qu=[torch.empty_like(v,requires_grad=True) for v in (s,o,q)]
    stub=SimpleNamespace(get_xyz=xyz,get_scaling_n_opacity_with_3D_filter=(sca,opa),get_rotation=qu,
        active_sh_degree=pc.active_sh_degree,active_sg_degree=pc.active_sg_degree,get_features=pc.get_features.detach().contiguous(),
        get_sg_axis=pc.get_sg_axis.detach(),get_sg_sharpness=pc.get_sg_sharpness.detach(),get_sg_color=pc.get_sg_color.detach())
    mom=torch.zeros(11*psize,device=dev);var=torch.zeros_like(mom)
    yy,xx=torch.meshgrid(torch.arange(hh,device=dev),torch.arange(ww,device=dev),indexing='ij')
    addr=((yy*stride)*w+xx*stride).reshape(-1)
    uv=[];rays=[];pix=[]
    for k in range(stride**2*crop**2):
        x=((xx*stride+k%stride+.5+w*((k//(stride**2))%crop))*W/(w*crop)-.5)
        y=((yy*stride+(k//stride)%stride+.5+h*(k//(stride**2*crop)))*H/(h*crop)-.5)
        uv.append(torch.stack((x,y),dim=-1).round().int().reshape(-1,2))
        rays.append(torch.stack(((x-ref.Cx)/ref.Fx,(y-ref.Cy)/ref.Fy,torch.ones_like(y))))
        pix.append((y.round().long()*W+x.round().long()).reshape(-1))
    uv=torch.stack(uv);rays=torch.stack(rays);pix=torch.stack(pix)
    peak=torch.zeros((),device=dev,dtype=torch.int32)
    trace=torch.zeros(steps,3,device=dev)
    N=hh*ww
    cache=torch.zeros(len(cams),N*crop*crop,device=dev)
    tol=float(os.getenv('GATE','0'))
    fallback=float(os.getenv('FALLBACK','.1'))
    def take(t,ind):return t.index_select(0,ind)[0]
    fused=os.getenv("FUSED","1")=="1"
    detail=bool(os.getenv('DETAIL'))
    marks=[torch.cuda.Event(enable_timing=True,external=True) for i in range(9)] if detail else []
    direct=os.getenv('GG_DIRECT','0')=='1'
    if direct:
        if stride!=1 or not (all(v.endswith(':1') for v in variants.split(',')) if variants else use_joint):
            raise ValueError('direct VJP requires dense joint loss')
        from direct_vjp import launch_forward,launch_backward
    def one():
        if detail:marks[0].record()
        row=take(record,counter);pair=take(idx,counter)
        ref.world_view_transform=row[:16].view(4,4)
        ref.full_proj_transform=row[16:32].view(4,4)
        ref.camera_center=row[32:35]
        bg=row[53:59]; phase=bg[3:4].long(); bank=row[59:60].long()
        if not fused_adam:launch(lib.prep,psize,s,o,q,filter3,sca,opa,qu)
        if detail:marks[1].record()
        if direct:
            pack,ctx=launch_forward(ref,stub,bg,ds.kernel_size)
        else:pack=render(ref,stub,pipe,bg,ds.kernel_size)
        if detail:marks[2].record()
        rad=pack["radii"]
        assert rad.numel()==psize+1
        torch.maximum(peak,rad[-1],out=peak)
        if joint and stride==1:
            d=pack['median_depth'].flatten()
            norm=pack['normal'].view(3,-1)
            col=pack['render'].view(3,-1)
        else:
            sel=addr+(phase//stride)*w+phase%stride
            d=pack['median_depth'].flatten().index_select(0,sel)
            norm=pack['normal'].view(3,-1).index_select(1,sel)
            col=pack['render'].view(3,-1).index_select(1,sel)
        if joint:
            cg,dg,ng=joint_loss(lib,launch,W,H,ww,hh,ref.Fx,ref.Fy,pair,bank,row,d,norm,col,
                uv,gray,rgb,pix,rays,cache,counter,trace,crop,stride,tol,fallback,threshold,
                ncc_w,color_w,normal_w,marks)
        else:
            with torch.no_grad():
                coord=take(uv,bank)
                normT=norm.T.contiguous()
                im1=take(gray,pair[:1]);im2=take(gray,pair[1:])
                cc=torch.zeros_like(d);gd=torch.zeros_like(d);gn=torch.zeros_like(normT);ok=torch.zeros_like(d,dtype=torch.bool)
                safe=torch.where(d>.2,d,1.)
                if detail:marks[3].record()
                launch(lib.patch,N,W,H,ct.c_float(ref.Fx),ct.c_float(ref.Fy),safe,normT,coord,row[35:44],row[44:47],im1,im2,cc,gd,gn,ok)
                if detail:marks[4].record()
                valid=ok & (cc>threshold) & (cc<1) & (d>.2)
                weights=valid.float()
                if tol:
                    confidence=torch.empty_like(d)
                    launch(lib.gate,W,H,ww,hh,ct.c_float(ref.Fx),ct.c_float(ref.Fy),pair,d,coord,row[35:44],row[44:47],cache,confidence,ct.c_float(tol),ct.c_float(fallback),crop,bank,stride)
                    weights*=confidence
                num=weights.sum().clamp_min(1)
                factor=-ncc_w*weights/num
                dg=torch.nan_to_num(gd*factor,nan=0.,posinf=0.,neginf=0.)
                ng=torch.nan_to_num(gn.T*factor,nan=0.,posinf=0.,neginf=0.)
                if fused:
                    true_rgb=torch.empty_like(col)
                    launch(lib.target,N,W*H,rgb,pair,pix,bank,true_rgb)
                else:true_rgb=take(rgb,pair[:1]).view(3,-1).index_select(1,take(pix,bank))
                cg=(col-true_rgb).sign()*(color_w/(3*N))
                trace.index_copy_(0,counter,torch.stack((num,torch.where(valid,cc*weights,0.).sum()/num,(col-true_rgb).abs().mean())).view(1,3))
            if detail:marks[5].record()
            if normal_w and fused:
                ng=ng.contiguous()
                launch(lib.normals,ww,hh,d,norm,rays,bank,dg,ng,ct.c_float(normal_w))
            elif normal_w:
                depth=d.reshape(hh,ww)
                pts=depth*take(rays,bank)
                dy=pts[:,2:,1:-1]-pts[:,:-2,1:-1];dx=pts[:,1:-1,2:]-pts[:,1:-1,:-2]
                nn=F.normalize(torch.linalg.cross(dy,dx,dim=0),dim=0,eps=1e-10)
                mask=depth.detach()>.2
                good=mask[2:,1:-1]&mask[:-2,1:-1]&mask[1:-1,2:]&mask[1:-1,:-2]&mask[1:-1,1:-1]
                reg=-((nn*norm.view(3,hh,ww)[:,1:-1,1:-1]).sum(0)*good).sum()*(normal_w/N)
                dz,dn=torch.autograd.grad(reg,(d,norm),retain_graph=True)
                dg=dg+dz;ng=ng+dn
            if detail:marks[6].record()
        if direct:grads=launch_backward(ctx,cg,dg,ng)
        else:grads=torch.autograd.grad((col,d,norm),(xyz,sca,opa,qu),grad_outputs=(cg,dg,ng))
        if detail:marks[7].record()
        if fused_adam and any(t.data_ptr()%16 for t in (q,qu,grads[3],mom,var)):
            raise ValueError("Fused Adam requires 16-byte aligned quaternion buffers")
        launch(step_fn,psize,xyz,s,o,q,filter3,sca,opa,qu,*[g.contiguous() for g in grads],mom,var,row[47:53],*step_args)
        if detail:marks[8].record()
        counter.add_(1)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    print('ready',psize,h,w,stride,flush=True)
    with torch.cuda.stream(stream):
        # Each entry has its own captured graph and temporary storage. The
        # initial parameters, camera sequence and persistent tensors are shared.
        import importlib.util
        extensions={os.environ["SPLITS"]:raster._C}
        def load_kernel(key):
            if key in extensions:return extensions[key]
            f=next((root/("capture"+key)/"diff_gaussian_rasterization").glob("_C.*so"))
            spec=importlib.util.spec_from_file_location("gggs_"+key+"._C",str(f))
            ext=importlib.util.module_from_spec(spec)
            sys.modules[spec.name]=ext
            spec.loader.exec_module(ext)
            extensions[key]=ext
            assert Path(ext.__file__).resolve()==f.resolve()
            return ext
        configs=[(os.environ["SPLITS"],cap,use_joint)]
        if variants:
            configs=[(k,int(b),bool(int(j))) for k,b,j in (v.split(':') for v in variants.split(','))]
            assert all(key.endswith("x"+str(crop)) for key,_,_ in configs)
        from graph_schedule import schedules
        plans=schedules(os.environ.get('GG_SCHEDULE'),steps,configs)
        if return_model and len(plans)!=1:
            raise ValueError('return_model supports one update schedule')
        full_capacity=cap
        if not variants and direct and steps==800 and os.getenv('GG_AUTO_SORT','0')=='1':
            from train_caps import sprint_capacity
            small=min(full_capacity,int(os.getenv('GG_TRAIN_INITIAL',str(sprint_capacity(scene,full_capacity)))))
            if small<=0:raise ValueError('Expected a positive training sort capacity')
            configs=[(os.environ["SPLITS"],small,use_joint)]

        def reset():
            with torch.no_grad():
                for x,v in zip((xyz,s,o,q),original):x.copy_(v)
                counter.zero_();peak.zero_();cache.zero_();mom.zero_();var.zero_()

        def capture(size):
            os.environ["GG_CAP"]=str(size)
            reset()
            if fused_adam:launch(lib.prep,psize,s,o,q,filter3,sca,opa,qu)
            t0=now()
            for i in range(3):one()
            graph=torch.cuda.CUDAGraph()
            if direct:
                graph.capture_begin()
                try:one()
                finally:graph.capture_end()
            else:
                with torch.cuda.graph(graph,stream=stream): one()
            return graph,now()-t0

        graphs=[]
        for key,cap,joint in configs:
            if variants:raster._C=load_kernel(key)
            graph,setup=capture(cap)
            if detail:
                import statistics
                samples=[]
                counter.zero_()
                for i in range(80):
                    graph.replay()
                    marks[-1].synchronize()
                    samples.append([a.elapsed_time(b)*1000 for a,b in zip(marks,marks[1:])])
                print('microseconds', [round(statistics.median(x),1) for x in zip(*samples)],flush=True)
            if os.getenv("GG_TRACE")=="1":
                if len(configs)!=1:raise ValueError("Trace only a single configuration")
                from trace_sprint import trace_step
                trace_step(graph,out,steps,(xyz,s,o,q),original,(counter,peak,cache,mom,var))
            graphs.append((key,cap,joint,graph,setup,raster._C))
        # Optional preflight for shared nodes. No time-based rejection of runs.
        limit=float(os.getenv("WAIT_FREE","0"))
        threshold_bytes=float(os.getenv("MIN_FREE_GIB","29.2"))*(2**30)
        wait_start=time.monotonic()
        while time.monotonic()-wait_start < limit and torch.cuda.mem_get_info()[0]<threshold_bytes:
            time.sleep(.5)
        waited=time.monotonic()-wait_start
        reps=int(os.getenv('REPS','1'))
        if reps<1:raise ValueError('REPS must be positive')
        saved={}
        # Alternate forward and reverse to limit bias from changing GPU load.
        order=[(r,i) for r in range(reps) for i in (range(len(plans)) if not r%2 else reversed(range(len(plans))))]
        for position,(rep,idx_graph) in enumerate(order):
            plan=plans[idx_graph]
            key,cap,joint,graph,setup,_extension=graphs[plan[0][0]]
            if len(plan)>1:
                setup=sum(graphs[j][4] for j in set(i for i,_ in plan))
                key='+'.join(f'{graphs[i][0]}@{length}' for i,length in plan)
            blocks=[(graphs[j][3],k) for j,k in plan]
            elapsed=0.
            retry=None
            while True:
                reset()
                free_before=torch.cuda.mem_get_info()[0]
                start=now()
                # Adam prepares the next step. Seed the first step after every reset,
                # including capacity retries, and charge it to the measured interval.
                if fused_adam:launch(lib.prep,psize,s,o,q,filter3,sca,opa,qu)
                for graph,length in blocks:
                    for _ in range(length):graph.replay()
                elapsed+=now()-start
                assert int(counter)==steps
                if int(peak)<=cap:break
                if variants or cap>=full_capacity:
                    raise RuntimeError(f"Training sort peak {int(peak)} exceeded {cap}. Increase GG_CAP.")
                # A clipped step invalidates every later Adam and cache entry.
                # Rebuild once at the hard limit and repeat the full trajectory.
                retry=dict(cap=cap,peak=int(peak),wasted_s=elapsed)
                cap=full_capacity
                graph,extra=capture(cap)
                setup+=extra
                graphs[0]=(key,cap,joint,graph,setup,_extension)
                blocks=[(graph,steps)]
            rec=dict(scene=scene,tag=tag,seed=schedule_seed,steps=steps,div=div,stride=stride,crop=crop,splits=key,joint=joint,position=position,variant=idx_graph,repeat=rep,seconds=elapsed,capture=setup,
                peak=int(peak),cap=cap,pixels=N,trace_start=trace[:30].mean(0).tolist(),trace_end=trace[-30:].mean(0).tolist())
            rec.update(gpu=torch.cuda.get_device_name(),waited=waited,gpu_index=os.getenv("CUDA_VISIBLE_DEVICES"),free_before=free_before,
                free_after=torch.cuda.mem_get_info()[0],lr=base,end=end,scale=scale,opacity=opac,rot=rot,
                taper=taper,normal=normal_w,color=color_w,ncc=ncc_w,threshold=threshold,gate=tol,
                fallback=fallback,nearest=count,cache_version=2,gaussians=psize,fused=fused,stratify=stratify)
            rec.update(init='2d' if disks is not None else '3d',thickness=thickness if disks is not None else None,
                       floor=floor if disks is not None else None,plan=plan,fused_adam=fused_adam,indexed_ncc=fused_adam,tied=tied,direct=direct)
            if retry:rec['sort_retry']=retry
            print(rec,flush=True)
            for x in (xyz,s,o,q,trace):assert torch.isfinite(x).all()
            assert trace[:,0].mean()>10
            with (out/'speed.jsonl').open('a') as f:print(json.dumps(rec),file=f)
            if rep==reps-1 and not os.getenv("NO_SAVE"):
                saved[idx_graph]=[t.detach().clone() for t in (xyz,s,o,q)]
    torch.cuda.current_stream().wait_stream(stream)
    for i,state in saved.items():
        with torch.no_grad():
            for dst,val in zip((pc._xyz,pc._scaling,pc._opacity,pc._rotation),state):dst.copy_(val)
        if variants and not return_model:
            sc.model_path=str(out.parent/(tag+"_v"+str(i)))
            Path(sc.model_path).mkdir(exist_ok=False)
        sc.save(steps)
    if return_model:
        if live is not None:pc.live_cameras=cams
        return pc
if __name__=='__main__':run(*sys.argv[1:3],*map(int,sys.argv[3:]))
