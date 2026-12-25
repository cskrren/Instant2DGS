"""GGGS camera views over the already decoded Instant2DGS training set."""
import math
import torch
from types import SimpleNamespace
from scene.cameras import Camera

@torch.no_grad()
def attach(live,pc,ds,out):
    train=live.train_cameras
    cams=[]
    for i in sorted(range(len(train.indices)),key=lambda j:train.cameras[j].image_name):
        view=train.cameras[i]
        row=train.indices[i]
        meta=train.info[row]
        im=view.original_image
        if im.ndim!=3 or im.shape[0]!=3 or im.dtype!=torch.uint8:
            raise ValueError(f'Expected CHW byte images, got {im.shape}, {im.dtype}')
        if view.image_name!=meta.image_name:raise ValueError('Camera order mismatch')
        cams.append(Camera(i,train.rotations[row],train.translations[row],meta.fov_x,meta.fov_y,
                           im.to('cuda',torch.float32)/255.,None,meta.image_name,i))
    centers=torch.stack([c.camera_center for c in cams])
    axes=torch.nn.functional.normalize(torch.stack([c.R[:,2] for c in cams]),dim=1)
    cosine=axes@axes.T
    distance=torch.cdist(centers,centers,compute_mode='donot_use_mm_for_euclid_dist')
    valid=(cosine>math.cos(math.radians(ds.multi_view_max_angle)))&(distance>ds.multi_view_min_dis)&(distance<ds.multi_view_max_dis)
    ranks=distance.masked_fill(~valid,torch.inf).argsort(dim=1,stable=True).cpu().tolist()
    counts=valid.sum(1).cpu().tolist()
    for c,ids,n in zip(cams,ranks,counts):c.nearest_id=ids[:min(n,ds.multi_view_num)]
    pc.create_from_pcd(None,live.cameras_extent)
    limit=torch.full((len(pc._xyz),),torch.inf,device='cuda')
    for center in centers:
        torch.minimum(limit,torch.linalg.vector_norm(pc._xyz-center,dim=1),out=limit)
    pc._scaling.clamp_max_((limit*.05).log()[:,None])
    sc=SimpleNamespace(cameras_extent=live.cameras_extent,getTrainCameras=lambda:cams,model_path=str(out))
    sc.save=lambda step:pc.save_ply(str(out/'point_cloud'/f'iteration_{step}'/'point_cloud.ply'))
    return sc
