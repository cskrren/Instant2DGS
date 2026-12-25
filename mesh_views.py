"""Render training views for mesh fusion without decoding or uploading target images."""
import json
import math
import operator
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import _instantgs
from instantgs import Camera, RenderState, camera_upload
from scene.dataset_readers import read_colmap_scene_info
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import fov2focal, world_to_camera
from utils.image_prefetch import image_shape
from utils.system_utils import CFG_ARGS_FILENAME, point_cloud_path, search_for_max_iteration


class _NativeRenderer:
    """A single CPU submitter queues cameras over independent CUDA graphs."""

    def __init__(self, model, views, create_state, lanes):
        if not 0 <= lanes <= 4:
            raise ValueError("Expected between 0 and 4 mesh streams")
        self.model = model
        self.views = views
        self.state = create_state()
        self.retries = 0
        self.streams = []
        self.states = []
        for _ in range(min(lanes, len(views))):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.states.append(create_state())
            self.streams.append(stream)

    def render_mesh(self, depth, colors, alpha_min, max_depth):
        cameras = zip(self.views, depth.unbind(), colors.unbind(), strict=True)
        if not self.streams or alpha_min != 0.:
            for camera, d, rgb in cameras:
                self.state.render_mesh(camera, d, rgb, alpha_min, max_depth)
            return

        parent = torch.cuda.current_stream()
        for stream in self.streams:
            stream.wait_stream(parent)
        pending = deque()

        def submit(lane, camera, d, rgb):
            with torch.cuda.stream(self.streams[lane]):
                return self.states[lane].submit_mesh(lane + 1, camera, d, rgb, max_depth)

        def retire():
            lane, camera, d, rgb, ticket = pending.popleft()
            # A negative ticket denotes the exact-count path. Always consume
            # the count before the ring reuses a slot. Retry on the same lane.
            for attempt in range(3):
                if ticket < 0 or not _instantgs.mesh_overflowed(ticket):
                    return
                if attempt == 2:
                    raise RuntimeError("Mesh pair capacity exceeded after two retries")
                self.retries += 1
                ticket = submit(lane, camera, d, rgb)

        try:
            for i, (camera, d, rgb) in enumerate(cameras):
                # Stay below the native ring size even when replaying a camera.
                if len(pending) == 8:
                    retire()
                lane = i % len(self.streams)
                pending.append((lane, camera, d, rgb, submit(lane, camera, d, rgb)))
            while pending:
                retire()
        finally:
            for stream in self.streams:
                parent.wait_stream(stream)

    def __call__(self, i, *, out=None):
        if not 0 <= i < len(self.views):
            raise IndexError(f"Local view index {i} out of range")
        return self.state.render_geometry(self.views[i], out=out)


def _select_indices(indices, count):
    if indices is None:
        indices = 0
    if isinstance(indices, (int, np.integer)):
        if indices < 0:
            raise ValueError("The number of training views must be nonnegative")
        k = min(indices or count, count)
        indices = np.linspace(0, count - 1, k, dtype=int).tolist()
    else:
        indices = [operator.index(i) for i in indices]
    if not indices:
        raise ValueError("Select at least one training view")
    for i in indices:
        if not 0 <= i < count:
            raise IndexError(f"Training view index {i} outside [0, {count})")
    return indices


def _live_views(scene, box, indices):
    # Training shuffles rows. Restore COLMAP split order before subsampling.
    train = scene.train_cameras
    order = sorted(range(len(train.indices)), key=lambda i: train.cameras[i].image_name)
    chosen = [order[i] for i in _select_indices(indices, len(order))]
    rows = [train.indices[i] for i in chosen]
    poses = world_to_camera(train.rotations[rows], train.translations[rows], dtype=np.float32)
    views = [train.cameras[i] for i in chosen]
    cameras = []
    for view, row, pose in zip(views, rows, poses):
        h, w = view.resolution_key
        meta = train.info[row]
        cameras.append(dict(W=w, H=h, fx=fov2focal(meta.fov_x, w), fy=fov2focal(meta.fov_y, h),
                            world_to_camera=pose, name=meta.image_name))
    return scene.gaussians, scene.background, views, cameras, scene.cameras_extent, box


def _load_views(model_path, iteration, indices, live):
    if live is not None:
        return _live_views(*live, indices)
    model_path = Path(model_path)
    config = json.loads((model_path / CFG_ARGS_FILENAME).read_text())
    if iteration is None or iteration == -1:
        iteration = search_for_max_iteration(model_path)
    scene = read_colmap_scene_info(config["source_path"], config["images"], config["eval"],
                                   require_point_cloud=False)
    train = scene.train_cameras
    indices = _select_indices(indices, len(train.indices))
    rows = [train.indices[i] for i in indices]
    rotations = train.rotations[rows]
    translations = train.translations[rows]
    poses = world_to_camera(rotations, translations, dtype=np.float32)
    # Keep each image's actual dimensions, including when the downsampled
    # folder differs from COLMAP. Overlap header I/O with model loading.
    def dimensions(row):
        with Image.open(train.info[row].image_path) as header:
            return image_shape(header.size, config.get("resolution", -1))[1:]

    model = GaussianModel()
    with ThreadPoolExecutor(max_workers=min(12, len(rows))) as pool:
        sizes = pool.map(dimensions, rows)
        _, transforms = camera_upload.upload_camera_transforms(rotations, translations)
        model.load_ply(point_cloud_path(model_path, iteration))
        sizes = list(sizes)
    background = model.get_xyz.new_full((3,), float(config.get("white_background", False)))
    # Rendering only uses the pose and field of view. Share one empty target across all cameras.
    empty = torch.empty(0, dtype=torch.uint8, device=background.device)
    views, cameras = [], []
    for i, row, pose, transform, (h, w) in zip(indices, rows, poses, transforms, sizes):
        meta = train.info[row]
        tx, ty = math.tan(meta.fov_x / 2), math.tan(meta.fov_y / 2)
        views.append(Camera(i, h, w, *transform, tx, ty, empty, 0, empty))
        cameras.append(dict(W=w, H=h, fx=fov2focal(meta.fov_x, w), fy=fov2focal(meta.fov_y, h),
                            world_to_camera=pose, name=meta.image_name))
    return model, background, views, cameras, scene.radius, config.get("compact_box_mult", 1.0)


def native_views(model_path, iteration, indices, *, live=None, lanes=0):
    """Return (render_one, cameras) in the requested order of zero-based training indices.

    render_one(i) returns a contiguous float32 CUDA tensor [6,H,W] containing
    RGB in [0,1], expected camera Z, alpha and median camera Z. Both depths are
    zero for uncovered pixels. The principal point is ((W-1)/2, (H-1)/2).
    Use iteration=-1 for the latest checkpoint. An integer K selects up to K
    evenly spaced training views. Both 0 and None select the complete split.
    """
    model, background, views, cameras, radius, box = _load_views(model_path, iteration, indices, live)

    def create_state():
        return RenderState(model.gaussian_parameters, background, box, model.active_sh_degree, radius)

    return _NativeRenderer(model, views, create_state, lanes), cameras


@torch.no_grad()
def reference_views(model_path, iteration, indices, *, live=None):
    """Use the official diff_surfel_rasterization backend with the native_views interface."""
    from diff_surfel_rasterization import GaussianRasterizationSettings, rasterize_gaussians

    model, background, views, cameras, _, _ = _load_views(model_path, iteration, indices, live)
    # Call the same function as GaussianRasterizer.forward with the optional
    # inputs cached too, avoiding repeated allocation of empty CUDA tensors.
    xyz = model.get_xyz.contiguous()
    empty = xyz.new_empty((0,))
    inputs = dict(means3D=xyz, means2D=torch.zeros_like(xyz), sh=model.get_features.contiguous(),
                  colors_precomp=empty, opacities=model.get_opacity.contiguous(),
                  scales=model.get_scaling.contiguous(), rotations=model.get_rotation.contiguous(),
                  cov3Ds_precomp=empty)
    # The transposed perspective matrices match the official 2DGS convention.
    near, far = 0.01, 100.
    q = far / (far - near)
    projections = background.new_tensor([
        [[1 / v.tanfovx, 0, 0, 0], [0, 1 / v.tanfovy, 0, 0], [0, 0, q, 1], [0, 0, -near * q, 0]]
        for v in views])
    projected = torch.bmm(torch.stack([v.world_view_transform for v in views]), projections)
    settings = [
        GaussianRasterizationSettings(
            image_height=c["H"], image_width=c["W"], tanfovx=v.tanfovx, tanfovy=v.tanfovy,
            bg=background, scale_modifier=1., viewmatrix=v.world_view_transform, projmatrix=proj,
            sh_degree=model.active_sh_degree, campos=v.camera_center, prefiltered=False, debug=False)
        for v, c, proj in zip(views, cameras, projected.unbind())]

    @torch.no_grad()
    def render_one(i, *, out=None):
        if not 0 <= i < len(settings):
            raise IndexError(f"Local view index {i} out of range")
        camera = settings[i]
        if out is not None and (out.device != xyz.device or out.dtype != torch.float32
                                or out.shape != (6, camera.image_height, camera.image_width)
                                or not out.is_contiguous()):
            raise ValueError("out must be contiguous float32 [6,H,W] on the model device")
        rgb, _, aux = rasterize_gaussians(raster_settings=camera, **inputs)
        if aux.shape != (7, camera.image_height, camera.image_width):
            raise ValueError(f"Expected seven 2DGS auxiliary planes, got {aux.shape}")
        result = torch.cat((rgb, aux[:2], aux[5:6]), out=out)
        result[:3].clamp_(0., 1.)
        result[3].div_(result[4].clamp_min(1.e-8))
        return result

    return render_one, cameras
