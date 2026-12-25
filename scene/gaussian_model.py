# Modified for Instant2DGS. See NOTICE for upstream attribution.
import math
import os
import numpy as np
import torch
from utils.graphics_utils import BasicPointCloud
from utils.ply_utils import PLY_TYPES, VERTEX_ELEMENT, write_ply
from utils.disk_ply import SH_REST_EXPONENT, disk_attributes, read_disk_ply
from instantgs import SH_REST_VALUES, ActiveShDegree, gaussian_model


class GaussianModel:
    sh_rest_exponent = SH_REST_EXPONENT

    def __init__(self):
        self.active_sh_degree_ref = ActiveShDegree(0)
        self.max_sh_degree = 3

    @property
    def get_xyz(self):
        return self.gaussian_parameters.xyz

    @property
    def get_scaling(self):
        return torch.exp(self.gaussian_parameters.scaling[:, :2])

    @property
    def get_rotation(self):
        return torch.nn.functional.normalize(self.gaussian_parameters.rotation)

    @property
    def get_opacity(self):
        return torch.sigmoid(self.gaussian_parameters.opacity)

    @property
    def get_features_dc(self):
        return self.gaussian_parameters.dc

    @property
    def get_features_rest(self):
        return gaussian_model.features(self.gaussian_parameters, include_dc=False)

    @property
    def get_features(self):
        return gaussian_model.features(self.gaussian_parameters, include_dc=True)

    def get_covariance(self, scaling_modifier=1):
        return gaussian_model.covariance(self.gaussian_parameters, scaling_modifier)

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float, pcd_init_opacity):
        self.spatial_lr_scale = spatial_lr_scale
        points = torch.from_numpy(np.ascontiguousarray(pcd.points, dtype=np.float32))
        colors = torch.from_numpy(np.ascontiguousarray(pcd.colors, dtype=np.float32))
        print("Number of points at initialisation : ", points.shape[0])
        self.gaussian_parameters = gaussian_model.point_cloud_parameters(
            points, colors, opacity=float(pcd_init_opacity), sh_c0=0.5 / math.sqrt(math.pi))

    def setup_training(self, training_args, schedule, initial_points, initial_capacity):
        steps = np.arange(training_args.iterations + 1, dtype=np.float64)

        def lr_steps(lr_init, lr_final):
            lr = get_expon_lr_func(lr_init, lr_final, training_args.iterations)
            return np.broadcast_to(lr(steps), steps.shape).tolist()

        events = schedule.density_iterations.values()
        structure = any(event.structure_densify for event in events)
        densification = structure or any(event.long_axis_split for event in events)
        self.training_storage = gaussian_model.create_training_storage(
            self.gaussian_parameters, training_args, structure=structure, densification=densification,
            initial_capacity=initial_capacity,
            xyz_lr=lr_steps(training_args.position_lr_init * self.spatial_lr_scale,
                            training_args.position_lr_final * self.spatial_lr_scale),
            scaling_lr=lr_steps(training_args.scaling_lr_init, training_args.scaling_lr_final),
            rotation_lr=lr_steps(training_args.rotation_lr_init, training_args.rotation_lr_final))
        self.training_storage.add_initial_gaussians(
            self.active_sh_degree, sample_bbox_faces=not training_args.no_sample_bbox_faces,
            points=torch.from_numpy(np.asarray(initial_points.T, dtype=np.float32)))

    def release_training_storage(self):
        del self.training_storage

    def construct_list_of_attributes(self):
        return disk_attributes(SH_REST_VALUES)

    def save_ply(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # SH-rest PLY properties store int8 codes with one power-of-two exponent per 32 vertices.
        groups = self.construct_list_of_attributes()
        rest = groups[2]
        vertex_dtype = np.dtype([(name, PLY_TYPES["char" if group is rest else "float"])
                                 for group in groups for name in group])
        vertex_bytes, exponent_bytes = gaussian_model.pack_model_ply(self.gaussian_parameters, vertex_dtype.itemsize)
        vertex = vertex_bytes.numpy().reshape(-1).view(vertex_dtype)
        exponent_dtype = np.dtype([(name, PLY_TYPES["char"]) for name in rest])
        exponent = exponent_bytes.numpy().reshape(-1).view(exponent_dtype)
        write_ply(path, [(VERTEX_ELEMENT, vertex), (self.sh_rest_exponent, exponent)])

    def load_ply(self, path):
        vertex, columns, exponents, offsets = read_disk_ply(path, SH_REST_VALUES)
        properties = [(indices, torch.float32 if dtype == "<f4" else torch.int8) for indices, dtype in columns]
        self.gaussian_parameters = gaussian_model.load_model_ply(
            vertex, properties, exponents, offsets, os.fspath(path), self.sh_rest_exponent)
        self.active_sh_degree_ref = ActiveShDegree(self.max_sh_degree)

    @property
    def active_sh_degree(self):
        return self.active_sh_degree_ref.value


def get_expon_lr_func(lr_init, lr_final, max_steps):
    if lr_init == lr_final:
        return lambda step: lr_init
    log_init, log_final = np.log(lr_init), np.log(lr_final)

    def lr_at(step):
        t = step / max_steps
        return np.exp(log_init * (1 - t) + log_final * t)

    return lr_at
