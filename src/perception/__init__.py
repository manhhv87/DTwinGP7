"""
perception: vision pipeline from the D455 camera through YOLOv8-seg to the 3D object pose.

Public API:
    D455Camera, MockCamera
    ObjectDetector, MockDetector, Detection
    PoseExtractor + postprocess helpers
    PerceptionNode
"""
from .camera import D455Camera, MockCamera
from .depth_modes import DEPTH_MODES, TablePlane, ray_plane_depth, resolve_size
from .detector import DEFAULT_CLASS_NAMES, Detection, MockDetector, ObjectDetector
from .perception_node import PerceptionNode
from .postprocess import (
    PoseExtractor,
    deproject_pixel,
    mask_centroid,
    mask_pca_yaw,
    masked_depth,
    resize_mask,
    z_from_ground_plane,
)

__all__ = [
    "D455Camera",
    "MockCamera",
    "ObjectDetector",
    "MockDetector",
    "Detection",
    "DEFAULT_CLASS_NAMES",
    "PerceptionNode",
    "PoseExtractor",
    "mask_centroid",
    "mask_pca_yaw",
    "masked_depth",
    "resize_mask",
    "deproject_pixel",
    "z_from_ground_plane",
    "DEPTH_MODES",
    "TablePlane",
    "ray_plane_depth",
    "resolve_size",
]
