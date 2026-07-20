from pathlib import Path
from typing import Dict, List, Optional, Tuple, TypedDict
from psdframe import Frame
from initializerdefs import (
    SceneSetup,
    ObjectSegmentations,
    InstanceMaskObjectsDef,
    Observations,
    ObservationFrame,
    runtime_start,
    runtime_stop,
)
import sam3d
from download_sam import get_sam_checkpoint
from segment_anything import build_sam, SamAutomaticMaskGenerator
from util import Voxelize, determine_table_instance_id, num_to_natural
import numpy as np
import open3d as o3d
import torch

import logging

logger = logging.getLogger("sam3d-segmenter")

logger.info("Downloading/Locating SAM checkpoint...")
sam_checkpoint = get_sam_checkpoint()
logger.info(f"Sam checkpoint in located at {sam_checkpoint}")

VOXEL_SIZE = 0.0035
TH = 50
PARTICLE_RADIUS = 0.007
CACHE_DIR = Path(__file__).parent / "cache"


class LabelledPcd(TypedDict):
    coord: np.ndarray
    color: np.ndarray
    group: np.ndarray
    color_names: List[str]


def get_pcd(
    frame: Frame,
    mask_generator: SamAutomaticMaskGenerator,
    workspace_voxels: Optional[o3d.geometry.VoxelGrid] = None,
) -> Tuple[LabelledPcd, np.ndarray]:
    assert frame.depth is not None, "Depth image is required to get point cloud"

    depth_img = frame.depth.cpu().numpy()
    color_image = frame.color.cpu().numpy()

    group_ids = sam3d.get_sam(color_image, mask_generator)

    # use open3d to create pointcloud from depth and col
    depth = o3d.geometry.Image(depth_img)
    color = o3d.geometry.Image((color_image * 255).astype(np.uint8))
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(color, depth, depth_scale=1.0, depth_trunc=200.0, convert_rgb_to_intensity=False)

    intrinsic = o3d.camera.PinholeCameraIntrinsic(frame.w, frame.h, frame.fl_x, frame.fl_y, frame.cx, frame.cy)
    extrinsic = frame.X_VW_opencv.cpu().numpy()
    pcd_color = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsic, extrinsic, project_valid_depth_only=True)

    unique_group_ids, group_id_counts = np.unique(group_ids, return_counts=True)
    count_dict = {g: c for g, c in zip(unique_group_ids, group_id_counts)}

    unique_valid_depth_group_ids, valid_depth_group_id_counts = np.unique(group_ids[depth_img > 0], return_counts=True)
    valid_depth_count_dict = {g: c for g, c in zip(unique_valid_depth_group_ids, valid_depth_group_id_counts)}

    group_ids = group_ids.astype(np.float32)
    group_ids = np.reshape(group_ids, (depth_img.shape[0], depth_img.shape[1], 1))
    groups = o3d.geometry.Image(group_ids)

    rgbd_groups = o3d.geometry.RGBDImage.create_from_color_and_depth(
        groups, depth, depth_scale=1.0, depth_trunc=200.0, convert_rgb_to_intensity=False
    )
    pcd_groups = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_groups, intrinsic, extrinsic, project_valid_depth_only=True)

    if workspace_voxels is not None:
        indicies = np.arange(len(pcd_groups.points))
        valid_mask = workspace_voxels.check_if_included(pcd_groups.points)
        unique_colors = np.unique(np.asarray(pcd_groups.colors)[:, 0])
        for color in unique_colors:
            color_mask = np.asarray(pcd_groups.colors)[:, 0] == color
            valid_color_mask = valid_mask & color_mask
            valid_points = np.count_nonzero(valid_color_mask)
            original_points = count_dict[color]  # np.count_nonzero(color_mask)
            # if less than 90% of the valid points are in the workspace,
            # or if less than 30% of the mask has valid depth remove the color
            if valid_points / valid_depth_count_dict[color] <= 0.5:
                valid_mask = valid_mask & ~color_mask

        pcd_groups = pcd_groups.select_by_index(indicies[valid_mask])
        pcd_color = pcd_color.select_by_index(indicies[valid_mask])

    save_dict = dict(
        coord=np.array(pcd_color.points),
        color=np.array(pcd_color.colors),
        group=np.array(pcd_groups.colors)[:, 0].astype(np.int16),
        color_names=[frame.name],
    )

    int_group_ids = np.reshape(group_ids, (depth_img.shape[0], depth_img.shape[1])).astype(np.int32)

    int_group_ids[~np.isin(int_group_ids, save_dict["group"])] = -1

    return save_dict, int_group_ids  # type: ignore


def get_dataset_frame_from_observation_frame(
    observation_frame: ObservationFrame,
) -> Frame:
    return Frame(
        id=observation_frame.id,
        name=observation_frame.name,
        color=torch.tensor(observation_frame.color).cuda(),
        X_WV=torch.tensor(observation_frame.X_WV),
        K=torch.tensor(observation_frame.K),
        depth=(torch.tensor(observation_frame.depth).cuda() if observation_frame.depth is not None else None),
    )


def seg_pcd(
    observations: Observations,
    mask_generator: SamAutomaticMaskGenerator,
    voxelize: Voxelize,
    workspace_voxels: Optional[o3d.geometry.VoxelGrid] = None,
) -> Tuple[LabelledPcd, Dict[str, np.ndarray], sam3d.ColorGroupInstanceMapping]:
    group_mapping = sam3d.ColorGroupInstanceMapping()

    instance_groups: Dict[str, np.ndarray] = {}

    pcd_list = []

    for obs_frame in observations.frames:
        frame = get_dataset_frame_from_observation_frame(obs_frame)
        pcd_dict, group_ids = get_pcd(frame, mask_generator=mask_generator, workspace_voxels=workspace_voxels)
        if len(pcd_dict["coord"]) == 0:
            continue
        color_names = pcd_dict["color_names"]
        pcd_dict: LabelledPcd = voxelize(pcd_dict)  # type: ignore
        pcd_dict["color_names"] = color_names  # voxelize trashes this member, so we add it afterwards
        pcd_list.append(pcd_dict)
        instance_groups[color_names[0]] = group_ids
        group_mapping.add_color_group_mapping(color_names[0], np.unique(group_ids).tolist())

    while len(pcd_list) != 1:
        print(f"Merging {len(pcd_list)} point clouds", flush=True)
        new_pcd_list = []
        for indice in sam3d.pairwise_indices(len(pcd_list)):
            # voxel_size in cal_2_scenes is actually the distance threshold for merging point groups
            # which is dependent on the depth error of the sensor, it is multiplied by 1.5 before use
            depth_error = 0.03  # 3cm depth error
            pcd_frame = sam3d.cal_2_scenes(
                pcd_list, indice, voxel_size=max(VOXEL_SIZE, depth_error / 1.5), voxelize=voxelize, group_mapping=group_mapping
            )
            if pcd_frame is not None:
                new_pcd_list.append(pcd_frame)
        pcd_list = new_pcd_list

    seg_dict = pcd_list[0]
    group_ids = sam3d.remove_small_group(seg_dict["group"], TH, group_mapping=group_mapping, color_names=seg_dict["color_names"])
    new_groups = num_to_natural(group_ids)
    seg_dict["group"] = new_groups

    group_mapping.map_groups(group_ids, new_groups, seg_dict["color_names"])

    # also return the masks
    group_mapping.apply_to_masks(instance_groups)

    return seg_dict, instance_groups, group_mapping


def _erode_voxel_grid_xy(voxel_grid: o3d.geometry.VoxelGrid, layers: int) -> o3d.geometry.VoxelGrid:
    if layers <= 0 or not voxel_grid.has_voxels():
        return voxel_grid

    voxel_indices = [tuple(int(idx) for idx in voxel.grid_index) for voxel in voxel_grid.get_voxels()]
    xy_occupied = {(x, y) for x, y, _ in voxel_indices}

    for _ in range(layers):
        if not xy_occupied:
            break
        prev_xy = xy_occupied
        xy_occupied = {
            (x, y) for (x, y) in prev_xy if ((x - 1, y) in prev_xy and (x + 1, y) in prev_xy and (x, y - 1) in prev_xy and (x, y + 1) in prev_xy)
        }

    for voxel_index in voxel_indices:
        if (voxel_index[0], voxel_index[1]) not in xy_occupied:
            voxel_grid.remove_voxel(voxel_index)

    return voxel_grid


def get_workspace_voxels(scene: SceneSetup, shrink_xy_m: float = 0.04) -> o3d.geometry.VoxelGrid:
    table_xyz = scene.ground_gaussians.xyz  # ground_gaussians.xyz

    table_plane = scene.ground_plane
    table_normal = np.array([table_plane[0], table_plane[1], table_plane[2]])
    table_pcd_extruded = np.array(table_xyz).copy()

    DESIRED_HEIGHT = 1.0
    BELOW_TABLE_HEIGHT = 0.10
    VOXEL_SIZE = 0.02
    iters = int(np.ceil(DESIRED_HEIGHT / VOXEL_SIZE))
    for i in range(iters):
        new_points = table_xyz + table_normal * VOXEL_SIZE * i
        table_pcd_extruded = np.append(table_pcd_extruded, new_points, axis=0)

    below_table_iters = int(np.ceil(BELOW_TABLE_HEIGHT / VOXEL_SIZE))
    for i in range(below_table_iters):
        table_pcd_extruded = np.append(table_pcd_extruded, table_xyz - table_normal * VOXEL_SIZE * (i + 1), axis=0)

    table_pcd_extruded = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(table_pcd_extruded))

    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(table_pcd_extruded, VOXEL_SIZE)

    layers = max(0, int(np.round(shrink_xy_m / voxel_grid.voxel_size)))
    return _erode_voxel_grid_xy(voxel_grid, layers)



def initialize_scene(dataset: Observations, scene: SceneSetup) -> ObjectSegmentations:
    mask_generator = SamAutomaticMaskGenerator(
        build_sam(checkpoint=sam_checkpoint).to(device="cuda"), points_per_side=64, pred_iou_thresh=0.7, crop_n_layers=0
    )
    _rt = runtime_start("sam3d", scene=dataset.id, n_frames=len(dataset.frames))
    voxelize = Voxelize(voxel_size=VOXEL_SIZE, mode="train", keys=("coord", "color", "group"))
    assert dataset.id is not None

    workspace_voxels = get_workspace_voxels(scene)
    segmented_cloud, instance_groups, _ = seg_pcd(
        dataset, mask_generator, voxelize, workspace_voxels=workspace_voxels
    )

    # only keep segments that are in the cloud.
    group_ids = np.unique(segmented_cloud["group"])
    logger.info(f"Segmented cloud has {len(np.unique(segmented_cloud['group']))} unique groups - {np.unique(segmented_cloud['group'])}")

    # and in enough frames.
    min_frame_count = 3 
    frame_counts_by_group_id = {k: 0 for k in group_ids}
    for group_id in frame_counts_by_group_id.keys():
        for k, v in instance_groups.items():
            if np.count_nonzero(v == group_id) > 0:
                frame_counts_by_group_id[group_id] += 1

    valid_group_ids = np.array([k for k, v in frame_counts_by_group_id.items() if v >= min_frame_count])

    logger.info(f"those which are in {min_frame_count} or more frames: {valid_group_ids}")

    for k, v in instance_groups.items():
        instance_groups[k][~np.isin(v, valid_group_ids)] = -1

    frames = [get_dataset_frame_from_observation_frame(f) for f in dataset.frames]

    table_instance_id = determine_table_instance_id(frames, instance_groups, scene.ground_plane, valid_group_ids)
    logger.info(f"Table instance id: {table_instance_id}")

    valid_group_ids = valid_group_ids[valid_group_ids != table_instance_id]
    for k, v in instance_groups.items():
        instance_groups[k][~np.isin(v, valid_group_ids)] = -1

    frame_ids = []
    masks = []

    for camera_name, mask in instance_groups.items():
        frame_ids.append(next(frame.id for frame in dataset.frames if frame.name == camera_name))
        # sam3d uses -1 for no segment while we expect 0, so we need to add 1 to all groups
        masks.append(mask + 1)

    instance_masks = InstanceMaskObjectsDef(frame_ids=frame_ids, pixel_object_ids=masks)

    logger.info(f"Initialized {len(valid_group_ids)} objects")
    runtime_stop(_rt)
    return ObjectSegmentations(object_segmentations=instance_masks)
