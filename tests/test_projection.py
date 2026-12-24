"""Check our projection maths, by hand and against the official devkit."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from src.projection import camera_to_pixels, project_to_image, to_child_frame, to_parent_frame

TURN_LEFT_90 = {"rotation": [np.sqrt(0.5), 0, 0, np.sqrt(0.5)], "translation": [10, 0, 0]}


def test_known_move():
    # One metre ahead, turned 90 degrees left, then shifted 10 m in x.
    moved = to_parent_frame(np.array([[1.0], [0.0], [0.0]]), TURN_LEFT_90)
    np.testing.assert_allclose(moved.ravel(), [10, 1, 0], atol=1e-9)


def test_there_and_back_gives_same_points():
    points = np.random.default_rng(0).normal(size=(3, 50))
    back = to_child_frame(to_parent_frame(points, TURN_LEFT_90), TURN_LEFT_90)
    np.testing.assert_allclose(back, points, atol=1e-9)


def test_point_straight_ahead_lands_on_image_centre():
    intrinsic = [[1000, 0, 800], [0, 1000, 450], [0, 0, 1]]
    pixel = camera_to_pixels(np.array([[0.0], [0.0], [20.0]]), intrinsic)
    np.testing.assert_allclose(pixel.ravel(), [800, 450])


def assert_same_points(points, others, width=1600, height=900):
    """Every point away from the border must have a partner in the other set."""
    x, y = points
    away_from_border = (x > 2) & (x < width - 2) & (y > 2) & (y < height - 2)
    distance, _ = cKDTree(others.T).query(points[:, away_from_border].T)
    assert len(distance) > 1000
    assert distance.max() < 0.25


@pytest.mark.skipif(not Path("data/nuscenes/v1.0-mini").exists(), reason="nuScenes mini not downloaded")
def test_matches_official_devkit():
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.data_classes import LidarPointCloud

    nusc = NuScenes(version="v1.0-mini", dataroot="data/nuscenes", verbose=False)
    for scene in nusc.scene:
        data = nusc.get("sample", scene["first_sample_token"])["data"]
        for camera in ("CAM_FRONT", "CAM_BACK_LEFT"):
            cloud = LidarPointCloud.from_file(nusc.get_sample_data_path(data["LIDAR_TOP"]))
            ours, _ = project_to_image(nusc, cloud.points[:3], data["LIDAR_TOP"], data[camera])
            official = nusc.explorer.map_pointcloud_to_image(data["LIDAR_TOP"], data[camera])[0][:2]

            # The devkit uses 32-bit numbers, so allow a quarter of a pixel, and ignore
            # points on the image border, which rounding can push in or out.
            assert_same_points(ours, official)
            assert_same_points(official, ours)
