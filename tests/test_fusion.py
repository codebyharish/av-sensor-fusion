"""Hand-checked examples for matching, score fusion and radar support."""
import copy

import numpy as np
import pytest

from src.fusion.camera_lidar import combine_scores, fuse, match_boxes
from src.fusion.radar import add_radar, points_in_box, refine_velocity
from src.fusion.setups import SETUPS, detect

CONFIG = {"match_distance_m": 2.0, "camera_weight": 0.5, "radar_margin_m": 0.5,
          "radar_bonus": 0.1, "radar_velocity_weight": 0.5}


def box(x, y, name="car", score=0.6, velocity=(0.0, 0.0), rotation=(1, 0, 0, 0)):
    return {"sample_token": "s", "translation": [x, y, 0], "size": [2, 4, 1.5],  # width, length, height
            "rotation": list(rotation), "velocity": list(velocity), "detection_name": name,
            "detection_score": score, "attribute_name": ""}


def radar(*points):
    """Each point is (x, y, direction, speed)."""
    return {"xy": np.array([p[:2] for p in points], float),
            "direction": np.array([p[2] for p in points], float),
            "speed": np.array([p[3] for p in points], float)}


def test_match_picks_nearest_box_of_same_class():
    camera = [box(1.5, 0), box(1, 0), box(0.1, 0, name="truck")]
    assert match_boxes([box(0, 0)], camera, 2.0) == {0: 1}


def test_no_match_beyond_the_limit_or_with_no_boxes():
    assert match_boxes([box(0, 0)], [box(2.1, 0)], 2.0) == {}
    assert match_boxes([], [box(0, 0)], 2.0) == {}


def test_each_camera_box_is_used_once_and_confident_box_goes_first():
    lidar = [box(0, 0, score=0.3), box(0.5, 0, score=0.9)]
    assert match_boxes(lidar, [box(0.1, 0)], 2.0) == {1: 0}


def test_fuse_merges_matches_and_keeps_the_rest():
    lidar = [box(0, 0, score=0.6), box(50, 0, score=0.4)]
    camera = [box(1, 0, score=1.0), box(-50, 0, score=0.8)]
    merged, lidar_only, camera_only = fuse(lidar, camera, CONFIG)
    assert merged["translation"] == [0, 0, 0]  # LiDAR position wins
    assert merged["detection_score"] == pytest.approx(0.8)  # 1 - 0.4 * 0.5
    assert lidar_only["detection_score"] == pytest.approx(0.4)
    assert camera_only["detection_score"] == pytest.approx(0.4)  # 0.5 * 0.8


def test_combined_score_never_leaves_0_to_1():
    assert combine_scores(1.0, 0.5) == 1.0
    assert combine_scores(0.0, 0.0) == 0.0


def test_points_in_turned_box():
    # Turned 90 degrees, the 4 m length runs along y.
    turned = box(0, 0, rotation=(np.sqrt(0.5), 0, 0, np.sqrt(0.5)))
    inside = points_in_box(np.array([[0, 1.9], [1.9, 0]]), turned, margin=0)
    assert inside.tolist() == [True, False]


def test_radar_changes_only_the_radial_velocity():
    # Radar looks along x and measures 10 m/s; the sideways 3 m/s must stay.
    np.testing.assert_allclose(refine_velocity([6, 3], np.array([1, 0]), 10, 0.5), [8, 3])


def test_radar_support():
    boxes = [box(20, 0, score=0.5), box(40, 0), box(20, 0, name="pedestrian")]
    before = copy.deepcopy(boxes)
    supported, empty, pedestrian = add_radar(boxes, radar((19, 0, (1, 0), 7.0)), CONFIG)
    assert supported["velocity"] == [7.0, 0.0]  # the box had no velocity, so radar fills it in
    assert supported["detection_score"] == pytest.approx(0.55)
    assert empty == before[1] and pedestrian == before[2]
    assert boxes == before  # inputs are not changed


def test_every_setup_uses_only_its_own_sensors():
    camera, lidar = [box(0, 0, score=0.9)], [box(100, 0, score=0.8)]
    points = radar((0, 0, (1, 0), 5.0), (100, 0, (1, 0), 5.0))
    for name, sensors in SETUPS.items():
        found = detect(sensors, camera, lidar, points, CONFIG)
        assert {b["translation"][0] for b in found} == {
            x for sensor, x in (("camera", 0), ("lidar", 100)) if sensor in sensors}, name
        assert any(b["velocity"][0] for b in found) == ("radar" in sensors), name
