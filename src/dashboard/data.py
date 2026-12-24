"""Load one moment of a mini scene, and work out what was found, missed or imagined."""
import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion

from src.fusion.camera_lidar import match_boxes
from src.fusion.radar import RADAR_CLASSES, points_in_box
from src.fusion.setups import SETUPS, detect
from src.projection import camera_to_pixels, global_to_camera, to_child_frame, to_parent_frame

MAX_RANGE = 50  # metres shown and counted around the car
FOUND_DISTANCE = 2.0  # a real object counts as found if a box of its class is this close
CAMERAS = {
    "CAM_FRONT_LEFT": "Front left", "CAM_FRONT": "Front", "CAM_FRONT_RIGHT": "Front right",
    "CAM_BACK_LEFT": "Back left", "CAM_BACK": "Back", "CAM_BACK_RIGHT": "Back right",
}


def scene_samples(nusc, scene):
    """All labelled moments of a scene, in order."""
    samples, token = [], scene["first_sample_token"]
    while token:
        samples.append(nusc.get("sample", token))
        token = samples[-1]["next"]
    return samples


def car_pose(nusc, sample):
    lidar = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    return nusc.get("ego_pose", lidar["ego_pose_token"])


def to_car_frame(points_xy, pose):
    """Global (N, 2) positions to the car's frame: x forward, y left."""
    points = np.column_stack([points_xy, np.zeros(len(points_xy))]).T
    return to_child_frame(points, pose)[:2].T


def load_lidar(nusc, scene_name, sample):
    """LiDAR points of one moment from our Parquet table, in the car's frame.

    Road-surface points are dropped, so what is left shows things standing on the road.
    """
    table = ds.dataset("data/parquet/mini/lidar", partitioning="hive").to_table(
        columns=["x", "y", "z"],
        filter=(pc.field("scene_name") == scene_name) & (pc.field("sample_token") == sample["token"]))
    points = np.vstack([table[c].to_numpy() for c in ("x", "y", "z")]).astype("float64")
    record = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    points = to_parent_frame(points, nusc.get("calibrated_sensor", record["calibrated_sensor_token"]))
    near = (np.abs(points[:2]) < MAX_RANGE).all(axis=0)
    above_road = (points[2] > 0.3) & (points[2] < 4)
    not_our_car = (np.abs(points[0]) > 4) | (np.abs(points[1]) > 1.5)
    return points[:2, near & above_road & not_our_car].T


def true_boxes(nusc, sample):
    """Labelled objects of the 10 scored classes that at least one sensor point touched."""
    boxes = []
    for token in sample["anns"]:
        a = nusc.get("sample_annotation", token)
        name = category_to_detection_name(a["category_name"])
        if name and a["num_lidar_pts"] + a["num_radar_pts"] > 0:
            boxes.append({"translation": a["translation"], "size": a["size"], "rotation": a["rotation"],
                          "velocity": np.nan_to_num(nusc.box_velocity(token)[:2]).tolist(),
                          "detection_name": name, "detection_score": 1.0})
    return boxes


def near_car(boxes, pose):
    car = np.array(pose["translation"][:2])
    return [b for b in boxes if np.linalg.norm(np.array(b["translation"][:2]) - car) < MAX_RANGE]


def corners(box):
    """The 8 corners of a box in the global frame, shape (3, 8)."""
    return Box(box["translation"], box["size"], Quaternion(box["rotation"])).corners()


def pixels_in(nusc, sample, camera, box):
    """The 8 corners as pixels in one photo, or None if the box centre is not in the photo."""
    token = sample["data"][camera]
    record = nusc.get("sample_data", token)
    intrinsic = nusc.get("calibrated_sensor", record["calibrated_sensor_token"])["camera_intrinsic"]
    points = global_to_camera(nusc, np.column_stack([corners(box), box["translation"]]), token)
    if points[2].min() < 0.5:  # touches the camera or is behind it
        return None
    pixels = camera_to_pixels(points, intrinsic)
    x, y = pixels[:, 8]
    if not (0 <= x < record["width"] and 0 <= y < record["height"]):
        return None
    return pixels[:, :8]


def seen_by(box, sensors, camera_boxes, lidar_boxes, radar_points, config):
    """Which working sensors contributed to this detection."""
    names = []
    from_lidar = [i for i, b in enumerate(lidar_boxes) if b["translation"] == box["translation"]]
    if "lidar" in sensors and from_lidar:
        names.append("LiDAR")
        if "camera" in sensors and from_lidar[0] in match_boxes(
                lidar_boxes, camera_boxes, config["match_distance_m"]):
            names.append("camera")
    else:
        names.append("camera")
    if radar_points is not None and box["detection_name"] in RADAR_CLASSES:
        if points_in_box(radar_points["xy"], box, config["radar_margin_m"]).any():
            names.append("radar")
    return names


def compare(detections, truth, pose, in_photo):
    """Sort everything into found, missed and false alarm, and number it.

    Objects in the photo get the first numbers, nearest first. `in_photo` tests one box.
    """
    pairs = match_boxes(detections, truth, FOUND_DISTANCE)
    objects = [{"status": "found" if i in pairs else "false", "box": b} for i, b in enumerate(detections)]
    matched = set(pairs.values())
    objects += [{"status": "missed", "box": b} for j, b in enumerate(truth) if j not in matched]
    for item in objects:
        box = item["box"]
        item["name"] = box["detection_name"].replace("_", " ")
        item["place"] = to_car_frame(np.array([box["translation"][:2]]), pose)[0]
        item["distance"] = float(np.linalg.norm(item["place"]))
        item["in_photo"] = in_photo(box)
        item["speed"] = float(np.linalg.norm(box["velocity"]))
    objects.sort(key=lambda item: (not item["in_photo"], item["distance"]))
    for number, item in enumerate(objects, start=1):
        item["number"] = number
    return objects


def found_by_each_setup(camera_boxes, lidar_boxes, radar_points, truth, pose, min_score, config):
    """How many real objects every sensor combination finds at this moment."""
    counts = {}
    for name, sensors in SETUPS.items():
        boxes = detect(sensors, camera_boxes, lidar_boxes, radar_points, config)
        boxes = near_car([b for b in boxes if b["detection_score"] >= min_score], pose)
        counts[name] = len(match_boxes(boxes, truth, FOUND_DISTANCE))
    return counts


def best_camera(nusc, sample, box):
    """The camera that shows this object nearest to the middle of its photo."""
    best, best_offset = None, np.inf
    for camera in CAMERAS:
        pixels = pixels_in(nusc, sample, camera, box)
        if pixels is not None and abs(pixels[0].mean() - 800) < best_offset:
            best, best_offset = camera, abs(pixels[0].mean() - 800)
    return best


def camera_wedge(nusc, sample, camera):
    """Outline of the area one photo covers, in the car's frame."""
    record = nusc.get("sample_data", sample["data"][camera])
    mounting = nusc.get("calibrated_sensor", record["calibrated_sensor_token"])
    start = np.array(mounting["translation"][:2])
    forward = Quaternion(mounting["rotation"]).rotation_matrix @ [0, 0, 1]
    middle = np.arctan2(forward[1], forward[0])
    half = np.arctan(record["width"] / 2 / mounting["camera_intrinsic"][0][0])
    angles = np.linspace(middle - half, middle + half, 30)
    arc = start + MAX_RANGE * np.column_stack([np.cos(angles), np.sin(angles)])
    return np.vstack([start, arc, start])
