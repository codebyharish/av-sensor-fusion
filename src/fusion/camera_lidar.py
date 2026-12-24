"""Late fusion of camera and LiDAR boxes for one sample.

A box is a dictionary in the nuScenes submission format. Both detectors already give
boxes in the global map frame, so no coordinate change is needed here.
"""
import numpy as np


def match_boxes(lidar_boxes, camera_boxes, max_distance):
    """Pair boxes of the same class by distance between centres, seen from above.

    The most confident LiDAR box chooses first and takes the nearest free camera box.
    Returns {lidar index: camera index}.
    """
    pairs, used = {}, set()
    if not lidar_boxes or not camera_boxes:
        return pairs
    lidar_xy = np.array([b["translation"][:2] for b in lidar_boxes])
    camera_xy = np.array([b["translation"][:2] for b in camera_boxes])
    distance = np.linalg.norm(lidar_xy[:, None] - camera_xy[None], axis=2)

    lidar_class = np.array([b["detection_name"] for b in lidar_boxes])
    camera_class = np.array([b["detection_name"] for b in camera_boxes])
    distance[lidar_class[:, None] != camera_class[None]] = np.inf

    by_confidence = sorted(range(len(lidar_boxes)), key=lambda i: -lidar_boxes[i]["detection_score"])
    for i in by_confidence:
        for j in np.argsort(distance[i]):
            if distance[i, j] > max_distance:
                break
            if j not in used:
                pairs[i] = int(j)
                used.add(j)
                break
    return pairs


def combine_scores(a, b):
    """Chance that at least one is right, if both were independent: 0.6 and 0.5 give 0.8."""
    return 1 - (1 - a) * (1 - b)


def fuse(lidar_boxes, camera_boxes, config):
    """Merge matched boxes and keep the unmatched ones.

    Matched: LiDAR position, size and velocity, with a raised score.
    LiDAR only: unchanged. Camera only: kept with a lowered score.
    """
    weight = config["camera_weight"]
    pairs = match_boxes(lidar_boxes, camera_boxes, config["match_distance_m"])
    fused = []
    for i, box in enumerate(lidar_boxes):
        score = box["detection_score"]
        if i in pairs:
            score = combine_scores(score, weight * camera_boxes[pairs[i]]["detection_score"])
        fused.append({**box, "detection_score": score})

    matched_camera = set(pairs.values())
    for j, box in enumerate(camera_boxes):
        if j not in matched_camera:
            fused.append({**box, "detection_score": weight * box["detection_score"]})
    return fused
