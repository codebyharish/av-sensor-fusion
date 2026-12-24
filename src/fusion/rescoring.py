"""Phase 8: learn how far to trust each fused box.

The boxes are exactly the same as in rule-based fusion. Only their scores change.
"""
import numpy as np
from nuscenes.eval.common.config import config_factory
from sklearn.ensemble import HistGradientBoostingClassifier

from src.fusion.camera_lidar import fuse, match_boxes
from src.fusion.setups import MAX_BOXES

CLASSES = list(config_factory("detection_cvpr_2019").class_names)
FEATURES = ["rule_score", "lidar_score", "camera_score", "match_distance", "object_class",
            "distance_from_car", "width", "length", "height", "speed"]


def describe(lidar_boxes, camera_boxes, car_xy, config):
    """Return the fused boxes and one row of clues for each. NaN means "not available"."""
    boxes = fuse(lidar_boxes, camera_boxes, config)
    pairs = match_boxes(lidar_boxes, camera_boxes, config["match_distance_m"])
    matched = set(pairs.values())
    camera_only = [b for j, b in enumerate(camera_boxes) if j not in matched]

    # Same order as fuse(): every LiDAR box first, then the unmatched camera boxes.
    rows = []
    for i, box in enumerate(lidar_boxes):
        partner = camera_boxes[pairs[i]] if i in pairs else None
        gap = np.subtract(box["translation"][:2], partner["translation"][:2]) if partner else [np.nan] * 2
        rows.append([box["detection_score"], partner["detection_score"] if partner else np.nan,
                     np.hypot(*gap), np.hypot(*box["velocity"][:2])])
    rows += [[np.nan, box["detection_score"], np.nan, np.nan] for box in camera_only]

    table = [
        [box["detection_score"], lidar, camera, gap, CLASSES.index(box["detection_name"]),
         np.hypot(*np.subtract(box["translation"][:2], car_xy)), *box["size"], speed]
        for box, (lidar, camera, gap, speed) in zip(boxes, rows)
    ]
    return boxes, np.array(table, dtype="float32").reshape(-1, len(FEATURES))


def new_model():
    """Many small decision trees, each one correcting the mistakes of those before it."""
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=100,
        categorical_features=[FEATURES.index("object_class")], random_state=0)


def rescore(model, lidar_boxes, camera_boxes, car_xy, config):
    """Fuse one sample, replacing each score by the learned chance that the box is real."""
    boxes, table = describe(lidar_boxes, camera_boxes, car_xy, config)
    if not boxes:
        return []
    chances = model.predict_proba(table)[:, 1]
    boxes = [{**b, "detection_score": float(c)} for b, c in zip(boxes, chances)]
    return sorted(boxes, key=lambda b: -b["detection_score"])[:MAX_BOXES]
