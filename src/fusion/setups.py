"""The six sensor setups. A failed sensor is simply left out before fusion."""
import json
from pathlib import Path

from src.fusion.camera_lidar import fuse
from src.fusion.radar import add_radar

SETUPS = {
    "camera": {"camera"},
    "lidar": {"lidar"},
    "camera+lidar": {"camera", "lidar"},
    "camera+radar": {"camera", "radar"},
    "lidar+radar": {"lidar", "radar"},
    "camera+lidar+radar": {"camera", "lidar", "radar"},
}
MAX_BOXES = 500  # official limit per sample


def load_config(path="configs/fusion.json"):
    return json.loads(Path(path).read_text())


def detect(sensors, camera_boxes, lidar_boxes, radar, config):
    """Boxes for one sample, using only the working sensors."""
    if {"camera", "lidar"} <= sensors:
        boxes = fuse(lidar_boxes, camera_boxes, config)
    elif "lidar" in sensors:
        boxes = lidar_boxes
    elif "camera" in sensors:
        boxes = camera_boxes
    else:
        boxes = []  # radar alone cannot make boxes: we have no radar detector
    if "radar" in sensors:
        boxes = add_radar(boxes, radar, config)
    return sorted(boxes, key=lambda b: -b["detection_score"])[:MAX_BOXES]


def submission(sensors, results):
    """Wrap results in the official file format."""
    names = ("camera", "lidar", "radar", "map", "external")
    return {"meta": {f"use_{name}": name in sensors for name in names}, "results": results}
