"""Use radar points as supporting evidence for boxes, and to refine their velocity.

Radar only measures speed towards or away from the sensor (radial speed), so we only
correct that part of a box's velocity and leave the sideways part alone.
"""
import numpy as np
import pyarrow.dataset as ds
from pyquaternion import Quaternion

from src.fusion.camera_lidar import combine_scores
from src.projection import sensor_to_global

# Radar sees metal well. Pedestrians, cones and barriers are left out on purpose.
RADAR_CLASSES = {"car", "truck", "bus", "trailer", "construction_vehicle", "motorcycle", "bicycle"}


def load_radar(nusc, parquet="data/parquet/mini/radar"):
    """Read our Phase 2 radar table and move every point to the global frame.

    Returns {sample_token: {"xy", "direction", "speed"}}, one row per radar point.
    """
    table = ds.dataset(parquet).to_table(
        columns=["sample_token", "channel", "x", "y", "z", "vx_comp", "vy_comp"]).to_pandas()
    parts = {}
    for (sample_token, channel), rows in table.groupby(["sample_token", "channel"]):
        sensor_token = nusc.get("sample", sample_token)["data"][channel]
        points = rows[["x", "y", "z"]].to_numpy("float64").T
        velocity = np.vstack([rows[["vx_comp", "vy_comp"]].to_numpy("float64").T, np.zeros(len(rows))])

        start = sensor_to_global(nusc, points, sensor_token)[:2]
        # Where the point would be one second later; the difference is its global velocity.
        velocity = sensor_to_global(nusc, points + velocity, sensor_token)[:2] - start
        sensor = sensor_to_global(nusc, np.zeros((3, 1)), sensor_token)[:2]
        direction = (start - sensor) / np.linalg.norm(start - sensor, axis=0)
        speed = (velocity * direction).sum(axis=0)  # positive = moving away from the radar
        parts.setdefault(sample_token, []).append((start.T, direction.T, speed))
    return {
        token: {name: np.concatenate([p[i] for p in found])
                for i, name in enumerate(("xy", "direction", "speed"))}
        for token, found in parts.items()
    }


def points_in_box(points_xy, box, margin):
    """Which points lie inside the box seen from above, allowing a small margin."""
    yaw = Quaternion(box["rotation"]).yaw_pitch_roll[0]
    offset = points_xy - np.array(box["translation"][:2])
    along = offset @ np.array([np.cos(yaw), np.sin(yaw)])
    across = offset @ np.array([-np.sin(yaw), np.cos(yaw)])
    width, length = box["size"][:2]
    return (np.abs(along) <= length / 2 + margin) & (np.abs(across) <= width / 2 + margin)


def refine_velocity(velocity, direction, radar_speed, weight):
    """Move the radial part of the velocity towards the radar's measurement."""
    velocity = np.array(velocity, dtype=float)
    radial_speed = velocity @ direction
    return velocity + weight * (radar_speed - radial_speed) * direction


def add_radar(boxes, radar, config):
    """Raise the score and refine the velocity of boxes that contain radar points."""
    if radar is None:
        return boxes
    result = []
    for box in boxes:
        inside = np.zeros(len(radar["xy"]), dtype=bool)
        if box["detection_name"] in RADAR_CLASSES:
            inside = points_in_box(radar["xy"], box, config["radar_margin_m"])
        if not inside.any():
            result.append(box)
            continue

        # Use the point with the middle speed, so one odd reading has little effect.
        chosen = np.flatnonzero(inside)
        chosen = chosen[np.argsort(radar["speed"][chosen])[len(chosen) // 2]]
        # The camera model gives no velocity at all (exactly zero), so trust radar fully there.
        no_velocity = not np.any(box["velocity"])
        weight = 1.0 if no_velocity else config["radar_velocity_weight"]
        velocity = refine_velocity(box["velocity"], radar["direction"][chosen],
                                   radar["speed"][chosen], weight)
        result.append({
            **box,
            "detection_score": combine_scores(box["detection_score"], config["radar_bonus"]),
            "velocity": velocity.tolist(),
        })
    return result
