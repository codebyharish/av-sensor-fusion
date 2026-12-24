"""Move 3D points from a sensor (LiDAR or radar) onto a camera image.

The path is: sensor -> car (ego) -> global map -> car at photo time -> camera -> pixel.
We go through the global map because the car moves between the LiDAR scan and the photo.
Points are always arrays of shape (3, N): one column per point.
"""
import numpy as np
from pyquaternion import Quaternion


def to_parent_frame(points, pose):
    """Leave a frame: rotate first, then shift."""
    rotation = Quaternion(pose["rotation"]).rotation_matrix
    return rotation @ points + np.array(pose["translation"]).reshape(3, 1)


def to_child_frame(points, pose):
    """Enter a frame: the exact reverse of to_parent_frame."""
    rotation = Quaternion(pose["rotation"]).rotation_matrix
    return rotation.T @ (points - np.array(pose["translation"]).reshape(3, 1))


def sensor_to_global(nusc, points, sample_data_token):
    record = nusc.get("sample_data", sample_data_token)
    mounting = nusc.get("calibrated_sensor", record["calibrated_sensor_token"])
    car_pose = nusc.get("ego_pose", record["ego_pose_token"])
    return to_parent_frame(to_parent_frame(points, mounting), car_pose)


def global_to_camera(nusc, points, camera_token):
    record = nusc.get("sample_data", camera_token)
    mounting = nusc.get("calibrated_sensor", record["calibrated_sensor_token"])
    car_pose = nusc.get("ego_pose", record["ego_pose_token"])
    return to_child_frame(to_child_frame(points, car_pose), mounting)


def camera_to_pixels(points, intrinsic):
    """Divide by depth (far things look smaller) to get pixel x and y."""
    pixels = np.array(intrinsic) @ points
    return pixels[:2] / pixels[2]


def project_to_image(nusc, points, sensor_token, camera_token, min_depth=1.0):
    """Return pixel positions (2, M) and depths (M,) of the points visible in the photo."""
    camera = nusc.get("sample_data", camera_token)
    mounting = nusc.get("calibrated_sensor", camera["calibrated_sensor_token"])

    in_global = sensor_to_global(nusc, points, sensor_token)
    in_camera = global_to_camera(nusc, in_global, camera_token)
    in_camera = in_camera[:, in_camera[2] > min_depth]  # drop points behind the camera

    pixels = camera_to_pixels(in_camera, mounting["camera_intrinsic"])
    inside = (
        (pixels[0] > 1) & (pixels[0] < camera["width"] - 1)
        & (pixels[1] > 1) & (pixels[1] < camera["height"] - 1)
    )
    return pixels[:, inside], in_camera[2, inside]
