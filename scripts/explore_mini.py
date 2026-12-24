"""Phase 1: draw LiDAR points, radar points and labelled boxes on one camera photo.

Run from the project folder:
    .venv\\Scripts\\python.exe -m scripts.explore_mini --scene scene-0061 --sample 5
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to file, no window
import matplotlib.pyplot as plt
import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud, RadarPointCloud
from PIL import Image

from src.projection import project_to_image

DATA_ROOT = "data/nuscenes"
CAMERA = "CAM_FRONT"


def get_sample(nusc, scene_name, index):
    scene = next(s for s in nusc.scene if s["name"] == scene_name)
    if not 0 <= index < scene["nbr_samples"]:
        raise SystemExit(f"{scene_name} has samples 0 to {scene['nbr_samples'] - 1}")
    sample = nusc.get("sample", scene["first_sample_token"])
    for _ in range(index):
        sample = nusc.get("sample", sample["next"])
    return sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="scene-0061")
    parser.add_argument("--sample", type=int, default=5)
    args = parser.parse_args()

    nusc = NuScenes(version="v1.0-mini", dataroot=DATA_ROOT, verbose=False)
    sample = get_sample(nusc, args.scene, args.sample)
    camera_token = sample["data"][CAMERA]
    image_path, boxes, intrinsic = nusc.get_sample_data(camera_token)

    lidar_token = sample["data"]["LIDAR_TOP"]
    lidar = LidarPointCloud.from_file(nusc.get_sample_data_path(lidar_token))
    lidar_pixels, lidar_depth = project_to_image(nusc, lidar.points[:3], lidar_token, camera_token)

    radar_token = sample["data"]["RADAR_FRONT"]
    radar = RadarPointCloud.from_file(nusc.get_sample_data_path(radar_token))
    radar_pixels, _ = project_to_image(nusc, radar.points[:3], radar_token, camera_token)

    fig, ax = plt.subplots(figsize=(16, 9.6))
    ax.imshow(Image.open(image_path))
    dots = ax.scatter(*lidar_pixels, c=lidar_depth, s=3, cmap="viridis_r", vmin=0, vmax=60)
    ax.scatter(*radar_pixels, s=90, marker="o", facecolors="none", edgecolors="red",
               linewidths=2, label=f"Radar ({radar_pixels.shape[1]} points)")
    for box in boxes:
        box.render(ax, view=np.array(intrinsic), normalize=True, colors=("w", "w", "w"), linewidth=1)
    fig.colorbar(dots, ax=ax, label="LiDAR distance from camera (m)", shrink=0.8)
    ax.set(xlim=(0, 1600), ylim=(900, 0))
    ax.set_title(f"{args.scene}, sample {args.sample}, {CAMERA}: "
                 f"{lidar_pixels.shape[1]} LiDAR points, {len(boxes)} labelled boxes")
    ax.legend(loc="upper right")
    ax.axis("off")

    out = Path("results") / f"phase1_{args.scene}_{args.sample}.png"
    fig.savefig(out, dpi=100, bbox_inches="tight")
    print("Saved", out)


if __name__ == "__main__":
    main()
