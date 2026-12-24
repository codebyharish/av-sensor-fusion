"""Phase 5: run all six sensor setups on every mini sample.

Run from the project folder:
    .venv\\Scripts\\python.exe -m src.fusion.run_mini
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from nuscenes.eval.common.loaders import load_prediction
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.nuscenes import NuScenes

from src.detection.load_detections import load_results
from src.fusion.camera_lidar import match_boxes
from src.fusion.radar import RADAR_CLASSES, load_radar, points_in_box
from src.fusion.setups import MAX_BOXES, SETUPS, detect, load_config, submission

OUT = Path("data/fused/mini")


def main():
    config = load_config()
    nusc = NuScenes(version="v1.0-mini", dataroot="data/nuscenes", verbose=False)
    camera, lidar, radar = load_results("camera", "mini"), load_results("lidar", "mini"), load_radar(nusc)
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, sensors in SETUPS.items():
        results = {
            token: detect(sensors, camera[token], lidar[token], radar.get(token), config)
            for token in lidar
        }
        path = OUT / f"{name}.json"
        path.write_text(json.dumps(submission(sensors, results)))
        boxes, _ = load_prediction(str(path), MAX_BOXES, DetectionBox)  # devkit checks the format
        rows.append({"setup": name, "scenes": len(nusc.scene), "samples": len(boxes.sample_tokens),
                     "boxes": len(boxes.all)})

    table = pd.DataFrame(rows)
    table.to_csv("results/fusion_mini_summary.csv", index=False)
    print(table.to_string(index=False))

    matched = sum(len(match_boxes(lidar[t], camera[t], config["match_distance_m"])) for t in lidar)
    vehicles = [(b, radar[t]["xy"]) for t in lidar for b in lidar[t]
                if b["detection_name"] in RADAR_CLASSES and t in radar]
    supported = np.mean([points_in_box(xy, b, config["radar_margin_m"]).any() for b, xy in vehicles])
    print(f"{matched} LiDAR boxes have a camera match; "
          f"{100 * supported:.1f}% of LiDAR vehicle boxes contain a radar point")


if __name__ == "__main__":
    main()
