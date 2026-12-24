"""Phase 4: load the published detections and cut out the mini scenes.

LiDAR boxes come from Megvii and camera boxes from Mapillary. Both files use the
nuScenes submission format, and all boxes are already in the global map frame.

Run from the project folder (needs the two downloaded zip files):
    .venv\\Scripts\\python.exe -m src.detection.load_detections <folder with the zips>
"""
import json
import re
import sys
import zipfile
from pathlib import Path

from nuscenes.eval.common.loaders import load_prediction
from nuscenes.eval.detection.data_classes import DetectionBox

FOLDER = Path("data/detections")
MODELS = {"lidar": "megvii", "camera": "mapillary"}
MAX_BOXES = 500  # official limit per sample


def load_results(sensor, dataset):
    """Return {sample_token: [boxes]} for "mini" or "val"."""
    model = MODELS[sensor]
    path = FOLDER / model / f"{model}_{dataset}.json"
    return json.loads(path.read_text())["results"]


def cut_out_samples(raw, wanted):
    """Pick some samples out of a huge file without decoding all of it.

    The text looks like  "sample_token": [{box}, {box}], "sample_token": [...
    We find each sample's start and end, and only decode the ones we want.
    """
    found = {}
    for match in re.finditer(rb'"([0-9a-f]{32})": \[', raw):
        token = match.group(1).decode()
        if token in wanted:
            start = match.end() - 1
            end = start + 2 if raw[start:start + 2] == b"[]" else raw.index(b"}]", start) + 2
            found[token] = json.loads(raw[start:end])
    return found


def make_mini_file(sensor, zip_folder, mini_tokens):
    model = MODELS[sensor]
    results = {}
    with zipfile.ZipFile(zip_folder / f"detection-{model}.zip") as archive:
        for split in ("train", "val"):
            results.update(cut_out_samples(archive.read(f"{model}_{split}.json"), mini_tokens))
    missing = mini_tokens - results.keys()
    if missing:
        raise SystemExit(f"{sensor}: {len(missing)} mini samples have no detections")

    meta = {f"use_{s}": s == sensor for s in ("camera", "lidar", "radar", "map", "external")}
    path = FOLDER / model / f"{model}_mini.json"
    path.write_text(json.dumps({"meta": meta, "results": results}))


def check_with_devkit(sensor, dataset):
    model = MODELS[sensor]
    path = FOLDER / model / f"{model}_{dataset}.json"
    boxes, _ = load_prediction(str(path), MAX_BOXES, DetectionBox)
    print(f"devkit loaded {sensor} {dataset}: {len(boxes.sample_tokens)} samples, {len(boxes.all)} boxes")


def main(sensor, zip_folder):
    samples = json.loads(Path("data/nuscenes/v1.0-mini/sample.json").read_text())
    make_mini_file(sensor, zip_folder, {s["token"] for s in samples})
    check_with_devkit(sensor, "mini")
    check_with_devkit(sensor, "val")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("Usage: python -m src.detection.load_detections <zip folder> [lidar|camera]")
    for name in sys.argv[2:] or MODELS:
        main(name, Path(sys.argv[1]))
