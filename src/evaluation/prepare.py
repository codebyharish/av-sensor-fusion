"""Phase 6, step 1: split the val scenes and save everything scoring needs.

Loading the full nuScenes tables takes a lot of memory, so we do it once here and keep
only small files: the true boxes, and one detection file per scene.

Run from the project folder:
    .venv\\Scripts\\python.exe -m src.evaluation.prepare
"""
import json
import pickle
import random
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.dataset as ds
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.loaders import add_center_dist, filter_eval_boxes, load_gt_of_sample_tokens
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.nuscenes import NuScenes

from src.detection.load_detections import load_results
from src.evaluation.metrics import FOLDER, SPLIT_FILE

# Radar is only available for these two val scenes, so they must stay out of tuning.
MINI_VAL = {"scene-0103", "scene-0916"}


def split_scenes(scenes):
    """One third for tuning, two thirds for testing, keeping conditions balanced.

    Whole scenes only: frames of one scene look alike, so splitting them would leak answers.
    """
    tune, test = [], []
    for condition in sorted(set(scenes.values())):
        names = sorted(n for n, c in scenes.items() if c == condition)
        random.Random(0).shuffle(names)
        names.sort(key=lambda n: n in MINI_VAL)  # move mini_val scenes to the end (test part)
        third = round(len(names) / 3)
        tune += names[:third]
        test += names[third:]
    return {"fusion_train": sorted(tune), "fusion_test": sorted(test)}


def save_pickle(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(data))


def main():
    samples = ds.dataset("data/parquet/trainval/samples", partitioning="hive").to_table(
        filter=pc.field("split") == "val").to_pandas().sort_values(["scene_name", "timestamp"])
    scenes = {n: str(c) for n, c in zip(samples["scene_name"], samples["condition"])}
    tokens = samples.groupby("scene_name")["sample_token"].apply(list).to_dict()
    save_pickle({n: {"condition": scenes[n], "tokens": tokens[n]} for n in scenes}, FOLDER / "scenes.pkl")

    split = split_scenes(scenes)
    SPLIT_FILE.write_text(json.dumps(split, indent=1))
    print({name: len(names) for name, names in split.items()})

    for sensor in ("camera", "lidar"):
        results = load_results(sensor, "val")
        for scene, scene_tokens in tokens.items():
            save_pickle({t: results[t] for t in scene_tokens}, FOLDER / sensor / f"{scene}.pkl")
        del results
        print("saved", sensor, "detections per scene", flush=True)

    nusc = NuScenes(version="v1.0-trainval", dataroot="data/nuscenes", verbose=False)
    wanted = samples["sample_token"].tolist()
    truth = load_gt_of_sample_tokens(nusc, wanted, DetectionBox)
    limits = config_factory("detection_cvpr_2019").class_range
    truth = filter_eval_boxes(nusc, add_center_dist(nusc, truth), limits, verbose=True)
    save_pickle(dict(truth.boxes), FOLDER / "truth.pkl")

    # The few records the devkit looks up while filtering predictions.
    records = {}
    for token in wanted:
        sample = nusc.get("sample", token)
        lidar = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        racks = [a for a in sample["anns"]
                 if nusc.get("sample_annotation", a)["category_name"] == "static_object.bicycle_rack"]
        records["sample", token] = {"data": {"LIDAR_TOP": lidar["token"]}, "anns": racks}
        records["sample_data", lidar["token"]] = {"ego_pose_token": lidar["ego_pose_token"]}
        records["ego_pose", lidar["ego_pose_token"]] = nusc.get("ego_pose", lidar["ego_pose_token"])
        for a in racks:
            records["sample_annotation", a] = nusc.get("sample_annotation", a)
    save_pickle(records, FOLDER / "records.pkl")


if __name__ == "__main__":
    main()
