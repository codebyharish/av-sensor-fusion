"""Score detections with the official nuScenes code, on any chosen set of scenes."""
import json
import pickle
from pathlib import Path

import numpy as np
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.common.loaders import add_center_dist, filter_eval_boxes
from nuscenes.eval.detection.constants import TP_METRICS
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.eval.detection.evaluate import DetectionEval

from src.fusion.rescoring import rescore
from src.fusion.setups import SETUPS, detect
from src.ingestion.conditions import CONDITIONS

FOLDER = Path("data/eval")
SPLIT_FILE = Path("configs/val_split.json")


def load_pickle(path):
    """Only used for files that prepare.py wrote on this computer."""
    return pickle.loads(path.read_bytes())


class SavedRecords:
    """Answers nusc.get(...) from the small saved file instead of the full dataset."""

    def __init__(self):
        self.records = load_pickle(FOLDER / "records.pkl")

    def get(self, table, token):
        return self.records[table, token]

    def car_position(self, sample_token):
        lidar = self.get("sample_data", self.get("sample", sample_token)["data"]["LIDAR_TOP"])
        return self.get("ego_pose", lidar["ego_pose_token"])["translation"][:2]


class SubsetEval(DetectionEval):
    """The official scoring code, given boxes directly instead of a whole split."""

    def __init__(self, truth, predictions):
        self.cfg = config_factory("detection_cvpr_2019")
        self.gt_boxes, self.pred_boxes, self.verbose = truth, predictions, False


def pick(boxes, tokens):
    subset = EvalBoxes()
    for token in tokens:
        subset.add_boxes(token, boxes[token])
    return subset


def predict(setup, scenes, config, radar=None, model=None):
    """Run one sensor setup and apply the official distance and bike-rack filters.

    With a `model`, camera + LiDAR boxes get learned scores instead of rule-based ones.
    """
    records, limits = SavedRecords(), config_factory("detection_cvpr_2019").class_range
    predictions = {}
    for scene in scenes:
        camera = load_pickle(FOLDER / "camera" / f"{scene}.pkl")
        lidar = load_pickle(FOLDER / "lidar" / f"{scene}.pkl")
        if model is not None:
            found = {t: rescore(model, lidar[t], camera[t], records.car_position(t), config) for t in lidar}
        else:
            found = {t: detect(SETUPS[setup], camera[t], lidar[t], (radar or {}).get(t), config) for t in lidar}
        boxes = EvalBoxes.deserialize(found, DetectionBox)
        boxes = filter_eval_boxes(records, add_center_dist(records, boxes), limits)
        predictions.update(boxes.boxes)
    return predictions


def score(truth, predictions, tokens):
    """Return summary scores and the AP of each class.

    Small groups of scenes may not contain every class. The official code gives a missing
    class zero, which is unfair, so we average only over classes that are present.
    With all 10 classes present this is exactly the official score.
    """
    truth, predictions = pick(truth, tokens), pick(predictions, tokens)
    metrics, _ = SubsetEval(truth, predictions).evaluate()
    present = sorted({b.detection_name for b in truth.all})

    ap = {name: metrics.mean_dist_aps[name] for name in present}
    mean_ap = float(np.mean(list(ap.values())))
    errors = {m: float(np.nanmean([metrics.get_label_tp(name, m) for name in present])) for m in TP_METRICS}
    nds = (5 * mean_ap + sum(max(0.0, 1 - e) for e in errors.values())) / 10
    if len(present) == 10:
        assert np.isclose(nds, metrics.nd_score) and np.isclose(mean_ap, metrics.mean_ap)
    summary = {"frames": len(tokens), "classes": len(present), "mAP": mean_ap, "NDS": nds,
               "mAVE": errors["vel_err"], "mATE": errors["trans_err"]}
    return summary, ap


def score_by_condition(setup, scene_names, config, groups=("all", *CONDITIONS), radar=None, model=None):
    """One result per condition. Returns (summary rows, per-class rows)."""
    scenes, truth = load_pickle(FOLDER / "scenes.pkl"), load_pickle(FOLDER / "truth.pkl")
    predictions = predict(setup, scene_names, config, radar, model)
    summary, per_class = [], []
    for group in groups:
        chosen = [n for n in scene_names if group == "all" or scenes[n]["condition"] in CONDITIONS[group]]
        tokens = [t for n in chosen for t in scenes[n]["tokens"]]
        result, ap = score(truth, predictions, tokens)
        summary.append({"setup": setup, "condition": group, "scenes": len(chosen), **result})
        per_class += [{"setup": setup, "condition": group, "scenes": len(chosen), "class": c, "AP": v}
                      for c, v in ap.items()]
    return summary, per_class


def load_split():
    return json.loads(SPLIT_FILE.read_text())
