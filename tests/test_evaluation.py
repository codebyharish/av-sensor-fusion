"""Check the scene split and the scoring rules."""
from nuscenes.eval.detection.data_classes import DetectionBox

from src.evaluation.metrics import score
from src.evaluation.prepare import MINI_VAL, split_scenes


def test_split_keeps_scenes_apart_and_conditions_balanced():
    scenes = {f"day-{i}": "day" for i in range(30)} | {f"night-{i}": "night" for i in range(9)}
    scenes |= {name: "day" for name in MINI_VAL}
    split = split_scenes(scenes)
    tune, test = set(split["fusion_train"]), set(split["fusion_test"])
    assert not tune & test and tune | test == set(scenes)
    assert sum(name.startswith("night") for name in tune) == 3
    assert MINI_VAL <= test  # radar scenes never used for tuning
    assert split == split_scenes(scenes)  # same split every time


def make_box(x, name="car", confidence=-1.0):
    return DetectionBox(sample_token="s", translation=(x, 0, 0), size=(2, 4, 1.5), rotation=(1, 0, 0, 0),
                        velocity=(0, 0), detection_name=name, detection_score=confidence,
                        attribute_name="vehicle.parked")


def test_perfect_and_empty_detections():
    truth = {"s": [make_box(0), make_box(10)]}
    perfect, ap = score(truth, {"s": [make_box(0, confidence=0.9), make_box(10, confidence=0.8)]}, ["s"])
    assert perfect["classes"] == 1 and ap["car"] > 0.99 and perfect["NDS"] > 0.99
    # A detection far from every real car must score zero.
    wrong, _ = score(truth, {"s": [make_box(50, confidence=0.9)]}, ["s"])
    assert wrong["mAP"] == 0
