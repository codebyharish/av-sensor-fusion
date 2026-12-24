"""Phase 8: train the rescoring model and compare it with rule-based fusion.

Run from the project folder:
    .venv\\Scripts\\python.exe -m src.evaluation.rescoring check   (inside the 50 tuning scenes)
    .venv\\Scripts\\python.exe -m src.evaluation.rescoring test    (train on 50, score on the 100 test scenes)
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from nuscenes.eval.common.config import config_factory

from src.evaluation.metrics import (
    FOLDER, SavedRecords, load_pickle, load_split, predict, score, score_by_condition)
from src.fusion.camera_lidar import match_boxes
from src.fusion.rescoring import CLASSES, FEATURES, describe, new_model
from src.fusion.setups import load_config

WORKERS = 3
FOLDS = 5
MODEL_FILE = Path("data/models/rescorer.joblib")


def training_rows(scene):
    """Clues for every fused box in a scene, and whether it is a real object (1) or not (0)."""
    records, truth, config = SavedRecords(), load_pickle(FOLDER / "truth.pkl"), load_config()
    limits = config_factory("detection_cvpr_2019").class_range
    max_distance = np.array([limits[c] for c in CLASSES])
    camera, lidar = (load_pickle(FOLDER / s / f"{scene}.pkl") for s in ("camera", "lidar"))
    clues, answers = [], []
    for token in lidar:
        boxes, table = describe(lidar[token], camera[token], records.car_position(token), config)
        real = [{"translation": b.translation, "detection_name": b.detection_name} for b in truth[token]]
        answer = np.zeros(len(boxes), dtype="int8")
        answer[list(match_boxes(boxes, real, 2.0))] = 1  # same class, within 2 m
        # The official score ignores far-away boxes, so the model should not learn from them.
        counted = table[:, FEATURES.index("distance_from_car")] < max_distance[
            table[:, FEATURES.index("object_class")].astype(int)]
        clues.append(table[counted])
        answers.append(answer[counted])
    return np.concatenate(clues), np.concatenate(answers)


def fit(rows):
    model = new_model()
    model.fit(np.concatenate([x for x, _ in rows]), np.concatenate([y for _, y in rows]))
    return model


def predict_fold(job):
    model, scenes = job
    return predict("camera+lidar", scenes, load_config(), model=model)


def predict_rules(scenes):
    return predict("camera+lidar", scenes, load_config())


def score_tokens(job):
    predictions, tokens = job
    return score(load_pickle(FOLDER / "truth.pkl"), predictions, tokens)[0]


def check(pool, scenes, rows):
    """Every scene is scored by a model that never saw it."""
    order = np.random.default_rng(0).permutation(len(scenes))
    jobs = []
    for fold in range(FOLDS):
        held_out = set(order[fold::FOLDS].tolist())
        model = fit([rows[i] for i in range(len(scenes)) if i not in held_out])
        jobs.append((model, [scenes[i] for i in sorted(held_out)]))
    learned = {}
    for part in pool.map(predict_fold, jobs):
        learned.update(part)
    info = load_pickle(FOLDER / "scenes.pkl")
    tokens = [t for s in scenes for t in info[s]["tokens"]]
    results = pool.map(score_tokens, [(predict_rules(scenes), tokens), (learned, tokens)])
    table = pd.DataFrame([{"scores": name, "scenes": len(scenes), **r}
                          for name, r in zip(("rules", "learned"), results)]).round(4)
    table.to_csv("results/rescoring_check.csv", index=False)
    print(table.to_string(index=False))


def test_condition(job):
    model, group = job
    return score_by_condition("camera+lidar", load_split()["fusion_test"], load_config(),
                              groups=group, model=model)


def test(pool, rows):
    model = fit(rows)
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    parts = list(pool.map(test_condition, [(model, ["all"]), (model, ["day"]), (model, ["night", "rain"])]))

    rules = pd.read_csv("results/sensor_comparison.csv")
    rules = rules[rules["setup"] == "camera+lidar"].assign(scores="rules")
    learned = pd.DataFrame([row for summary, _ in parts for row in summary]).assign(scores="learned")
    table = pd.concat([rules, learned]).drop(columns="setup").round(4)
    table = table[["scores", *table.columns.drop("scores")]]
    table.to_csv("results/rescoring_comparison.csv", index=False)
    print(table.to_string(index=False))

    rules = pd.read_csv("results/sensor_comparison_by_class.csv")
    rules = rules[rules["setup"] == "camera+lidar"].assign(scores="rules")
    learned = pd.DataFrame([row for _, per_class in parts for row in per_class]).assign(scores="learned")
    pd.concat([rules, learned]).drop(columns="setup").round(4).to_csv(
        "results/rescoring_by_class.csv", index=False)


def main(mode):
    scenes = load_split()["fusion_train"]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(training_rows, scenes))
        answers = np.concatenate([y for _, y in rows])
        print(f"{len(answers):,} boxes from {len(scenes)} scenes, {answers.mean():.1%} are real", flush=True)
        if mode == "check":
            check(pool, scenes, rows)
        else:
            test(pool, rows)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("check", "test"):
        raise SystemExit("Usage: python -m src.evaluation.rescoring check|test")
    main(sys.argv[1])
