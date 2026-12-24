"""Phase 6, step 3: score every sensor setup and write the result tables.

Run from the project folder:
    .venv\\Scripts\\python.exe -m src.evaluation.run_evaluation check   (published scores)
    .venv\\Scripts\\python.exe -m src.evaluation.run_evaluation main    (100 test scenes)
    .venv\\Scripts\\python.exe -m src.evaluation.run_evaluation radar   (2 scenes with radar)
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from src.evaluation.metrics import FOLDER, load_pickle, load_split, score_by_condition
from src.evaluation.prepare import MINI_VAL
from src.fusion.setups import SETUPS, load_config

WORKERS = 3  # each one needs a lot of memory

# Published on the nuScenes tracking page for the whole val split.
PUBLISHED = {"lidar": {"mAP": 0.519, "NDS": 0.628}, "camera": {"mAP": 0.298, "NDS": 0.369}}


def run(job):
    setup, scenes, groups, use_radar = job
    radar = None
    if use_radar:
        # Imported here because only this small table needs the mini sensor data.
        from nuscenes.nuscenes import NuScenes

        from src.fusion.radar import load_radar

        radar = load_radar(NuScenes(version="v1.0-mini", dataroot="data/nuscenes", verbose=False))
    return score_by_condition(setup, scenes, load_config(), groups, radar)


def run_all(jobs):
    summary, per_class = [], []
    with ProcessPoolExecutor(WORKERS) as pool:
        for rows, class_rows in pool.map(run, jobs):
            summary += rows
            per_class += class_rows
            print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
    return pd.DataFrame(summary).round(4), pd.DataFrame(per_class).round(4)


def main(mode):
    if mode == "check":
        everything = sorted(load_pickle(FOLDER / "scenes.pkl"))
        table, _ = run_all([(s, everything, ["all"], False) for s in PUBLISHED])
        for metric in ("mAP", "NDS"):
            table[f"published_{metric}"] = [PUBLISHED[s][metric] for s in table["setup"]]
        table.to_csv("results/published_score_check.csv", index=False)
        assert ((table["mAP"] - table["published_mAP"]).abs() < 0.001).all()
        assert ((table["NDS"] - table["published_NDS"]).abs() < 0.001).all()
        print("Our scoring reproduces the published scores")
    elif mode == "main":
        groups = ["all", "day", "night", "rain"]
        setups = [name for name, sensors in SETUPS.items() if "radar" not in sensors]
        table, per_class = run_all([(s, load_split()["fusion_test"], groups, False) for s in setups])
        table.to_csv("results/sensor_comparison.csv", index=False)
        per_class.to_csv("results/sensor_comparison_by_class.csv", index=False)
    else:
        table, _ = run_all([(s, sorted(MINI_VAL), ["all"], "radar" in sensors)
                            for s, sensors in SETUPS.items()])
        table["warning"] = "2 scenes only: too small for conclusions"
        table.to_csv("results/radar_comparison.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("check", "main", "radar"):
        raise SystemExit("Usage: python -m src.evaluation.run_evaluation check|main|radar")
    main(sys.argv[1])
