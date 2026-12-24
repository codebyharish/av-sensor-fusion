"""Phase 6, step 2: choose the fusion settings, using only the fusion_train scenes.

Run from the project folder:
    .venv\\Scripts\\python.exe -m src.evaluation.tune
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import load_split, score_by_condition
from src.fusion.setups import load_config

MATCH_DISTANCES = [1.0, 2.0, 4.0]
CAMERA_WEIGHTS = [0.1, 0.3, 0.5, 0.7]
WORKERS = 3  # each one needs a lot of memory


def run(job):
    setup, distance, weight = job
    config = {**load_config(), "match_distance_m": distance, "camera_weight": weight}
    summary, _ = score_by_condition(setup, load_split()["fusion_train"], config, groups=["all"])
    return {"match_distance_m": distance, "camera_weight": weight, **summary[0]}


def main():
    jobs = [("lidar", None, None)]  # for comparison
    jobs += [("camera+lidar", d, w) for d in MATCH_DISTANCES for w in CAMERA_WEIGHTS]
    rows = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for row in pool.map(run, jobs):
            rows.append(row)
            print(row, flush=True)

    table = pd.DataFrame(rows).round(4)
    table.to_csv("results/fusion_tuning.csv", index=False)
    best = table[table["setup"] == "camera+lidar"].sort_values("NDS").iloc[-1]
    config = {**load_config(), "match_distance_m": float(best["match_distance_m"]),
              "camera_weight": float(best["camera_weight"])}
    Path("configs/fusion.json").write_text(json.dumps(config, indent=2) + "\n")
    print("Best settings:", config)


if __name__ == "__main__":
    main()
