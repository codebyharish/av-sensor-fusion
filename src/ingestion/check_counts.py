"""Phase 2 check: do the Parquet tables match the official devkit?

Run from the project folder:
    .venv\\Scripts\\python.exe -m src.ingestion.check_counts mini
    .venv\\Scripts\\python.exe -m src.ingestion.check_counts trainval

The Parquet side is read with pyarrow, not Spark, so this check is independent.
"""
import sys
import importlib

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud, RadarPointCloud


def parquet(name, table):
    return ds.dataset(f"data/parquet/{name}/{table}", partitioning="hive")


def devkit_counts(nusc, name):
    counts = {"samples": len(nusc.sample), "annotations": len(nusc.sample_annotation)}
    if name == "mini":
        counts["lidar"] = counts["radar"] = 0
        for sample in nusc.sample:
            for channel, token in sample["data"].items():
                path = nusc.get_sample_data_path(token)
                if channel == "LIDAR_TOP":
                    counts["lidar"] += LidarPointCloud.from_file(path).nbr_points()
                elif channel.startswith("RADAR"):
                    counts["radar"] += RadarPointCloud.from_file(path).nbr_points()
    return counts


def check_distances(nusc, name, how_many=500):
    """Recompute some object distances with the devkit, to check values and not just counts."""
    table = parquet(name, "annotations").to_table(columns=["annotation_token", "distance_m"]).to_pandas()
    for row in table.sample(how_many, random_state=0).itertuples():
        box = nusc.get("sample_annotation", row.annotation_token)
        lidar = nusc.get("sample_data", nusc.get("sample", box["sample_token"])["data"]["LIDAR_TOP"])
        car = nusc.get("ego_pose", lidar["ego_pose_token"])["translation"]
        expected = np.hypot(box["translation"][0] - car[0], box["translation"][1] - car[1])
        assert abs(expected - row.distance_m) < 1e-6, row.annotation_token
    print(f"{how_many} random distances match the devkit")


def main(name):
    nusc = NuScenes(version=f"v1.0-{name}", dataroot="data/nuscenes", verbose=False)
    rows = [
        {"dataset": name, "table": table, "devkit_rows": expected,
         "parquet_rows": parquet(name, table).count_rows()}
        for table, expected in devkit_counts(nusc, name).items()
    ]
    result = pd.DataFrame(rows)
    result["match"] = result["devkit_rows"] == result["parquet_rows"]
    result.to_csv(f"results/row_counts_{name}.csv", index=False)
    print(result.to_string(index=False))
    if not result["match"].all():
        raise SystemExit("Row counts do NOT match")
    check_distances(nusc, name)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("mini", "trainval"):
        raise SystemExit("Usage: python -m src.ingestion.check_counts mini|trainval")
    main(sys.argv[1])
