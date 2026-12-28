"""Phase 2: turn raw nuScenes files into Parquet tables with Spark.

Run from the project folder:
    .venv\\Scripts\\python.exe -m src.ingestion.build_parquet mini
    .venv\\Scripts\\python.exe -m src.ingestion.build_parquet trainval

"mini" writes samples, annotations, LiDAR points and radar points.
"trainval" has labels only (no sensor files), so it writes samples and annotations.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils.data_classes import RadarPointCloud
from nuscenes.utils.splits import create_splits_scenes
from pyspark.sql import functions as F

from src.ingestion.conditions import scene_table
from src.ingestion.spark_session import get_spark

RAW = Path("data/nuscenes")
OUT = Path("data/parquet")

RADAR_COLUMNS = ["x", "y", "z", "rcs", "vx", "vy", "vx_comp", "vy_comp"]
RADAR_ROWS = [0, 1, 2, 5, 6, 7, 8, 9]  # where those values sit in the devkit's 18-row array


def read_json_table(spark, path, schema):
    """Read a big JSON list in parallel.

    The files look like [ {...}, {...} ]. We cut the text between records, so several
    cores can each read a part, then turn every piece back into a proper record.
    """
    text = spark.read.option("lineSep", "\n},\n{\n").text(path.as_posix())
    body = F.regexp_replace("value", r"^\[\s*\{|\}\s*\]\s*$", "")
    record = F.from_json(F.concat(F.lit("{"), body, F.lit("}")), schema, {"mode": "FAILFAST"})
    return text.select(record.alias("r")).select("r.*")


def read_small_json(folder, name):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def read_lidar_files(batches):
    """Each LiDAR file is a plain list of float32 values, 5 per point."""
    for batch in batches:
        for row in batch.itertuples():
            points = np.fromfile(RAW / row.filename, dtype=np.float32).reshape(-1, 5)
            table = pd.DataFrame(points, columns=["x", "y", "z", "intensity", "ring"])
            table["ring"] = table["ring"].astype("int32")
            yield table.assign(sample_token=row.sample_token, scene_name=row.scene_name)


def read_radar_files(batches):
    """The devkit reads radar files and drops invalid points."""
    for batch in batches:
        for row in batch.itertuples():
            points = RadarPointCloud.from_file(str(RAW / row.filename)).points[RADAR_ROWS].T
            table = pd.DataFrame(points.astype("float32"), columns=RADAR_COLUMNS)
            yield table.assign(sample_token=row.sample_token, scene_name=row.scene_name,
                               channel=row.channel)


def build_samples(spark, folder, scenes):
    """One row per labelled moment, with the car's position."""
    samples = read_json_table(spark, folder / "sample.json",
                              "token string, timestamp long, scene_token string")
    lidar = (
        keyframe_files(spark, folder)
        .where("channel = 'LIDAR_TOP'")
        .select("sample_token", "ego_pose_token")
    )
    poses = read_json_table(spark, folder / "ego_pose.json",
                            "token string, translation array<double>")
    poses = poses.select(
        F.col("token").alias("ego_pose_token"),
        F.col("translation")[0].alias("ego_x"),
        F.col("translation")[1].alias("ego_y"),
    )
    return (
        samples.withColumnRenamed("token", "sample_token")
        .join(F.broadcast(scenes), "scene_token")
        .join(lidar, "sample_token")
        .join(poses, "ego_pose_token")
        .select("sample_token", "scene_name", "split", "timestamp", "ego_x", "ego_y", "condition")
    )


def keyframe_files(spark, folder):
    """Sensor files belonging to labelled moments; the channel is the folder name."""
    files = read_json_table(
        spark, folder / "sample_data.json",
        "sample_token string, ego_pose_token string, is_key_frame boolean, filename string")
    return files.where("is_key_frame").withColumn("channel", F.split("filename", "/")[1])


def build_annotations(spark, folder, samples):
    """One row per labelled object, with its class and distance from the car."""
    category_name = {c["token"]: c["name"] for c in read_small_json(folder, "category")}
    instances = spark.createDataFrame(
        pd.DataFrame(
            [
                {
                    "instance_token": i["token"],
                    "category": category_name[i["category_token"]],
                    "detection_class": category_to_detection_name(category_name[i["category_token"]])
                    or "not_scored",
                }
                for i in read_small_json(folder, "instance")
            ]
        )
    )
    boxes = read_json_table(
        spark, folder / "sample_annotation.json",
        "token string, sample_token string, instance_token string, translation array<double>, "
        "size array<double>, num_lidar_pts int, num_radar_pts int")
    distance = F.sqrt((F.col("x") - F.col("ego_x")) ** 2 + (F.col("y") - F.col("ego_y")) ** 2)
    return (
        boxes.withColumn("x", F.col("translation")[0])
        .withColumn("y", F.col("translation")[1])
        .join(F.broadcast(instances), "instance_token")
        .join(F.broadcast(samples), "sample_token")
        .select(
            F.col("token").alias("annotation_token"), "sample_token", "scene_name", "split",
            "category", "detection_class", "x", "y", F.col("translation")[2].alias("z"),
            F.col("size")[0].alias("width"), F.col("size")[1].alias("length"),
            F.col("size")[2].alias("height"), "num_lidar_pts", "num_radar_pts",
            distance.alias("distance_m"), "condition",
        )
    )


def save(table, path, partition):
    """Write one folder per partition value, so Spark can skip data it does not need."""
    start = time.time()
    table.repartition(partition).write.mode("overwrite").partitionBy(partition).parquet(path.as_posix())
    print(f"wrote {path.as_posix()} in {time.time() - start:.1f} s", flush=True)


def main(name):
    folder = RAW / f"v1.0-{name}"
    out = OUT / name
    splits = create_splits_scenes()
    wanted = ("mini_train", "mini_val") if name == "mini" else ("train", "val")
    scene_to_split = {scene: split for split in wanted for scene in splits[split]}

    scenes = scene_table(read_small_json(folder, "scene"), scene_to_split)
    scenes.drop(columns="scene_token").to_csv(f"results/scene_conditions_{name}.csv", index=False)

    spark = get_spark("build-parquet")
    try:
        scenes = spark.createDataFrame(scenes)
        save(build_samples(spark, folder, scenes), out / "samples", "condition")
        samples = spark.read.parquet((out / "samples").as_posix())
        save(build_annotations(spark, folder, samples), out / "annotations", "condition")

        if name == "mini":
            files = keyframe_files(spark, folder).join(
                F.broadcast(samples.select("sample_token", "scene_name")), "sample_token")
            files = files.select("sample_token", "scene_name", "channel", "filename")
            lidar = files.where("channel = 'LIDAR_TOP'").repartition(16)
            radar = files.where("channel like 'RADAR%'").repartition(16)
            save(lidar.mapInPandas(
                read_lidar_files,
                "sample_token string, scene_name string, x float, y float, z float, "
                "intensity float, ring int"), out / "lidar", "scene_name")
            save(radar.mapInPandas(
                read_radar_files,
                "sample_token string, scene_name string, channel string, "
                + ", ".join(f"{c} float" for c in RADAR_COLUMNS)), out / "radar", "scene_name")
    finally:
        spark.stop()


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("mini", "trainval"):
        raise SystemExit("Usage: python -m src.ingestion.build_parquet mini|trainval")
    main(sys.argv[1])
