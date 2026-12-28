"""Phase 3: Spark queries on all 850 labelled scenes, each saved as a CSV and a chart.

Run from the project folder:
    .venv\\Scripts\\python.exe -m src.analytics.charts
"""
from functools import reduce

from pyspark.sql import functions as F

from src.analytics.style import AQUA, BLUE, ORANGE, add_title, plt, save
from src.ingestion.conditions import CONDITIONS
from src.ingestion.spark_session import get_spark

ANNOTATIONS = "data/parquet/trainval/annotations"

COLOURS = {"day": BLUE, "night": ORANGE, "rain": AQUA}


def class_balance(annotations):
    return (
        annotations.where("detection_class != 'not_scored'")
        .groupBy("detection_class")
        .agg(F.count("*").alias("labels"), F.countDistinct("scene_name").alias("scenes"))
        .orderBy(F.desc("labels"))
        .toPandas()
    )


def points_per_car(annotations):
    """LiDAR points landing on each labelled car, in 10 m distance steps."""
    cars = annotations.where("detection_class = 'car' and distance_m < 60").withColumn(
        "distance_from_m", (F.floor(F.col("distance_m") / 10) * 10).cast("int"))
    groups = [
        cars.where(F.col("condition").isin(members)).withColumn("group", F.lit(name))
        for name, members in CONDITIONS.items()
    ]
    return (
        reduce(lambda a, b: a.unionByName(b), groups)
        .groupBy("group", "distance_from_m")
        .agg(
            F.expr("percentile(num_lidar_pts, 0.5)").alias("median_lidar_points"),
            F.round(F.avg("num_lidar_pts"), 2).alias("mean_lidar_points"),
            F.round(F.avg("num_radar_pts"), 2).alias("mean_radar_points"),
            F.round(100 * F.avg((F.col("num_lidar_pts") == 0).cast("int")), 2)
            .alias("percent_with_no_lidar_points"),
            F.count("*").alias("cars"),
            F.countDistinct("scene_name").alias("scenes"),
        )
        .orderBy("group", "distance_from_m")
        .toPandas()
    )


def draw_class_balance(table):
    table = table.iloc[::-1]  # biggest at the top
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(table["detection_class"].str.replace("_", " "), table["labels"], color=BLUE, height=0.55)
    for position, value in enumerate(table["labels"]):
        ax.text(value, position, f"  {value:,}", va="center", fontsize=10)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    ax.margins(x=0.12)
    add_title(ax, "Labelled objects per class", "All 850 scenes; the 10 classes used in the official score")
    save(fig, "results/class_balance.png")


def draw_points_per_car(table):
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, colour in COLOURS.items():
        rows = table[table["group"] == name]
        label = f"{name.capitalize()} ({rows['cars'].sum():,} cars)"
        ax.plot(rows["distance_from_m"] + 5, rows["mean_lidar_points"], color=colour, label=label,
                linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}")
    ax.set_xticks(range(5, 60, 10), [f"{d}-{d + 10}" for d in range(0, 60, 10)])
    ax.set_xlabel("Distance from our car (m)")
    ax.set_ylabel("Average LiDAR points per car (log scale)")
    ax.grid(axis="y")
    ax.legend(frameon=False)
    add_title(ax, "LiDAR points on each car, by distance", "All 850 scenes; one LiDAR scan per labelled moment")
    save(fig, "results/lidar_points_per_car.png")


def main():
    spark = get_spark("analytics")
    try:
        annotations = spark.read.parquet(ANNOTATIONS)
        balance = class_balance(annotations)
        points = points_per_car(annotations)
    finally:
        spark.stop()

    balance.to_csv("results/class_balance.csv", index=False)
    points.to_csv("results/lidar_points_per_car.csv", index=False)
    draw_class_balance(balance)
    draw_points_per_car(points)
    print(balance.to_string(index=False))
    print(points.to_string(index=False))


if __name__ == "__main__":
    main()
