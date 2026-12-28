"""Phase 3: time the same query in Spark, pandas and plain Python.

Query: count LiDAR points and average their intensity for each 10 m distance ring.
Every tool reads the same Parquet files and gives the same answer.

Run from the project folder, with nothing else running:
    .venv\\Scripts\\python.exe -m src.analytics.benchmark
"""
import math
import statistics
import time
from collections import defaultdict

import pandas as pd
import pyarrow.dataset as ds
from pyspark.sql import functions as F

from src.analytics.style import AQUA, BLUE, ORANGE, add_title, plt, save
from src.ingestion.spark_session import get_spark

LIDAR = "data/parquet/mini/lidar"
COLUMNS = ["x", "y", "intensity"]
SCENE_COUNTS = [1, 2, 5, 10]
CORE_COUNTS = [1, 2, 4, 8]
REPEATS = 3


def run_spark(spark, folders):
    ring = F.floor(F.sqrt(F.col("x") ** 2 + F.col("y") ** 2) / 10)
    rows = (
        spark.read.parquet(*folders).select(*COLUMNS)
        .groupBy(ring.alias("ring")).agg(F.count("*"), F.avg("intensity")).collect()
    )
    return {int(r[0]): (r[1], r[2]) for r in rows}


def run_pandas(folders):
    table = pd.concat(ds.dataset(f).to_table(columns=COLUMNS).to_pandas() for f in folders)
    table = table.astype("float64")
    ring = (table["x"] ** 2 + table["y"] ** 2) ** 0.5 // 10
    grouped = table["intensity"].groupby(ring).agg(["count", "mean"])
    return {int(k): (int(r["count"]), r["mean"]) for k, r in grouped.iterrows()}


def run_plain_python(folders):
    count, total = defaultdict(int), defaultdict(float)
    for folder in folders:
        for batch in ds.dataset(folder).to_batches(columns=COLUMNS):
            for x, y, intensity in zip(*(batch.column(c).to_pylist() for c in COLUMNS)):
                ring = int(math.sqrt(x * x + y * y) // 10)
                count[ring] += 1
                total[ring] += intensity
    return {r: (count[r], total[r] / count[r]) for r in count}


def time_it(function, *args):
    """Middle value of a few runs, so one slow run does not decide the result."""
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        answer = function(*args)
        times.append(time.perf_counter() - start)
    return statistics.median(times), answer


def check_same(answer, expected):
    assert answer.keys() == expected.keys()
    for ring, (count, mean) in expected.items():
        assert answer[ring][0] == count
        assert math.isclose(answer[ring][1], mean, rel_tol=1e-6)


def draw(table):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"wspace": 0.25})

    size_rows = table[table["test"] == "data size"]
    for tool, colour in {"Spark": BLUE, "pandas": ORANGE, "Plain Python": AQUA}.items():
        rows = size_rows[size_rows["tool"] == tool]
        left.plot(rows["points"] / 1e6, rows["seconds"], color=colour, linewidth=2, marker="o",
                  markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=tool)
    left.set_yscale("log")
    left.yaxis.set_major_formatter(lambda value, _: f"{value:g}")
    left.set_xlabel("LiDAR points (millions)")
    left.set_ylabel("Seconds (log scale)")
    left.grid(axis="y")
    left.legend(frameon=False)
    add_title(left, "Time against data size", f"Spark on {max(CORE_COUNTS)} cores; lower is better")

    core_rows = table[table["test"] == "cores"]
    right.bar(core_rows["cores"].astype(int).astype(str), core_rows["seconds"], color=BLUE, width=0.35)
    for position, value in enumerate(core_rows["seconds"]):
        right.text(position, value, f"{value:.2f}", ha="center", va="bottom", fontsize=10)
    right.set_yticks([])
    right.spines["left"].set_visible(False)
    right.set_xlabel("Spark cores")
    add_title(right, "Spark time against cores", "Seconds for all 10 mini scenes; lower is better")
    save(fig, "results/spark_benchmark.png")


def main():
    all_folders = sorted({f.rsplit("/", 1)[0] for f in ds.dataset(LIDAR, partitioning="hive").files})
    rows, expected = [], {}

    for size in SCENE_COUNTS:
        folders = all_folders[:size]
        points = sum(ds.dataset(f).count_rows() for f in folders)
        for tool, function in (("pandas", run_pandas), ("Plain Python", run_plain_python)):
            seconds, answer = time_it(function, folders)
            if tool == "pandas":
                expected[size] = answer
            check_same(answer, expected[size])
            # cores left blank: these run in one process, but file reading uses extra threads
            rows.append(("data size", tool, None, size, points, seconds))
            print(rows[-1], flush=True)

    for cores in CORE_COUNTS:
        start = time.perf_counter()
        spark = get_spark("benchmark", cores=cores)
        try:
            run_spark(spark, all_folders)  # first run includes one-off start-up work: not timed
            print(f"Spark start-up and warm-up: {time.perf_counter() - start:.1f} s", flush=True)
            seconds, answer = time_it(run_spark, spark, all_folders)
            check_same(answer, expected[len(all_folders)])
            rows.append(("cores", "Spark", cores, len(all_folders), points, seconds))
            print(rows[-1], flush=True)
            if cores == max(CORE_COUNTS):
                for size in SCENE_COUNTS:
                    folders = all_folders[:size]
                    seconds, answer = time_it(run_spark, spark, folders)
                    check_same(answer, expected[size])
                    size_points = sum(count for count, _ in expected[size].values())
                    rows.append(("data size", "Spark", cores, size, size_points, seconds))
                    print(rows[-1], flush=True)
        finally:
            spark.stop()

    table = pd.DataFrame(rows, columns=["test", "tool", "cores", "scenes", "points", "seconds"])
    table["seconds"] = table["seconds"].round(3)
    table["cores"] = table["cores"].astype("Int64")
    table.to_csv("results/spark_benchmark.csv", index=False)
    draw(table)


if __name__ == "__main__":
    main()
