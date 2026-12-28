"""Start Spark with the settings this Windows PC needs."""
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession

PROJECT = Path(__file__).resolve().parents[2]


def get_spark(app_name="av-sensor-fusion", cores=8):
    if sys.platform == "win32":
        # Spark needs winutils.exe and hadoop.dll to write files on Windows.
        hadoop = PROJECT / "tools" / "hadoop"
        os.environ["HADOOP_HOME"] = str(hadoop)
        windows = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
        os.environ["PATH"] = os.pathsep.join([str(hadoop / "bin"), os.environ["PATH"], str(windows)])

    # Spark's Python workers must use this environment and find our src folder.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYTHONPATH"] = str(PROJECT)

    spark = (
        SparkSession.builder.master(f"local[{cores}]")
        .appName(app_name)
        .config("spark.driver.host", "localhost")  # this PC's name contains "_"
        .config("spark.driver.memory", "5g")
        .config("spark.sql.shuffle.partitions", 16)  # default 200 is too many for one PC
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", 200_000)
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark
