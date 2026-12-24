"""Phase 0 smoke tests: is the CPU environment usable?"""
import importlib

import pytest


@pytest.mark.parametrize(
    "package",
    ["nuscenes", "numpy", "cv2", "pandas", "pyarrow", "sklearn", "streamlit", "plotly"],
)
def test_package_imports(package):
    importlib.import_module(package)


def test_spark_writes_and_reads_parquet(tmp_path):
    from src.ingestion.spark_session import get_spark

    spark = get_spark("setup-test", cores=2)
    try:
        path = (tmp_path / "numbers").as_posix()
        spark.range(1000).write.parquet(path)
        assert spark.read.parquet(path).count() == 1000
    finally:
        spark.stop()
