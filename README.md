# Blind Spot: AV Sensor Fusion

**Robust 3D Object Detection for Autonomous Vehicles Using Camera-LiDAR-Radar Fusion and Apache Spark**

Big Data Analytics course project by a team of three.

**Question:** how much does each sensor help 3D object detection in day, night and rain, and when a sensor fails?

![Dashboard demo: LiDAR fails, then a car is clicked for a close-up](results/demo.gif)

## Objectives

1. Build a PySpark pipeline that converts raw driving data into partitioned Parquet tables.
2. Analyse the data and compare Spark with pandas and plain Python.
3. Combine camera, LiDAR and radar information with late fusion.
4. Measure accuracy by day, night, rain and sensor failure, using the official nuScenes metrics.
5. Show the results in an interactive dashboard.

## Project outcomes

- A Spark pipeline whose row counts all match the official nuScenes devkit (`results/row_counts_*.csv`).
- A benchmark showing when Spark is worth using, and when pandas is the better choice.
- A camera, LiDAR and radar fusion method, with a trained model that rescores its boxes.
- Accuracy results for each sensor and condition, on scenes kept apart from tuning.
- **Blind Spot**, a dashboard where any sensor can be switched off to see what the car misses.

### Main findings

<!-- findings:start -->
Accuracy is mAP on 100 held-out scenes (night: 10, rain: 18).

- **Fusion helps:** 0.504 with LiDAR alone, 0.557 with the camera added, 0.594 with learned scores.
- **Losing LiDAR hurts most:** the camera alone reaches 0.293.
- **Night is hardest for the camera:** 0.155, against 0.394 for LiDAR.
- **Rain:** fusion still helps, from 0.464 to 0.520.
- **Spark pays off on larger data:** 0.40 s against 0.86 s for pandas on 14 million points. On 1.4 million, pandas was faster (0.08 s against 0.23 s).
<!-- findings:end -->

## Approach

1. PySpark converts nuScenes data to Parquet and runs analytics on it.
2. Published 3D boxes from two pretrained detectors are loaded: Megvii (LiDAR) and Mapillary (camera).
3. Late fusion merges the boxes and uses radar points as supporting evidence.
4. A small trained model learns better confidence scores for the merged boxes.
5. The official nuScenes metrics are computed per condition and per sensor setup.
6. A Streamlit dashboard shows recorded scenes with sensors switched on or off.

```
nuScenes --> PySpark --> Parquet --> analytics and Spark benchmark
Camera boxes (Mapillary) --|
LiDAR boxes (Megvii) ------|--> late fusion --> evaluation --> dashboard
Radar points --------------|
```

| Folder | What it holds |
|---|---|
| `src/ingestion` | Spark jobs: raw data to Parquet |
| `src/analytics` | Charts and the Spark benchmark |
| `src/detection` | Loads the published detections |
| `src/fusion` | Box matching, radar support and learned rescoring |
| `src/evaluation` | Tuning, scoring and the result tables |
| `src/dashboard` | The Streamlit app |
| `configs` | Fusion settings and the scene split |
| `results` | Every number and chart shown here |
| `tests` | Automated checks |

## Team

| Member | Responsible for |
|---|---|
| [@codebyharish](https://github.com/codebyharish) | Sensor fusion, trained rescoring model, evaluation and documentation |
| [@manoranjaan-cpp](https://github.com/manoranjaan-cpp) | Spark data pipeline, data analysis and benchmark |
| [@cobaltgokul](https://github.com/cobaltgokul) | Blind Spot dashboard and its tests |

## Setup (Windows)

Needs Python 3.12 and Java 17 or 21.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
```

Spark on Windows also needs `winutils.exe` and `hadoop.dll` in `tools/hadoop/bin`
(from [cdarlint/winutils](https://github.com/cdarlint/winutils), `hadoop-3.3.6`; unofficial builds).

## Run the pipeline

The data is not included in this repository. Register on [nuScenes](https://www.nuscenes.org/nuscenes#download)
and download the `v1.0-mini` set and the `v1.0-trainval` metadata into `data/nuscenes`. The Megvii and
Mapillary detection files are linked under Credits. Then run:

```powershell
.\.venv\Scripts\python.exe -m src.ingestion.build_parquet mini
.\.venv\Scripts\python.exe -m src.ingestion.build_parquet trainval
.\.venv\Scripts\python.exe -m src.ingestion.check_counts mini
.\.venv\Scripts\python.exe -m src.ingestion.check_counts trainval
.\.venv\Scripts\python.exe -m src.analytics.charts
.\.venv\Scripts\python.exe -m src.analytics.benchmark
.\.venv\Scripts\python.exe -m src.detection.load_detections <folder with the two detection zips>
.\.venv\Scripts\python.exe -m src.fusion.run_mini
.\.venv\Scripts\python.exe -m src.evaluation.prepare
.\.venv\Scripts\python.exe -m src.evaluation.run_evaluation check
.\.venv\Scripts\python.exe -m src.evaluation.tune
.\.venv\Scripts\python.exe -m src.evaluation.run_evaluation main
.\.venv\Scripts\python.exe -m src.evaluation.run_evaluation radar
.\.venv\Scripts\python.exe -m src.evaluation.rescoring check
.\.venv\Scripts\python.exe -m src.evaluation.rescoring test
.\.venv\Scripts\python.exe -m src.evaluation.report
```

## Open the dashboard

Double-click `start_dashboard.bat`, or run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
```

Then open http://localhost:8501. Switch sensors off to simulate a failure, press Play to watch a drive,
and click any object on the map for a close-up.

## Results

The findings and tables are filled in from `results/` by `src/evaluation/report.py`.

mAP measures how many objects are found correctly (higher is better). NDS is the overall nuScenes score
(higher is better). mAVE is the speed error (lower is better).

### Camera, LiDAR and fusion

Scored on 100 validation scenes that were not used for tuning. Compare sensors within one
condition: night scenes contain only 7 of the 10 classes, so night and day scores are not
directly comparable.

![Accuracy by condition](results/sensor_comparison.png)

<!-- main-table:start -->
| Sensors | Condition | Scenes | Frames | Classes | mAP | NDS | mAVE (m/s) |
|---|---|---|---|---|---|---|---|
| Camera | all | 100 | 4013 | 10 | 0.293 | 0.367 | 1.30 |
| Camera | day | 74 | 2968 | 10 | 0.296 | 0.366 | 1.30 |
| Camera | night | 10 | 400 | 7 | 0.155 | 0.269 | 1.75 |
| Camera | rain | 18 | 725 | 10 | 0.294 | 0.371 | 1.52 |
| LiDAR | all | 100 | 4013 | 10 | 0.504 | 0.617 | 0.23 |
| LiDAR | day | 74 | 2968 | 10 | 0.502 | 0.610 | 0.24 |
| LiDAR | night | 10 | 400 | 7 | 0.394 | 0.563 | 0.24 |
| LiDAR | rain | 18 | 725 | 10 | 0.464 | 0.607 | 0.23 |
| Camera + LiDAR | all | 100 | 4013 | 10 | 0.557 | 0.640 | 0.24 |
| Camera + LiDAR | day | 74 | 2968 | 10 | 0.555 | 0.633 | 0.25 |
| Camera + LiDAR | night | 10 | 400 | 7 | 0.445 | 0.583 | 0.25 |
| Camera + LiDAR | rain | 18 | 725 | 10 | 0.520 | 0.628 | 0.26 |
<!-- main-table:end -->

### Learned scores against the fixed formula

A small scikit-learn model (gradient-boosted trees) replaces the formula that combines the camera and
LiDAR scores. It is trained on the 50 tuning scenes and tested on the same 100 scenes as above. The boxes
are identical; only their scores change. It was first checked inside the tuning scenes with 5-fold
cross-validation, split by scene (`results/rescoring_check.csv`).

<!-- rescoring-table:start -->
| Scores | Condition | Scenes | Frames | Classes | mAP | NDS | mAVE (m/s) |
|---|---|---|---|---|---|---|---|
| Rules | all | 100 | 4013 | 10 | 0.557 | 0.640 | 0.24 |
| Rules | day | 74 | 2968 | 10 | 0.555 | 0.633 | 0.25 |
| Rules | night | 10 | 400 | 7 | 0.445 | 0.583 | 0.25 |
| Rules | rain | 18 | 725 | 10 | 0.520 | 0.628 | 0.26 |
| Learned | all | 100 | 4013 | 10 | 0.594 | 0.658 | 0.24 |
| Learned | day | 74 | 2968 | 10 | 0.591 | 0.652 | 0.24 |
| Learned | night | 10 | 400 | 7 | 0.473 | 0.591 | 0.29 |
| Learned | rain | 18 | 725 | 10 | 0.578 | 0.653 | 0.25 |
<!-- rescoring-table:end -->

It is not better everywhere: at night, pedestrian accuracy and speed error got worse
(`results/rescoring_by_class.csv`).

### With radar: too small for conclusions

Only 2 scenes have both radar data and fair detections, so this only shows that the code works.

<!-- radar-table:start -->
| Sensors | Condition | Scenes | Frames | Classes | mAP | NDS | mAVE (m/s) |
|---|---|---|---|---|---|---|---|
| Camera | all | 2 | 81 | 7 | 0.377 | 0.414 | 1.41 |
| LiDAR | all | 2 | 81 | 7 | 0.708 | 0.768 | 0.16 |
| Camera + LiDAR | all | 2 | 81 | 7 | 0.777 | 0.802 | 0.16 |
| Camera + Radar | all | 2 | 81 | 7 | 0.382 | 0.432 | 0.84 |
| LiDAR + Radar | all | 2 | 81 | 7 | 0.707 | 0.767 | 0.16 |
| Camera + LiDAR + Radar | all | 2 | 81 | 7 | 0.774 | 0.800 | 0.16 |
<!-- radar-table:end -->

### Big data results

![Runtime of Spark, pandas and plain Python](results/spark_benchmark.png)

![LiDAR points per car by distance](results/lidar_points_per_car.png)

![Labels per class](results/class_balance.png)

## Limitations

- Radar only supports the camera and LiDAR detections. There is no radar-only detector.
- Night results come from only 10 scenes, so they are uncertain.
- The camera detections contain no velocity (always zero), which raises camera mAVE and lowers its NDS.
- Detections are published outputs of pretrained models. This project did not train or run the detectors.
- The learned rescoring model is used in the evaluation only. The dashboard drive viewer uses the fixed formula.
- Setups with radar are scored on only 2 scenes, which is too few for conclusions.
- The best fusion settings were at the edge of the values tried, so better settings may exist.
- The Spark benchmark ran on one laptop, not on a cluster, and leaves out Spark's start-up time.
- Most dashboard scenes were used to train the detectors, so they look better there. The app says which are fair.
- Works on recorded data only, and makes no claims about real-world road safety.

## Credits

- [nuScenes](https://www.nuscenes.org/) dataset and devkit (non-commercial use)
- Fonts: [Saira](https://fonts.google.com/specimen/Saira) and [Figtree](https://fonts.google.com/specimen/Figtree), SIL Open Font License
- Megvii (LiDAR) and Mapillary (camera) detections, [released by nuScenes](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/tracking/README.md#baselines)
