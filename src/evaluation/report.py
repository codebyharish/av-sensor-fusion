"""Phases 6 and 8: draw the results chart and fill the README tables from the CSV files.

Run from the project folder:
    .venv\\Scripts\\python.exe -m src.evaluation.report
"""
import re
from pathlib import Path

import pandas as pd

from src.analytics.style import AQUA, BLUE, ORANGE, add_title, plt, save

COLOURS = {"camera": BLUE, "lidar": ORANGE, "camera+lidar": AQUA}
LABELS = {"camera": "Camera", "lidar": "LiDAR", "radar": "Radar"}


def nice(setup):
    return " + ".join(LABELS[s] for s in setup.split("+"))


def draw(table):
    conditions = list(table["condition"].unique())
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (setup, colour) in enumerate(COLOURS.items()):
        rows = table[table["setup"] == setup].set_index("condition").loc[conditions]
        places = [c + (i - 1) * 0.22 for c in range(len(conditions))]
        ax.bar(places, rows["mAP"], width=0.2, color=colour, label=nice(setup))
        for x, value in zip(places, rows["mAP"]):
            ax.text(x, value, f"{value:.2f}", ha="center", va="bottom", fontsize=10)
    scenes = table.drop_duplicates("condition").set_index("condition")
    ax.set_xticks(range(len(conditions)), [
        f"{c.capitalize()}\n{scenes.loc[c, 'scenes']} scenes, {scenes.loc[c, 'classes']} classes"
        for c in conditions])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, ncols=3, loc="upper right", bbox_to_anchor=(1, 1.12))
    add_title(ax, "Detection accuracy (mAP) by condition", "Held-out test scenes; higher is better")
    save(fig, "results/sensor_comparison.png")


def markdown(table):
    lines = ["| Sensors | Condition | Scenes | Frames | Classes | mAP | NDS | mAVE (m/s) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(f"| {nice(r.setup)} | {r.condition} | {r.scenes} | {r.frames} | {r.classes} "
                     f"| {r.mAP:.3f} | {r.NDS:.3f} | {r.mAVE:.2f} |")
    return "\n".join(lines)


def markdown_scores(table):
    lines = ["| Scores | Condition | Scenes | Frames | Classes | mAP | NDS | mAVE (m/s) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(f"| {r.scores.capitalize()} | {r.condition} | {r.scenes} | {r.frames} | {r.classes} "
                     f"| {r.mAP:.3f} | {r.NDS:.3f} | {r.mAVE:.2f} |")
    return "\n".join(lines)


def findings():
    """The headline sentences, with every number read from the result files."""
    main = pd.read_csv("results/sensor_comparison.csv").set_index(["setup", "condition"])["mAP"]
    scores = pd.read_csv("results/rescoring_comparison.csv").set_index(["scores", "condition"])["mAP"]
    scenes = pd.read_csv("results/sensor_comparison.csv").drop_duplicates("condition").set_index("condition")["scenes"]
    bench = pd.read_csv("results/spark_benchmark.csv")
    bench = bench[bench["test"] == "data size"].set_index(["tool", "points"])["seconds"]
    small, big = bench["Spark"].index.min(), bench["Spark"].index.max()
    return "\n".join([
        f"Accuracy is mAP on {scenes['all']} held-out scenes (night: {scenes['night']}, rain: {scenes['rain']}).",
        "",
        f"- **Fusion helps:** {main['lidar', 'all']:.3f} with LiDAR alone, {main['camera+lidar', 'all']:.3f} with the "
        f"camera added, {scores['learned', 'all']:.3f} with learned scores.",
        f"- **Losing LiDAR hurts most:** the camera alone reaches {main['camera', 'all']:.3f}.",
        f"- **Night is hardest for the camera:** {main['camera', 'night']:.3f}, against {main['lidar', 'night']:.3f} for LiDAR.",
        f"- **Rain:** fusion still helps, from {main['lidar', 'rain']:.3f} to {main['camera+lidar', 'rain']:.3f}.",
        f"- **Spark pays off on larger data:** {bench['Spark', big]:.2f} s against {bench['pandas', big]:.2f} s for pandas "
        f"on {big / 1e6:.0f} million points. On {small / 1e6:.1f} million, pandas was faster "
        f"({bench['pandas', small]:.2f} s against {bench['Spark', small]:.2f} s).",
    ])


def fill_readme(name, text):
    path = Path("README.md")
    readme = path.read_text(encoding="utf-8")
    pattern = rf"(<!-- {name}:start -->\n).*?(\n<!-- {name}:end -->)"
    assert re.search(pattern, readme, flags=re.S), f"README has no {name} markers"
    path.write_text(re.sub(pattern, lambda m: m[1] + text + m[2], readme, flags=re.S), encoding="utf-8")


def main():
    table = pd.read_csv("results/sensor_comparison.csv")
    draw(table)
    fill_readme("main-table", markdown(table))
    fill_readme("radar-table", markdown(pd.read_csv("results/radar_comparison.csv")))
    fill_readme("findings", findings())
    fill_readme("rescoring-table", markdown_scores(pd.read_csv("results/rescoring_comparison.csv")))
    print("README tables updated")


if __name__ == "__main__":
    main()
