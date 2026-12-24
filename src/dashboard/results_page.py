"""The results page: interactive charts made from the CSV files in results/."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.views import GRID, PANEL, SOFT, TEXT

BLUE, ORANGE, AQUA, VIOLET = "#338ced", "#e76624", "#00a888", "#9085e9"
SETUP_LOOK = {"camera": ("Camera only", BLUE), "lidar": ("LiDAR only", ORANGE),
              "camera+lidar": ("Camera + LiDAR", AQUA)}
SCORES_LOOK = {"rules": ("Fixed formula", AQUA), "learned": ("Learned scores", VIOLET)}
MEASURES = {
    "Objects found correctly (mAP)": ("mAP", "Higher is better. 1.00 would be perfect."),
    "Overall score (NDS)": ("NDS", "Higher is better. Half accuracy, half position, size, angle and speed."),
    "Speed error in m/s (mAVE)": ("mAVE", "Lower is better. The camera files contain no speeds at all."),
}


def style(fig, height=380):
    fig.update_layout(height=height, paper_bgcolor=PANEL, plot_bgcolor=PANEL, font_color=TEXT,
                      margin={"l": 20, "r": 20, "t": 50, "b": 20}, hovermode="x unified",
                      hoverlabel={"font": {"size": 14}},
                      legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0})
    fig.update_xaxes(gridcolor=GRID, color=SOFT, automargin=True)
    fig.update_yaxes(gridcolor=GRID, color=SOFT, zeroline=False, automargin=True)
    return fig


def grouped_bars(table, across, value, group="setup", look=SETUP_LOOK, digits=2):
    fig = go.Figure()
    for name, (label, colour) in look.items():
        rows = table[table[group] == name]
        fig.add_bar(x=rows[across].str.replace("_", " ").str.capitalize(), y=rows[value], name=label,
                    marker_color=colour, texttemplate=f"%{{y:.{digits}f}}", textposition="outside",
                    hovertemplate=f"%{{y:.3f}}<extra>{label}</extra>", cliponaxis=False)
    fig.update_layout(bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(visible=False)
    return style(fig)


def accuracy():
    table = pd.read_csv("results/sensor_comparison.csv")
    everything = table[table["condition"] == "all"].set_index("setup")["mAP"]
    st.header(f"Fusion lifts accuracy from {everything['lidar']:.2f} to {everything['camera+lidar']:.2f}")
    st.write("Tested on 100 driving scenes that were never used to tune the fusion.")

    chosen = st.segmented_control("Measure", list(MEASURES), default=list(MEASURES)[0], required=True,
                                  key="measure", label_visibility="collapsed")
    column, meaning = MEASURES[chosen]
    st.caption(meaning)
    st.plotly_chart(grouped_bars(table, "condition", column), key="by_condition")
    scenes = table.drop_duplicates("condition").set_index("condition")["scenes"]
    st.caption("Scenes: " + ", ".join(f"{c} {n}" for c, n in scenes.items())
               + ". Night has only 7 of the 10 object types, so compare the sensors within night, "
                 "not night against day.")

    st.header("Which objects does each sensor find?")
    condition = st.segmented_control("Condition", ["all", "day", "night", "rain"], default="all",
                                     required=True, key="class_condition", format_func=str.capitalize,
                                     label_visibility="collapsed")
    per_class = pd.read_csv("results/sensor_comparison_by_class.csv")
    per_class = per_class[per_class["condition"] == condition]
    st.plotly_chart(grouped_bars(per_class, "class", "AP"), key="by_class")

    learned = pd.read_csv("results/rescoring_comparison.csv")
    everything = learned[learned["condition"] == "all"].set_index("scores")["mAP"]
    st.header(f"A small trained model lifts it again, to {everything['learned']:.2f}")
    st.write("It learned from 50 other scenes how far to trust each box. The boxes are the same; only their "
             "scores change. Both charts show camera + LiDAR. "
             "The drive viewer uses the fixed formula.")
    st.plotly_chart(grouped_bars(learned, "condition", "mAP", "scores", SCORES_LOOK), key="learned_condition")
    learned_class = pd.read_csv("results/rescoring_by_class.csv")
    learned_class = learned_class[learned_class["condition"] == condition]
    st.write(f"**By object type, {condition}**")
    st.plotly_chart(grouped_bars(learned_class, "class", "AP", "scores", SCORES_LOOK), key="learned_class")
    st.caption("It is not better everywhere: at night, pedestrians got worse. Night has only 10 scenes.")

    with st.expander("See the numbers, including the small radar test"):
        st.dataframe(table, hide_index=True)
        st.write("**With radar:** only 2 scenes, which is too few for conclusions.")
        st.dataframe(pd.read_csv("results/radar_comparison.csv").drop(columns="warning"), hide_index=True)


def analytics():
    points = pd.read_csv("results/lidar_points_per_car.csv")
    st.header("LiDAR sees far less of a car that is far away")
    st.write("Average number of laser points landing on one car. Each step up the scale is 10 times more.")
    fig = go.Figure()
    for group, colour in (("day", BLUE), ("night", ORANGE), ("rain", AQUA)):
        rows = points[points["group"] == group]
        fig.add_scatter(x=[f"{d}-{d + 10} m" for d in rows["distance_from_m"]], y=rows["mean_lidar_points"],
                        name=group.capitalize(), line={"color": colour, "width": 3}, marker={"size": 9},
                        hovertemplate="%{y:.1f} points<extra>" + group.capitalize() + "</extra>")
    fig.update_yaxes(type="log", tickvals=[1, 10, 100, 1000], title="points per car")
    st.plotly_chart(style(fig), key="points_chart")

    left, right = st.columns(2, gap="large")
    with left:
        st.header("Spark wins once the data gets big")
        st.write("Seconds to summarise LiDAR points. Lower is better.")
        bench = pd.read_csv("results/spark_benchmark.csv")
        bench = bench[bench["test"] == "data size"].sort_values("points")
        fig = go.Figure()
        for tool, colour in (("Spark", BLUE), ("pandas", ORANGE), ("Plain Python", AQUA)):
            rows = bench[bench["tool"] == tool]
            fig.add_scatter(x=rows["points"] / 1e6, y=rows["seconds"], name=tool, marker={"size": 9},
                            line={"color": colour, "width": 3},
                            hovertemplate="%{y:.2f} s<extra>" + tool + "</extra>")
        fig.update_xaxes(title="million points")
        fig.update_yaxes(type="log", tickvals=[0.1, 1, 10], title="seconds")
        st.plotly_chart(style(fig), key="spark_chart")
    with right:
        st.header("Some objects are rare in the data")
        st.write("Labelled objects of each type across 850 scenes.")
        balance = pd.read_csv("results/class_balance.csv").iloc[::-1]
        fig = go.Figure(go.Bar(
            x=balance["labels"], y=balance["detection_class"].str.replace("_", " "), orientation="h",
            marker_color=BLUE, texttemplate="%{x:,}", textposition="outside", cliponaxis=False,
            hovertemplate="%{x:,} labels<extra></extra>"))
        fig.update_xaxes(visible=False, range=[0, balance["labels"].max() * 1.2])
        st.plotly_chart(style(fig).update_layout(hovermode="closest"), key="class_chart")
