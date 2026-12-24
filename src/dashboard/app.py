"""Phase 7: the dashboard.

Run from the project folder:
    .venv\\Scripts\\python.exe -m streamlit run src/dashboard/app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import mini_val

from src.dashboard import data, results_page, views
from src.detection.load_detections import load_results
from src.fusion.radar import load_radar
from src.fusion.setups import detect, load_config

SENSORS = {
    "camera": ("Camera", "Takes photos. Good at telling what things are."),
    "lidar": ("LiDAR", "Measures distance with laser light. Works in the dark."),
    "radar": ("Radar", "Measures speed with radio. Backs up the others."),
}
SETUP_NAMES = {
    "camera": "Camera only", "camera+radar": "Camera + radar", "lidar": "LiDAR only",
    "lidar+radar": "LiDAR + radar", "camera+lidar": "Camera + LiDAR", "camera+lidar+radar": "All three",
}
KEEP = ["scene", "moment", "camera_name", "min_score", "reach", "arrows", *(f"use_{s}" for s in SENSORS)]


@st.cache_resource(show_spinner="Loading the scenes. This takes a few seconds...")
def load_all():
    nusc = NuScenes(version="v1.0-mini", dataroot="data/nuscenes", verbose=False)
    return nusc, load_results("camera", "mini"), load_results("lidar", "mini"), load_radar(nusc)


@st.cache_data(show_spinner=False, max_entries=80)
def load_points(scene_name, sample_token):
    nusc = load_all()[0]
    return data.load_lidar(nusc, scene_name, nusc.get("sample", sample_token))


@st.cache_data
def load_conditions():
    return pd.read_csv("results/scene_conditions_mini.csv").set_index("scene_name")


def set_defaults():
    state = st.session_state
    state.setdefault("scene", "scene-0103")
    state.setdefault("moment", 10)
    state.setdefault("camera_name", "CAM_FRONT")
    state.setdefault("min_score", 0.3)
    state.setdefault("reach", 50)
    state.setdefault("arrows", True)
    state.setdefault("playing", False)
    state.setdefault("picked", None)  # map position of the clicked object
    for sensor in SENSORS:
        state.setdefault(f"use_{sensor}", True)
    for key in KEEP:  # keep choices while the other page is open
        state[key] = state[key]


def new_scene():
    st.session_state.update(moment=0, playing=False, picked=None)


def toggle_play():
    st.session_state.playing = not st.session_state.playing


def forget_object():
    st.session_state.picked = None


def object_clicked():
    points = st.session_state.bev.selection.points
    if points:
        _, x, y, camera = points[0]["customdata"]
        st.session_state.picked = (x, y)
        if camera:  # switch to the photo that shows this object
            st.session_state.camera_name = camera


def find_picked(objects):
    """Find the clicked object again, even if a sensor failure turned it from found to missed."""
    if st.session_state.picked is None or not objects:
        return None
    places = np.array([o["box"]["translation"][:2] for o in objects])
    distance = np.linalg.norm(places - np.array(st.session_state.picked), axis=1)
    return objects[int(distance.argmin())] if distance.min() < 2.5 else None


@st.fragment(run_every=1.0)
def play_next():
    """While playing, move one moment ahead every second."""
    if st.session_state.get("skip_first"):
        st.session_state.skip_first = False
        return
    st.session_state.step = True
    st.rerun()


def choose_scene(nusc):
    conditions = load_conditions()

    def scene_label(name):
        kind = conditions.loc[name, "condition"].replace("_", " and ").capitalize()
        return f"{kind}: {conditions.loc[name, 'description'].split(', ')[0]} ({name[-4:]})"

    scenes = {s["name"]: s for s in nusc.scene}
    last = scenes[st.session_state.scene]["nbr_samples"] - 1
    if st.session_state.pop("step", False):
        st.session_state.moment = (st.session_state.moment + 1) % (last + 1)

    left, middle, right, extra = st.columns([4, 1.2, 5, 1.3], vertical_alignment="bottom")
    left.selectbox("Drive", list(scenes), key="scene", format_func=scene_label, on_change=new_scene)
    middle.button("Pause" if st.session_state.playing else "Play", key="play", on_click=toggle_play,
                  icon=":material/pause:" if st.session_state.playing else ":material/play_arrow:",
                  type="primary", width="stretch")
    right.slider("Moment in the drive (two per second)", 0, last, key="moment")
    with extra.popover("Settings", width="stretch"):
        st.slider("Hide detections less certain than", 0.0, 1.0, step=0.05, key="min_score",
                  help="The model gives every detection a confidence from 0 to 1.")
        st.select_slider("Map size: metres in each direction", [20, 30, 40, 50], key="reach")
        st.toggle("Show movement arrows", key="arrows")
    return scenes[st.session_state.scene]


def choose_sensors():
    st.write("**Break a sensor and see what the car stops noticing:**")
    for column, (sensor, (name, job)) in zip(st.columns(3), SENSORS.items()):
        with column.container(border=True):
            working = st.toggle(f"**{name}**", key=f"use_{sensor}")
            st.caption(job if working else f":red[**{name} has failed.**] The car must cope without it.")
    return {s for s in SENSORS if st.session_state[f"use_{s}"]}


def headline(sensors, found, total):
    failed = [SENSORS[s][0] for s in SENSORS if s not in sensors]
    missed = total - found
    if not sensors & {"camera", "lidar"}:
        st.header("The car is blind")
        st.warning("Nothing is detected. Radar only supports the camera and LiDAR here. It cannot find "
                   "objects on its own, because this project has no radar detector.")
    elif failed:
        st.header(f"Without {' and '.join(failed)}, the car misses {missed} of {total} objects")
    else:
        st.header(f"With every sensor working, the car misses {missed} of {total} objects")


def legend(counts):
    chips = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:.5rem;margin-right:1.6rem">'
        f'<span style="width:1.5rem;height:.9rem;border:2px '
        f'{ {"solid": "solid", "dot": "dotted", "dash": "dashed"}[look["dash"]] } {look["colour"]};'
        f'background:{look["colour"]}4d;border-radius:3px"></span>'
        f'<b>{counts[status]}</b> {meaning}</span>'
        for (status, look), meaning in zip(views.STATUS.items(), (
            "found: real object, detected", "missed: real object, not detected",
            "false alarm: nothing labelled there")))
    st.html(f'<div style="font-size:1.05rem">{chips}</div>')


def object_card(nusc, sample, item, sources):
    look = views.STATUS[item["status"]]
    with st.container(border=True):
        picture, facts, close = st.columns([4, 6, 2])
        camera = data.best_camera(nusc, sample, item["box"])
        if camera:
            picture.image(views.close_up(nusc, sample, camera, item["box"]))
        else:
            picture.caption("Too close to the edge of every photo for a close-up.")
        facts.subheader(f"{item['number']} {item['name'].capitalize()}: {look['label'].lower()}")
        ahead, left = item["place"]
        where = (f"{abs(ahead):.0f} m {'ahead' if ahead > 0 else 'behind'}, "
                 f"{abs(left):.0f} m to the {'left' if left > 0 else 'right'}")
        lines = [f"**Where:** {where}"]
        if item["status"] == "missed":
            lines.append("**Why it matters:** this object is really there, but the working sensors did not report it.")
        else:
            lines.append(f"**Detected by:** {', '.join(sources)}")
            lines.append(f"**Confidence:** {item['box']['detection_score']:.0%}")
            speed = f"{item['speed'] * 3.6:.0f} km/h"
            if item["speed"] < 0.01:
                speed = "unknown (the camera cannot measure it)"
            lines.append(f"**Speed:** {speed}")
        facts.markdown("  \n".join(lines))
        close.button("Close", on_click=forget_object, key="close_card")


def compare_setups(counts, total, sensors):
    st.subheader("Every sensor combination")
    st.caption(f"How many of these {total} objects each one finds. Yours is in blue.")
    current = "+".join(s for s in SENSORS if s in sensors)
    order = sorted(SETUP_NAMES, key=lambda s: counts[s])
    fig = views.go.Figure(views.go.Bar(
        x=[counts[s] for s in order], y=[SETUP_NAMES[s] for s in order], orientation="h",
        marker_color=["#338ced" if s == current else "#3a4756" for s in order],
        texttemplate="%{x}", textposition="outside", cliponaxis=False,
        hovertemplate="%{y} finds %{x}<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, max(total, 1) * 1.05])
    fig.update_yaxes(showgrid=False)
    results_page.style(fig, height=215).update_layout(hovermode="closest", margin={"t": 5, "b": 5})
    st.plotly_chart(fig, key="setups", config={"displayModeBar": False})


def show_drive():
    nusc, camera_boxes, lidar_boxes, radar = load_all()
    scene = choose_scene(nusc)
    sensors = choose_sensors()
    state, config = st.session_state, load_config()

    sample = data.scene_samples(nusc, scene)[state.moment]
    token, pose = sample["token"], data.car_pose(nusc, sample)
    radar_points = radar.get(token) if "radar" in sensors else None

    # The real fusion code runs here every time something changes.
    boxes = detect(sensors, camera_boxes[token], lidar_boxes[token], radar_points, config)
    detections = data.near_car([b for b in boxes if b["detection_score"] >= state.min_score], pose)
    truth = data.near_car(data.true_boxes(nusc, sample), pose)
    objects = data.compare(detections, truth, pose, lambda box: data.pixels_in(
        nusc, sample, state.camera_name, box) is not None)
    counts = {s: sum(o["status"] == s for o in objects) for s in views.STATUS}
    picked = find_picked(objects)
    chosen = picked["number"] if picked else None

    headline(sensors, counts["found"], len(truth))
    legend(counts)

    left, right = st.columns([6, 5], gap="medium")
    with left:
        st.subheader("What the camera sees")
        st.segmented_control("Look towards", list(data.CAMERAS), key="camera_name", required=True,
                             format_func=data.CAMERAS.get, label_visibility="collapsed")
        st.image(views.photo_view(nusc, sample, state.camera_name, objects, chosen, "camera" in sensors))
        if "camera" not in sensors:
            st.caption("The camera has failed. The car cannot use this photo; it is only here for you.")
        else:
            st.caption("Each number is the same object on the map. 1 is the nearest in this photo.")
        if picked:  # the card takes the chart's place, so the map does not jump
            sources = data.seen_by(picked["box"], sensors, camera_boxes[token], lidar_boxes[token],
                                   radar_points, config) if picked["status"] != "missed" else []
            object_card(nusc, sample, picked, sources)
        else:
            compare_setups(data.found_by_each_setup(
                camera_boxes[token], lidar_boxes[token], radar.get(token), truth, pose,
                state.min_score, config), len(truth), sensors)
    with right:
        st.subheader("The same moment from above")
        st.caption("Imagine a drone looking straight down. Our car is in the middle, driving upwards. "
                   "The blue area is what the photo shows. **Click any object for a close-up.**")
        best = {o["number"]: data.best_camera(nusc, sample, o["box"]) for o in objects}
        lidar = load_points(scene["name"], token) if "lidar" in sensors else None
        st.plotly_chart(
            views.birds_eye_view(pose, objects, chosen, lidar, radar_points["xy"] if radar_points else None,
                                 data.camera_wedge(nusc, sample, state.camera_name), best,
                                 state.reach, state.arrows),
            key="bev", on_select=object_clicked, selection_mode="points",
            config={"displayModeBar": False, "scrollZoom": True})
        st.caption("Grey dots: things LiDAR touched. Purple diamonds: radar echoes. "
                   "Coloured dots: people, cones and bikes. Arrows: where it will be in one second. Scroll to zoom, drag to move.")

    with st.expander("How is this counted?"):
        st.write(f"Only objects within {data.MAX_RANGE} m of the car count. An object is found when a "
                 f"detection of the same type is within {data.FOUND_DISTANCE:.0f} m of it. This is one "
                 "moment, as an example. The accuracy page has the proper test on 100 drives.")
    if scene["name"] not in mini_val:
        st.info("The detectors were trained on this drive, so they look better here than on new roads. "
                "For a fair example, choose drive 0103 or 0916.")
    if state.playing:
        state.skip_first = True
        play_next()


st.set_page_config(page_title="Blind Spot", page_icon=":material/visibility_off:", layout="wide")
st.html("<style>.block-container {padding-top: 2.6rem; padding-bottom: 2rem; max-width: 1500px;}</style>")
set_defaults()
title, pages = st.columns([3, 2], vertical_alignment="bottom")
title.title("Blind Spot")
title.write("What does a self-driving car miss when its camera, LiDAR or radar fails?")
page = pages.segmented_control("Page", ["Watch a drive", "Accuracy", "Data"], default="Watch a drive",
                               key="page", required=True, label_visibility="collapsed")
if page == "Accuracy":
    results_page.accuracy()
elif page == "Data":
    results_page.analytics()
else:
    show_drive()
st.caption("Recorded nuScenes data, non-commercial use. Detections by Megvii (LiDAR) and Mapillary (camera); "
           "the fusion runs live in this project.")
