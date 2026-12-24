"""Use the dashboard like a visitor would and check that it reacts."""
from pathlib import Path

import pytest
from nuscenes.nuscenes import NuScenes
from streamlit.testing.v1 import AppTest

APP = Path("src/dashboard/app.py").resolve()

pytestmark = pytest.mark.skipif(
    not Path("data/detections/megvii/megvii_mini.json").exists(), reason="data not prepared")


def headline(app):
    assert not app.exception, app.exception
    return app.header[0].value


def test_switches_change_the_detections():
    app = AppTest.from_file(APP, default_timeout=60).run()
    everything = headline(app)
    app.toggle(key="use_lidar").set_value(False).run()
    lidar_failed = headline(app)
    assert "Without LiDAR" in lidar_failed

    app.toggle(key="use_camera").set_value(False).run()
    assert headline(app) == "The car is blind"
    assert "no radar detector" in app.warning[0].value

    app.toggle(key="use_lidar").set_value(True).run()
    assert "Without Camera" in headline(app)
    missed = [int(text.split("misses ")[1].split()[0]) for text in (everything, lidar_failed)]
    assert missed[0] < missed[1]


def test_choices_survive_a_page_change():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.toggle(key="use_lidar").set_value(False).run()
    for page in ("Accuracy", "Data"):
        app.segmented_control(key="page").set_value(page).run()
        assert len(app.header) >= 2 and not app.exception
    app.segmented_control(key="page").set_value("Watch a drive").run()
    assert "Without LiDAR" in headline(app)


def test_clicked_object_opens_a_card_and_stays_picked_when_a_sensor_fails():
    app = AppTest.from_file(APP, default_timeout=60).run()
    nusc = NuScenes(version="v1.0-mini", dataroot="data/nuscenes", verbose=False)
    scene = next(s for s in nusc.scene if s["name"] == "scene-0103")
    sample = nusc.get("sample", scene["first_sample_token"])
    for _ in range(10):
        sample = nusc.get("sample", sample["next"])
    car = next(a for a in (nusc.get("sample_annotation", t) for t in sample["anns"])
               if a["category_name"] == "vehicle.car" and a["num_lidar_pts"] > 100)

    app.session_state["picked"] = tuple(car["translation"][:2])
    app.run()
    assert any("Car: found" in s.value for s in app.subheader)
    app.toggle(key="use_lidar").set_value(False).run()
    assert any("Car: " in s.value for s in app.subheader)
    app.button(key="close_card").click().run()
    assert not any("Car: " in s.value for s in app.subheader)


def test_every_scene_opens():
    app = AppTest.from_file(APP, default_timeout=60).run()
    for index in range(10):
        app.selectbox(key="scene").select_index(index).run()
        assert "misses" in headline(app)
