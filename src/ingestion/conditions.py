"""Tag each scene as day, night or rain from its description text."""
import re

import pandas as pd

# How scenes are grouped in results. A scene that is both night and rain counts in both.
CONDITIONS = {"day": ["day"], "night": ["night", "night_rain"], "rain": ["rain", "night_rain"]}


def tag_condition(description):
    text = description.lower()
    night = re.search(r"\bnight\b", text) is not None
    rain = re.search(r"\brain", text) is not None  # also "raindrops"; not "train"
    if night and rain:
        return "night_rain"
    if night:
        return "night"
    if rain:
        return "rain"
    return "day"


def scene_table(scenes, scene_to_split):
    """One row per scene. `scenes` is the content of scene.json."""
    return pd.DataFrame(
        [
            {
                "scene_token": s["token"],
                "scene_name": s["name"],
                "split": scene_to_split[s["name"]],
                "condition": tag_condition(s["description"]),
                "description": s["description"],
            }
            for s in scenes
        ]
    )
