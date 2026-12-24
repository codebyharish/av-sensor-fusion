"""Check the clues given to the rescoring model, and that it only changes scores."""
import numpy as np

from src.fusion.camera_lidar import fuse
from src.fusion.rescoring import FEATURES, describe, rescore
from tests.test_fusion import CONFIG, box


class AlwaysHalf:
    def predict_proba(self, table):
        return np.full((len(table), 2), 0.5)


LIDAR = [box(3, 4, score=0.6, velocity=(0, 2)), box(30, 0, score=0.4)]
CAMERA = [box(3, 5, score=0.8), box(-20, 0, score=0.7)]


def test_clues_belong_to_the_right_box():
    boxes, table = describe(LIDAR, CAMERA, [0, 0], CONFIG)
    clue = {name: table[:, i] for i, name in enumerate(FEATURES)}
    np.testing.assert_allclose(clue["lidar_score"], [0.6, 0.4, np.nan], rtol=1e-6)
    np.testing.assert_allclose(clue["camera_score"], [0.8, np.nan, 0.7], rtol=1e-6)
    np.testing.assert_allclose(clue["match_distance"], [1, np.nan, np.nan])
    np.testing.assert_allclose(clue["distance_from_car"], [5, 30, 20])
    np.testing.assert_allclose(clue["speed"], [2, 0, np.nan])
    assert [b["translation"][0] for b in boxes] == [3, 30, -20]


def test_only_the_scores_change():
    rules = fuse(LIDAR, CAMERA, CONFIG)
    learned = rescore(AlwaysHalf(), LIDAR, CAMERA, [0, 0], CONFIG)
    assert all(b["detection_score"] == 0.5 for b in learned)
    assert [b["translation"] for b in learned] == [b["translation"] for b in rules]
    assert rescore(AlwaysHalf(), [], [], [0, 0], CONFIG) == []
