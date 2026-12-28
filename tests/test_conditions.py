"""Check the day/night/rain tags."""
import pytest

from src.ingestion.conditions import tag_condition


@pytest.mark.parametrize(
    "description, expected",
    [
        ("Parked truck, construction, intersection", "day"),
        ("Night, big street, bus stop", "night"),
        ("Rain, wet ground, parked car", "rain"),
        ("Night, after rain, many peds", "night_rain"),
        ("Train station, parked cars", "day"),  # "train" must not count as rain
    ],
)
def test_tag_condition(description, expected):
    assert tag_condition(description) == expected
