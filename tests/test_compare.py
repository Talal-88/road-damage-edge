import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from road_damage_edge import cli
from road_damage_edge.compare import chart, load_pair, table
from road_damage_edge.evaluate import CONDITIONS, condition_name

RESULTS = Path(__file__).parents[1] / "results"


def write_scores(path, map50, split="val", photos=5):
    scores = {condition_name(condition): {"map50": map50} for condition in CONDITIONS}
    result = {"split": split, "photos": photos, "image_size": 640, "scores": scores}
    path.write_text(json.dumps(result), encoding="utf-8")
    return path


def test_cli_prints_a_table_and_saves_a_chart(tmp_path, capsys):
    first = write_scores(tmp_path / "old_val.json", 0.5)
    second = write_scores(tmp_path / "new_val.json", 0.25)
    svg = tmp_path / "out" / "chart.svg"

    assert cli.main(["compare", str(first), str(second), "--chart", str(svg)]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "| Photos | old | new | Change |"
    assert "| motion blur 3 | 0.500 | 0.250 | -0.250 |" in lines
    root = ET.fromstring(svg.read_text(encoding="utf-8"))
    assert len(root.findall("{*}polyline")) == 6  # three corruptions, two models


@pytest.mark.parametrize(
    ("change", "message"), [({"split": "test"}, "split"), ({"photos": 6}, "photos")]
)
def test_different_photos_cannot_be_compared(tmp_path, change, message):
    first = write_scores(tmp_path / "a.json", 0.5)
    second = write_scores(tmp_path / "b.json", 0.5, **change)
    with pytest.raises(ValueError, match=message):
        load_pair(first, second)


@pytest.mark.parametrize("split", ["val", "test"])
def test_published_results_can_be_compared(split):
    pair = load_pair(RESULTS / f"baseline_{split}.json", RESULTS / f"robust_{split}.json")
    assert list(pair) == ["baseline", "robust"]
    assert len(table(pair).splitlines()) == 2 + len(CONDITIONS)
    ET.fromstring(chart(pair))
