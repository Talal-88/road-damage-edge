import json
from shutil import copyfile

from road_damage_edge import review_score
from road_damage_edge.config import RetrainConfig, UnfamiliarConfig
from road_damage_edge.data.splits import read_split
from road_damage_edge.detect import Detector
from road_damage_edge.review_score import compare_methods, split_in_half, table
from road_damage_edge.unfamiliar import Memory, collect_features, fingerprint


def test_photos_of_one_spot_stay_together(config, tmp_path):
    photos = read_split(config.data.root, "new_place_india")
    twins = [tmp_path / f"twin{index}.jpg" for index in range(5)]
    for twin in twins:
        twin.write_bytes(photos[0].read_bytes())
    pool, test = split_in_half([*photos, *twins])
    assert set(pool) | set(test) == {*photos, *twins}
    assert not set(pool) & set(test)
    assert {photos[0], *twins} <= set(pool) or {photos[0], *twins} <= set(test)


def test_every_method_is_trained_and_scored_once(config, tmp_path, monkeypatch):
    weights = config.model.weights
    known = collect_features(
        Detector.from_config(config.model), read_split(config.data.root, "train")
    )
    memory = tmp_path / "memory.npz"
    Memory.build(known, known, 2, 0.05, fingerprint(weights)).save(memory)
    config = config.model_copy(
        update={
            "unfamiliar": UnfamiliarConfig(memory=memory),
            "retrain": RetrainConfig(old_photos=2, epochs=1),
        }
    )
    # On a new computer the model is not there yet and has to be downloaded first.
    published = weights.rename(tmp_path / "published.pt")
    monkeypatch.setattr(review_score, "ensure_weights", lambda path: copyfile(published, path))
    output = tmp_path / "scores.json"
    options = {"runs": tmp_path / "runs", "counts": (3,), "repeats": 1, "workers": 0}
    report = compare_methods(config, output, **options)
    assert (report["pool"], report["test"]) == (10, 10)
    assert set(report["runs"]) == {"random-3-0", "unfamiliar-3-0", "queue-3-0"}
    for name, run in report["runs"].items():
        assert run["labels"]["any"] == 3
        assert "longitudinal_crack" in run["new_place"], name
        listed = (tmp_path / "runs" / "review" / name / "data" / "train.txt").read_text()
        assert len(listed.splitlines()) == 3 + 2

    # A second call only trains what is missing.
    del report["runs"]["queue-3-0"]
    report["runs"]["random-3-0"]["mark"] = 1
    output.write_text(json.dumps(report))
    again = compare_methods(config, output, **options)
    assert again["runs"]["random-3-0"]["mark"] == 1
    assert "queue-3-0" in again["runs"]
    assert "| 3, queue |" in table(again)


def test_table_shows_the_mean_and_the_range():
    def entry(value):
        score = dict.fromkeys(("longitudinal_crack", "alligator_crack", "pothole"), value)
        return {"new_place": score, "old_places": {**score, "transverse_crack": value}}

    # A type that the model does not know yet counts as zero.
    before = entry(0.3)
    del before["new_place"]["pothole"]
    runs = {"queue-100-0": entry(0.4), "queue-100-1": entry(0.6)}
    lines = table({"before": before, "runs": runs}).splitlines()
    assert lines[2] == "| none | 0.200 | 0.000 | 0.300 |"
    assert lines[3] == "| 100, queue | " + " | ".join(["0.500 (0.400-0.600)"] * 3) + " |"
