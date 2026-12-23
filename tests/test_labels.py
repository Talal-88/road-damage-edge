import pytest

from road_damage_edge.data.labels import POTHOLE, convert_country, read_annotation


def write_xml(path, objects, size=(200, 100)):
    items = "".join(
        f"<object><name>{name}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
        f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>"
        for name, (x1, y1, x2, y2) in objects
    )
    width, height = size
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"<annotation><size><width>{width}</width><height>{height}</height></size>"
        f"{items}</annotation>",
        encoding="utf-8",
    )


def test_box_becomes_centre_and_size(tmp_path):
    write_xml(tmp_path / "a.xml", [("D10", (20, 10, 60, 50))])
    boxes, _ = read_annotation(tmp_path / "a.xml")
    assert [box.to_line() for box in boxes] == ["1 0.200000 0.300000 0.200000 0.400000"]


def test_box_is_clipped_to_the_image(tmp_path):
    write_xml(tmp_path / "a.xml", [("D00", (-20, 0, 100, 130))])
    (box,), _ = read_annotation(tmp_path / "a.xml")
    assert (box.x, box.y, box.width, box.height) == (0.25, 0.5, 0.5, 1.0)


def test_other_labels_and_empty_boxes_are_counted(tmp_path):
    write_xml(tmp_path / "a.xml", [("D44", (0, 0, 9, 9)), ("D00", (5, 5, 5, 9))])
    boxes, skipped = read_annotation(tmp_path / "a.xml")
    assert boxes == ()
    assert skipped == {"D44": 1, "empty box": 1}


def test_convert_country_writes_one_file_per_photo(tmp_path):
    source = tmp_path / "raw" / "Japan"
    write_xml(source / "labels_xml" / "b.xml", [("D40", (0, 0, 100, 50))])
    write_xml(source / "labels_xml" / "a.xml", [])
    (source / "labels").mkdir()
    (source / "labels" / "old.txt").write_text("stale")

    photos, _ = convert_country(tmp_path, "Japan")

    assert [(p.name, p.has_pothole) for p in photos] == [("a", False), ("b", True)]
    assert photos[1].boxes[0].class_id == POTHOLE
    assert {p.name: p.read_text() for p in (source / "labels").iterdir()} == {
        "a.txt": "",
        "b.txt": "3 0.250000 0.250000 0.500000 0.500000\n",
    }


def test_missing_country_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="rde download"):
        convert_country(tmp_path, "Japan")
