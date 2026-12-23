"""Turn the downloaded countries into labelled, split data."""

from collections import Counter

from road_damage_edge.config import DataConfig
from road_damage_edge.data.groups import fingerprint_files, group_similar
from road_damage_edge.data.labels import convert_country
from road_damage_edge.data.splits import split_seen_country, split_unseen_country, write_splits


def prepare(config: DataConfig) -> None:
    rows, skipped = [], Counter()
    for country in config.seen_countries:
        print(f"preparing {country}", flush=True)
        photos, skipped_here = convert_country(config.root, country)
        skipped += skipped_here
        prints = fingerprint_files([config.root / photo.image for photo in photos])
        rows += split_seen_country(photos, group_similar(prints), config.holdout, config.seed)
    for country in config.unseen_countries:
        print(f"preparing {country}", flush=True)
        photos, skipped_here = convert_country(config.root, country)
        skipped += skipped_here
        rows += split_unseen_country(photos)

    write_splits(config.root, rows)
    print("ignored labels: " + ", ".join(f"{name} {n}" for name, n in skipped.most_common()))
