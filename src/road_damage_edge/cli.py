"""Command line entry point."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from yaml import YAMLError

from road_damage_edge.config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rde", description="Road damage detection on a CPU")
    commands = parser.add_subparsers(dest="command", required=True)

    detect = commands.add_parser("detect", help="detect objects in one image")
    detect.add_argument("image", type=Path)
    add_config_option(detect)
    detect.add_argument("--output", type=Path, help="save a copy of the image with boxes")
    detect.set_defaults(run=run_detect)

    download = commands.add_parser("download", help="download the RDD2022 countries we use")
    add_config_option(download)
    download.set_defaults(run=run_download)

    prepare = commands.add_parser("prepare", help="convert labels and build the splits")
    add_config_option(prepare)
    prepare.set_defaults(run=run_prepare)

    check = commands.add_parser("check-data", help="check the splits and count the labels")
    add_config_option(check)
    check.set_defaults(run=run_check_data)

    corrupt = commands.add_parser("corrupt", help="add blur, glare or low light to an image")
    corrupt.add_argument("image", type=Path)
    corrupt.add_argument("output", type=Path)
    corrupt.add_argument("--kind", choices=["motion_blur", "glare", "low_light"], required=True)
    corrupt.add_argument("--level", type=int, choices=[1, 2, 3], default=2)
    corrupt.set_defaults(run=run_corrupt)
    return parser


def add_config_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))


def run_download(args: argparse.Namespace) -> None:
    from road_damage_edge.data.download import download_countries

    data = load_config(args.config).data
    download_countries([*data.seen_countries, *data.unseen_countries], data.root)


def run_prepare(args: argparse.Namespace) -> None:
    from road_damage_edge.data.prepare import prepare

    prepare(load_config(args.config).data)


def run_check_data(args: argparse.Namespace) -> None:
    from road_damage_edge.data.check import check_splits, print_report

    report = check_splits(load_config(args.config).data)
    print_report(report)
    if report.problems:
        raise ValueError("the splits are not safe to use")


def run_corrupt(args: argparse.Namespace) -> None:
    from road_damage_edge.corrupt import corrupt
    from road_damage_edge.detect import read_image, write_image

    image = read_image(args.image)
    write_image(args.output, corrupt(image, args.kind, args.level, args.image.stem))
    print(f"saved {args.output}")


def run_detect(args: argparse.Namespace) -> None:
    config = load_config(args.config)

    # Imported here because loading PyTorch is slow and --help does not need it.
    from road_damage_edge.detect import Detector, draw, read_image, write_image

    image = read_image(args.image)
    detections = Detector.from_config(config.model).detect(image)

    print(f"{len(detections)} detection(s)")
    for detection in detections:
        box = ", ".join(f"{value:.0f}" for value in detection.box)
        print(f"  {detection.label:<16}{detection.confidence:.2f}  [{box}]")

    if args.output:
        write_image(args.output, draw(image, detections))
        print(f"saved {args.output}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError, YAMLError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
