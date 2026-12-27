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

    detect = commands.add_parser("detect", help="find road damage in one photo")
    detect.add_argument("image", type=Path)
    add_config_option(detect)
    detect.add_argument("--output", type=Path, help="save a copy of the image with boxes")
    detect.add_argument("--heatmap", type=Path, help="save a copy that shows what led to the boxes")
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

    train = commands.add_parser("train", help="train, or continue an unfinished run")
    train.add_argument("name", help="results go to runs/<name>")
    add_config_option(train)
    train.add_argument("--robust", action="store_true", help="add blur, glare and low light")
    train.add_argument("--device", default="cpu", help="cpu, or a GPU number such as 0")
    train.add_argument("--max-hours", type=float, help="stop in time and continue later")
    train.add_argument("--epochs", type=int, help="override the config, for quick tests")
    train.add_argument("--fraction", type=float, help="share of the photos, for quick tests")
    train.set_defaults(run=run_train)

    evaluate = commands.add_parser("evaluate", help="score a model on clean and corrupted photos")
    evaluate.add_argument("weights", type=Path)
    evaluate.add_argument("output", type=Path, help="JSON file for the scores")
    add_config_option(evaluate)
    # Decisions are made on val. The test split is only for the final scores.
    evaluate.add_argument("--split", choices=["val", "test"], default="val")
    evaluate.add_argument("--device", default="cpu", help="cpu, or a GPU number such as 0")
    evaluate.set_defaults(run=run_evaluate)

    compare = commands.add_parser("compare", help="compare two files made by evaluate")
    compare.add_argument("first", type=Path)
    compare.add_argument("second", type=Path)
    compare.add_argument("--chart", type=Path, help="also save an SVG chart")
    compare.set_defaults(run=run_compare)

    export = commands.add_parser("export", help="convert a trained model to ONNX")
    export.add_argument("weights", type=Path)
    add_config_option(export)
    export.set_defaults(run=run_export)

    quantize = commands.add_parser("quantize", help="compress an ONNX model to INT8")
    quantize.add_argument("model", type=Path)
    quantize.add_argument("output", type=Path)
    add_config_option(quantize)
    quantize.set_defaults(run=run_quantize)

    benchmark = commands.add_parser("benchmark", help="measure model size and speed on this CPU")
    benchmark.add_argument("models", type=Path, nargs="+")
    benchmark.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    benchmark.add_argument("--output", type=Path, help="also save the numbers as JSON")
    add_config_option(benchmark)
    benchmark.set_defaults(run=run_benchmark)

    learn = commands.add_parser(
        "learn-familiar", help="remember training photos, to notice unfamiliar ones"
    )
    learn.add_argument("output", type=Path, help="the memory file to write (.npz)")
    add_config_option(learn)
    learn.set_defaults(run=run_learn_familiar)

    test = commands.add_parser(
        "test-unfamiliar", help="measure how well unfamiliar photos are found"
    )
    test.add_argument("memory", type=Path)
    test.add_argument("output", type=Path, help="JSON file for the scores")
    add_config_option(test)
    test.set_defaults(run=run_test_unfamiliar)

    review = commands.add_parser("review", help="pick photos from a folder that need labelling")
    review.add_argument("photos", type=Path, help="folder with photos")
    review.add_argument("queue", type=Path, help="new folder for the chosen photos")
    review.add_argument("--count", type=int, default=100)
    add_config_option(review)
    review.set_defaults(run=run_review)

    retrain = commands.add_parser("retrain", help="train the model further on labelled queues")
    retrain.add_argument("name", help="results go to runs/<name>")
    retrain.add_argument("queues", type=Path, nargs="+")
    add_config_option(retrain)
    retrain.add_argument("--device", default="cpu", help="cpu, or a GPU number such as 0")
    retrain.set_defaults(run=run_retrain)

    test_queue = commands.add_parser(
        "test-review", help="test whether the review queue beats random photos"
    )
    test_queue.add_argument("output", type=Path, help="JSON file for the scores")
    add_config_option(test_queue)
    test_queue.add_argument("--device", default="cpu", help="cpu, or a GPU number such as 0")
    test_queue.set_defaults(run=run_test_review)

    demo = commands.add_parser("demo", help="open a web page to try all of this")
    demo.add_argument("--port", type=int, default=7860)
    demo.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets other computers connect")
    add_config_option(demo)
    demo.set_defaults(run=run_demo)

    site = commands.add_parser("build-site", help="build the demo that runs in the browser")
    site.add_argument("output", type=Path, help="new folder for the files")
    add_config_option(site)
    site.set_defaults(run=run_build_site)

    heat = commands.add_parser(
        "test-heatmap", help="check that the heatmap shows the areas that matter"
    )
    heat.add_argument("output", type=Path, help="JSON file for the scores")
    heat.add_argument("--photos", type=int, default=200)
    add_config_option(heat)
    heat.set_defaults(run=run_test_heatmap)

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


def run_train(args: argparse.Namespace) -> None:
    from road_damage_edge.train import train

    overrides = {"epochs": args.epochs, "fraction": args.fraction}
    best = train(
        load_config(args.config),
        args.name,
        robust=args.robust,
        device=args.device,
        max_hours=args.max_hours,
        **{key: value for key, value in overrides.items() if value is not None},
    )
    if best:
        print(f"best weights: {best}")


def run_evaluate(args: argparse.Namespace) -> None:
    from road_damage_edge.evaluate import evaluate, print_result, save_result

    result = evaluate(load_config(args.config), args.weights, args.split, args.device)
    save_result(result, args.output)
    print_result(result)


def run_compare(args: argparse.Namespace) -> None:
    from road_damage_edge.compare import chart, load_pair, table

    pair = load_pair(args.first, args.second)
    print(table(pair))
    if args.chart:
        args.chart.parent.mkdir(parents=True, exist_ok=True)
        args.chart.write_text(chart(pair), encoding="utf-8", newline="\n")
        print(f"saved {args.chart}")


def run_export(args: argparse.Namespace) -> None:
    from road_damage_edge.export import export_onnx

    path = export_onnx(args.weights, load_config(args.config).model.image_size)
    print(f"saved {path}")


def run_quantize(args: argparse.Namespace) -> None:
    from road_damage_edge.data.splits import pick_photos, read_split
    from road_damage_edge.quantize import quantize

    config = load_config(args.config)
    # Training photos only, so the scores on val and test stay fair.
    training = read_split(config.data.root, "train")
    photos = pick_photos(training, config.quantize.photos, config.quantize.seed)
    quantize(args.model, args.output, photos)
    print(f"saved {args.output}, calibrated on {len(photos)} photos")


def run_benchmark(args: argparse.Namespace) -> None:
    from road_damage_edge.benchmark import benchmark, table
    from road_damage_edge.evaluate import save_result

    report = benchmark(args.models, load_config(args.config).model.image_size, args.threads)
    print(table(report))
    if args.output:
        save_result(report, args.output)


def run_learn_familiar(args: argparse.Namespace) -> None:
    from road_damage_edge.data.splits import pick_photos, read_split
    from road_damage_edge.detect import Detector
    from road_damage_edge.unfamiliar import Memory, collect_features, fingerprint

    config = load_config(args.config)
    settings = config.unfamiliar
    training = pick_photos(read_split(config.data.root, "train"), settings.photos, settings.seed)
    detector = Detector.from_config(config.model)
    memory = Memory.build(
        collect_features(detector, training),
        collect_features(detector, read_split(config.data.root, "val")),
        settings.neighbours,
        settings.false_alarms,
        fingerprint(config.model.weights),
    )
    memory.save(args.output)
    print(f"saved {args.output}, {len(training)} photos, limit {memory.limit:.2f}")


def run_test_unfamiliar(args: argparse.Namespace) -> None:
    from road_damage_edge.evaluate import save_result
    from road_damage_edge.unfamiliar import Memory
    from road_damage_edge.unfamiliar_score import score, table

    config = load_config(args.config)
    report = score(config, Memory.load(args.memory, config.model.weights))
    save_result(report, args.output)
    print(table(report))


def run_review(args: argparse.Namespace) -> None:
    from road_damage_edge.review import choose, find_images, look_at, write_queue

    config = load_config(args.config)
    looks = look_at(config, find_images(args.photos))
    chosen = choose(looks, args.count)
    write_queue(looks, chosen, args.queue, config.model.confidence)
    print(f"{len(looks.photos)} photos, {looks.unfamiliar.sum()} unfamiliar")
    print(f"saved {len(chosen)} photos to {args.queue}")


def run_retrain(args: argparse.Namespace) -> None:
    from road_damage_edge.retrain import retrain
    from road_damage_edge.review import read_labelled

    labelled = []
    for queue in args.queues:
        done, open_photos = read_labelled(queue)
        print(f"{queue}: {len(done)} labelled, {open_photos} without a label file are skipped")
        labelled += done
    weights = retrain(load_config(args.config), args.name, labelled, args.device)
    print(f"new weights: {weights}")


def run_test_review(args: argparse.Namespace) -> None:
    from road_damage_edge.review_score import compare_methods, table

    print(table(compare_methods(load_config(args.config), args.output, args.device)))


def run_demo(args: argparse.Namespace) -> None:
    from road_damage_edge.demo import launch

    launch(load_config(args.config), args.host, args.port)


def run_build_site(args: argparse.Namespace) -> None:
    from road_damage_edge.web import build_site

    build_site(load_config(args.config), args.output)
    print(f"saved {args.output}")


def run_test_heatmap(args: argparse.Namespace) -> None:
    from road_damage_edge.evaluate import save_result
    from road_damage_edge.explain_score import score_heatmaps, table

    report = score_heatmaps(load_config(args.config), args.photos)
    save_result(report, args.output)
    print(table(report))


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
    detector = Detector.from_config(config.model)
    memory = None
    if config.unfamiliar.memory:
        from road_damage_edge.unfamiliar import Memory

        memory = Memory.fetch(config.unfamiliar.memory, config.model.weights)
        view = detector.look(image)
        detections = view.detections
    else:
        detections = detector.detect(image)

    print(f"{len(detections)} detection(s)")
    for detection in detections:
        box = ", ".join(f"{value:.0f}" for value in detection.box)
        print(f"  {detection.label:<20}{detection.confidence:.2f}  [{box}]")

    if memory:
        distance = float(memory.distance(view.features[None])[0])
        verdict = "unfamiliar, check it by hand" if distance > memory.limit else "familiar"
        print(f"photo: {verdict} (distance {distance:.2f}, limit {memory.limit:.2f})")

    if args.output:
        write_image(args.output, draw(image, detections))
        print(f"saved {args.output}")

    if args.heatmap:
        from road_damage_edge.explain import Explainer, draw_heat

        heat = Explainer.from_config(config.model).explain(image)
        write_image(args.heatmap, draw_heat(image, heat.values))
        print(f"saved {args.heatmap}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError, YAMLError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
