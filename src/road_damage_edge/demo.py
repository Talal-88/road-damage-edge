"""A local web page to try the detector on your own photos."""

import os
import tempfile
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
import torchvision  # noqa: F401, Ultralytics loads it on the first busy photo, which takes seconds

from road_damage_edge.config import Config
from road_damage_edge.corrupt import CORRUPTIONS, corrupt
from road_damage_edge.detect import Detection, Detector, draw, read_image
from road_damage_edge.explain import Explainer, draw_heat
from road_damage_edge.review import choose, look_at
from road_damage_edge.unfamiliar import Memory

EXAMPLES = Path("examples")
NO_CHANGE = "None"
CONDITIONS = {name.replace("_", " ").capitalize(): name for name in CORRUPTIONS}
# Phone photos are much larger than what the network sees, so shrink them first.
LONGEST_SIDE = 1280
TIMED_RUNS = 5
MOST_PHOTOS = 50
# Uploads are deleted after an hour, looking every ten minutes.
DELETE_UPLOADS = (600, 3600)
# Without "share", which would upload the picture to Hugging Face.
BUTTONS = ["download", "fullscreen"]
# Keep short words in the table on one line.
STYLE = "td:not(:last-child) { white-space: nowrap; }"


class Demo:
    """Holds the models, so they are loaded once and not for every photo."""

    def __init__(self, config: Config):
        self.config = config
        # First, because this gives a clear error when the model is not a PyTorch one.
        self.explainer = Explainer.from_config(config.model)
        small = config.model.model_copy(update={"weights": config.demo.compressed})
        self.detectors = {
            "PyTorch": Detector.from_config(config.model),
            small.weights.stem.split("-")[-1].upper(): Detector.from_config(small),
        }
        self.memory = None
        if config.unfamiliar.memory:
            self.memory = Memory.fetch(config.unfamiliar.memory, config.model.weights)
        threads = torch.get_num_threads()
        for detector in self.detectors.values():
            # The first run is slow and would make the times on the page wrong.
            detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))
        # Ultralytics leaves PyTorch only two threads after it opens an ONNX file.
        torch.set_num_threads(threads)

    def inspect(self, photo: np.ndarray | None, condition: str, level: int) -> tuple:
        """Return both photos with boxes, the heatmap and the texts next to them."""
        if photo is None:
            gr.Warning("Choose a photo first.")
            return (gr.skip(),) * 5
        image = shrink(photo[:, :, ::-1])
        if condition != NO_CHANGE:
            image = corrupt(image, CONDITIONS[condition], int(level), "demo")

        times = fastest(self.detectors, image)
        drawn, rows = [], []
        for name, detector in self.detectors.items():
            detections = detector.detect(image)
            drawn.append(draw(image, detections)[:, :, ::-1])
            size = detector.config.weights.stat().st_size / 1e6
            found = ", ".join(describe(box) for box in detections) or "nothing"
            rows.append(f"| {name} | {size:.1f} MB | {times[name]:.0f} ms | {found} |")
        table = "\n".join(["| Model | Size | Time | Found |", "|---|---|---|---|", *rows])

        heat = self.explainer.explain(image)
        if heat.confidence >= self.config.model.confidence:
            note = "Bright areas led to the boxes of the PyTorch model."
        else:
            note = (
                "Nothing was found. Bright areas show the strongest weak hint: "
                f"{heat.label.replace('_', ' ')}, {heat.confidence:.2f}."
            )
        return (
            *drawn,
            draw_heat(image, heat.values)[:, :, ::-1],
            f"{self.familiar(image)}\n\n{table}",
            note,
        )

    def familiar(self, image: np.ndarray) -> str:
        if self.memory is None:
            return "The check for unfamiliar photos is turned off."
        features = self.detectors["PyTorch"].look(image).features
        distance = float(self.memory.distance(features[None])[0])
        numbers = f"(distance {distance:.2f}, limit {self.memory.limit:.2f})"
        if distance > self.memory.limit:
            return f"**Unfamiliar photo** {numbers}. Do not rely on the boxes, check it by hand."
        return f"**Familiar photo** {numbers}. It looks like the training photos."

    def rank(self, files: list[str] | None, count: int) -> list[tuple[np.ndarray, str]]:
        """Pick the photos most worth labelling, like "rde review" does for a folder."""
        if not files:
            gr.Warning("Choose some photos first.")
            return gr.skip()
        if len(files) > MOST_PHOTOS:
            raise gr.Error(f"Choose at most {MOST_PHOTOS} photos. Use 'rde review' for a folder.")
        try:
            looks = look_at(self.config, [Path(file) for file in files])
        except ValueError as error:
            raise gr.Error(str(error)) from error
        gallery = []
        for rank, index in enumerate(choose(looks, int(count)), start=1):
            shown = [
                box
                for box in looks.detections[index]
                if box.confidence >= self.config.model.confidence
            ]
            image = draw(read_image(looks.photos[index]), shown)
            kind = "unfamiliar" if looks.unfamiliar[index] else "familiar"
            text = f"{rank}. {looks.photos[index].name}: {kind}, doubt {looks.doubts[index]:.2f}"
            gallery.append((shrink(image)[:, :, ::-1], text))
        return gallery


def shrink(image: np.ndarray) -> np.ndarray:
    scale = LONGEST_SIDE / max(image.shape[:2])
    if scale >= 1:
        return image.copy()
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def fastest(detectors: dict[str, Detector], image: np.ndarray) -> dict[str, float]:
    """The shortest time of each model in milliseconds.

    Other programs can only make a run slower, so the shortest one is the most reliable here. The
    models take turns, so that a busy moment does not hit only one of them.
    """
    times: dict[str, list[float]] = {name: [] for name in detectors}
    for _ in range(TIMED_RUNS):
        for name, detector in detectors.items():
            start = time.perf_counter()
            detector.detect(image)
            times[name].append((time.perf_counter() - start) * 1000)
    return {name: min(values) for name, values in times.items()}


def describe(detection: Detection) -> str:
    return f"{detection.label.replace('_', ' ')} {detection.confidence:.2f}"


def build_page(demo: Demo) -> gr.Blocks:
    examples = sorted(str(path) for path in EXAMPLES.glob("*.jpg"))
    # Gradio sends usage statistics by default.
    with gr.Blocks(
        title="Road Damage Edge", analytics_enabled=False, delete_cache=DELETE_UPLOADS
    ) as page:
        gr.Markdown(
            "# Road Damage Edge\nFinds cracks in road photos on an ordinary CPU. It misses some "
            "damage and does not know potholes, so do not use it for safety decisions."
        )
        with gr.Tab("One photo"):
            with gr.Row():
                with gr.Column(scale=1):
                    photo = gr.Image(label="Photo", sources=["upload", "clipboard"], height=300)
                    if examples:
                        gr.Examples(examples, photo, label="Example photos")
                    condition = gr.Radio(
                        [NO_CHANGE, *CONDITIONS], value=NO_CHANGE, label="Add a poor condition"
                    )
                    level = gr.Slider(1, 3, value=2, step=1, label="Strength")
                    run = gr.Button("Find damage", variant="primary")
                with gr.Column(scale=3):
                    summary = gr.Markdown("Choose a photo or an example, then press the button.")
                    with gr.Row():
                        views = [
                            gr.Image(label=name, interactive=False, buttons=BUTTONS)
                            for name in [*demo.detectors, "Where the model looked"]
                        ]
                    note = gr.Markdown()
            run.click(
                demo.inspect,
                [photo, condition, level],
                [*views, summary, note],
                concurrency_id="models",
            )
        with gr.Tab("Review queue"):
            gr.Markdown(
                "Labelling takes time. This picks the photos that are most worth it: unfamiliar "
                "ones first, then those the detector is unsure about, without near copies."
            )
            files = gr.File(
                label=f"Photos (at most {MOST_PHOTOS})", file_count="multiple", file_types=["image"]
            )
            count = gr.Slider(1, 20, value=5, step=1, label="How many to pick")
            pick = gr.Button("Pick photos", variant="primary")
            gallery = gr.Gallery(
                label="Most useful first", columns=3, object_fit="contain", buttons=BUTTONS
            )
            pick.click(demo.rank, [files, count], gallery, concurrency_id="models")
            if examples:
                gr.Examples([[examples]], files, label="Example photos")
    return page


def launch(config: Config, host: str, port: int) -> None:
    demo = Demo(config)
    # A folder of our own, so that all uploads are gone when the page is stopped.
    with tempfile.TemporaryDirectory(prefix="rde-demo-", ignore_cleanup_errors=True) as uploads:
        os.environ["GRADIO_TEMP_DIR"] = uploads
        build_page(demo).launch(
            server_name=host,
            server_port=port,
            share=False,
            ssr_mode=False,
            max_file_size="20mb",
            # Do not keep earlier photos in the browser either.
            run_history=False,
            enable_monitoring=False,
            footer_links=["gradio"],
            css=STYLE,
            # The default theme loads fonts from Google.
            theme=gr.themes.Default(font=["system-ui", "sans-serif"], font_mono=["monospace"]),
        )
