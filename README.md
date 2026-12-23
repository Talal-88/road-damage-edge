# Road Damage Edge

Finds damage in road photos on an ordinary CPU, no graphics card needed.

The goal is a small detector that has been compressed for cheap hardware, tested on
poor-quality images, and able to say "I have not seen this before" instead of guessing.

**Status:** early. The command below runs a general pretrained YOLO11n, which knows cars and
people but not road damage. The road damage dataset is ready, and training on it comes next.

## Quick start

You need [uv](https://docs.astral.sh/uv/). It installs the right Python version for you.

```powershell
git clone https://github.com/Talal-88/road-damage-edge.git
```

```powershell
cd road-damage-edge
```

```powershell
uv sync
```

```powershell
uv run rde detect path\to\photo.jpg --output outputs\result.jpg
```

The first run downloads the model weights (about 5 MB) into `weights/`. Settings such as the
confidence threshold are in [configs/default.yaml](configs/default.yaml).

## Dataset

`uv run rde download` and `uv run rde prepare` fetch about 2.65 GB of the RDD2022 road damage dataset
and split it. Potholes, India and drone photos are kept out of training, to test how the model reacts to
things it has never seen. See [docs/data.md](docs/data.md) for the splits and their limits.

To see what a photo looks like in poor conditions:

```powershell
uv run rde corrupt path\to\photo.jpg outputs\dark.jpg --kind low_light --level 3
```

## Planned

- **Training:** fine-tune on the prepared data.
- **Robustness:** measure accuracy under motion blur, glare and low light.
- **Compression:** compare the original model with ONNX and INT8 versions on size, speed and accuracy.
- **Unfamiliar damage:** flag it and send it to a review queue for labelling.
- **Demo:** a web page to try all of this on your own photo.

See [docs/design.md](docs/design.md) for how the parts fit together.

## Tests

```powershell
uv run pytest
```

```powershell
uv run ruff check .
```

The tests use a small untrained model and generated images, so they need no downloads.

## License

[AGPL-3.0](LICENSE), because the project builds on
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which uses the same license.
