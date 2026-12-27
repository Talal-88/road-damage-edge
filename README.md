# Road Damage Edge

Finds damage in road photos on an ordinary CPU, no graphics card needed.

The goal is a small detector that has been compressed for cheap hardware, tested on
poor-quality images, and able to say "I have not seen this before" instead of guessing.

**Status:** the detector is trained and finds three kinds of cracks: longitudinal, transverse and
alligator. It can be compressed to INT8, flag photos of unfamiliar places and pick the photos most worth
labelling.

**[Try it in your browser](https://talal-88.github.io/road-damage-edge/)**: nothing to install, and your photo stays
on your device. The full demo below also shows a heatmap and compares the models.

![The demo page with boxes from both models and a heatmap](docs/images/demo.jpg)

The road photo is `Japan_006156` from [RDD2022](https://github.com/sekilab/RoadDamageDetector), CC BY-SA 4.0,
with boxes and colours added.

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
uv run rde demo
```

Then open http://127.0.0.1:7860 and try your own photo or an example. The photos stay on your computer. See
[docs/demo.md](docs/demo.md) for what the page shows and how to start it with Docker instead. To check one
photo without the page:

```powershell
uv run rde detect path\to\photo.jpg --output outputs\result.jpg
```

The first run downloads the trained models and a memory of training photos (about 10 MB) into `weights/`.
Settings such as the confidence threshold are in [configs/default.yaml](configs/default.yaml).

## Results

mAP50 on 1,791 test photos (higher is better). Level 3 is stronger than anything used in training.

| Photos | Baseline | Robust (default) |
|---|---|---|
| Clean | 0.651 | 0.637 |
| Motion blur, level 3 | 0.026 | 0.226 |
| Glare, level 3 | 0.324 | 0.507 |
| Low light, level 3 | 0.016 | 0.135 |

![The same road, clean and with motion blur](docs/images/detections.jpg)

One test photo where the training for poor conditions helps: the baseline finds nothing after blur is added.

The model still misses damage, and very dark photos remain a weak spot. See
[docs/results.md](docs/results.md) for all scores and limits, and [docs/training.md](docs/training.md) to
train it yourself.

### Compression

The same model in three formats, on a laptop CPU (Ryzen 7 7730U) with one thread:

| Format | Size | Time per photo | mAP50, clean |
|---|---|---|---|
| PyTorch | 5.5 MB | 201 ms | 0.637 |
| ONNX | 10.6 MB | 151 ms | 0.637 |
| ONNX INT8 | 3.3 MB | 110 ms | 0.623 |

The time covers the network only. INT8 loses more accuracy on blurred photos. To use it, change two settings
in [configs/default.yaml](configs/default.yaml): `model.weights` to `weights/road-damage-robust-int8.onnx`
and `unfamiliar.memory` to `weights/road-damage-robust-int8-memory.npz`. See
[docs/optimization.md](docs/optimization.md) for how the files are made and for all measurements.

### Unfamiliar photos

`rde detect` also compares the photo with the training photos and says when it is too different. An AUROC
of 0.5 is guessing and 1.0 is perfect:

| Never seen in training | AUROC |
|---|---|
| Roads in India | 0.95 |
| Drone photos | 0.94 |
| Potholes | 0.69 |

It notices new places well, but often misses new damage on a familiar road. See
[docs/unfamiliar.md](docs/unfamiliar.md) for how it works, its limits and how to turn it off.

### Heatmap

The demo and `rde detect --heatmap` show which parts of a photo led to the boxes. Blurring the hottest 10% of a
photo removes 76% of the confidence on average, against 19% with the heatmap of another photo. See
[docs/heatmap.md](docs/heatmap.md).

### Review queue

`rde review` goes through a folder and picks a varied set of photos that the detector is unsure about.
After you have labelled them, `rde retrain` trains the model further:

```powershell
uv run rde review path\to\photos outputs\queue --count 100
```

In a test on a new country, these photos worked slightly better than random ones on average, but three
repeats are too few to be sure. Retraining also cost some accuracy on the old places. See
[docs/review.md](docs/review.md) for the steps, how the photos are chosen and all results.

## Dataset

`uv run rde download` and `uv run rde prepare` fetch about 2.65 GB of the RDD2022 road damage dataset
and split it. Potholes, India and drone photos are kept out of training, to test how the model reacts to
things it has never seen. See [docs/data.md](docs/data.md) for the splits and their limits.

To see what a photo looks like in poor conditions:

```powershell
uv run rde corrupt path\to\photo.jpg outputs\dark.jpg --kind low_light --level 3
```

See [docs/design.md](docs/design.md) for how the parts fit together.

## Tests

```powershell
uv run pytest
```

```powershell
uv run ruff check .
```

The tests use a small untrained model and generated images, so they need no downloads. The tests of the
browser code are skipped if [Node.js](https://nodejs.org/) is missing.

## License

[AGPL-3.0](LICENSE), because the project builds on
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which uses the same license.
