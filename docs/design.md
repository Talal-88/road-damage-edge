# Design

The parts of the project and why they are the way they are.

## Flow

1. **Data:** download RDD2022, convert the labels and build fixed splits. See [data.md](data.md).
2. **Training:** fine-tune YOLO11n on a Kaggle GPU. See [training.md](training.md) and
   [results.md](results.md).
3. **Compression:** export to ONNX and quantize to INT8. See [optimization.md](optimization.md).
4. **Detection:** run the model on an image. PyTorch and ONNX models both work.
5. **Unfamiliar inputs:** compare image features with the training data and flag outliers. See
   [unfamiliar.md](unfamiliar.md).
6. **Review queue:** pick the photos most worth labelling, and train the model further on them. See
   [review.md](review.md).
7. **Explaining:** show which parts of a photo led to the boxes. See [heatmap.md](heatmap.md).
8. **Demo:** a local web page for all of this. See [demo.md](demo.md).
9. **Online demo:** the INT8 model in the visitor's browser. See [online-demo.md](online-demo.md).

## Decisions

**YOLO11n.** It is small enough for a CPU. The cost is the AGPL-3.0 license, which applies to this
project too.

**Potholes are held out.** To test unfamiliar damage fairly, the model must never see it. Images
that contain potholes are left out of training completely. Keeping them without the pothole labels
would teach the model that potholes are background.

**India and the drone photos are held out.** This tests how the model handles roads and viewpoints
that look different.

**CPU build of PyTorch.** The lock file uses it to keep installs small. Training on Kaggle uses
the GPU build that is already there.

**The robust model is the default.** It is level with the baseline on clean validation photos and better
on every kind of poor photo.

**A photo without a label file is not checked.** The review queue never treats the detector's own boxes
as labels. Otherwise the model would learn from its own mistakes.

**The online demo has no server.** The model is small enough for a browser, so hosting is free and no photo
leaves the device. The cost is a second version of the image steps in JavaScript, which the tests compare with
the Python one.

**Weights come from the GitHub release.** They are too large for the repository. A `.pt` file can run
code when it is loaded, so the download is checked against a fixed SHA-256 first.

## Code

- **`config.py`:** loads the YAML settings and rejects unknown or out-of-range values.
- **`detect.py`:** reads an image, runs the model and draws boxes.
- **`corrupt.py`:** simulates motion blur, glare and low light.
- **`train.py`, `corrupted_data.py`:** train both models and continue unfinished runs.
- **`evaluate.py`, `compare.py`:** score a model under every condition and compare two of them.
- **`unfamiliar.py`, `unfamiliar_score.py`:** flag unfamiliar photos and measure how well that works.
- **`review.py`, `retrain.py`, `review_score.py`:** pick photos for labelling, train on them and test
  whether that beats random photos.
- **`explain.py`, `explain_score.py`:** draw heatmaps and check that they show the areas that matter.
- **`demo.py`:** the local web page.
- **`web.py`, `web/`:** the page that runs in the browser, and the command that puts its files together.
- **`weights.py`:** downloads the published models and checks them.
- **`data/`:** downloads the dataset, converts labels, groups similar photos, builds the splits and
  checks them.
- **`cli.py`:** the `rde` command.
