# Design

This describes the plan. Parts marked "planned" do not exist yet.

## Flow

1. **Data:** download RDD2022, convert the labels and build fixed splits. See [data.md](data.md).
2. **Training (planned):** fine-tune YOLO11n on a Kaggle GPU.
3. **Compression (planned):** export to ONNX and quantize to INT8.
4. **Detection:** run the model on an image. Today this is the PyTorch model on the CPU.
5. **Unfamiliar inputs (planned):** compare image features with the training data and flag outliers.
6. **Review queue (planned):** a person labels the flagged images, which go into the next training set.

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

## Code

- **`config.py`:** loads the YAML settings and rejects unknown or out-of-range values.
- **`detect.py`:** reads an image, runs the model and draws boxes.
- **`corrupt.py`:** simulates motion blur, glare and low light.
- **`data/`:** downloads the dataset, converts labels, groups similar photos, builds the splits and
  checks them.
- **`cli.py`:** the `rde` command.
