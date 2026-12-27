# Changelog

Versions follow [Semantic Versioning](https://semver.org/).

## 1.0.0 (2026-12-27)

The detector now runs in your browser, with nothing to install.

- The online demo is at https://talal-88.github.io/road-damage-edge/. It runs the INT8 model on your own device,
  so no photo is uploaded. On 120 dataset photos it gave the same boxes as the Python version.
- The full local demo can also run with Docker. Steps are in `docs/demo.md`.
- `rde build-site` puts the files of the online demo together.
- `rde demo --host` can open the page to other computers. By default it stays on your own.
- The models are the same as in 0.5.0.
- More in `docs/online-demo.md`.

## 0.7.0 (2026-12-27)

A local web page shows everything on your own photos.

- `rde demo` opens the page. It compares the normal and the INT8 model, adds blur, glare or low light, says
  whether a photo is familiar and ranks several photos for labelling.
- Photos stay on your computer and are deleted when you stop the page.
- A heatmap shows which parts of a photo led to the boxes, on the page and with `rde detect --heatmap`.
  `rde test-heatmap` checks that it marks the areas that matter.
- Gradio is a new dependency, so run `uv sync` after updating.
- Fixed: `rde detect` printed "transverse_crack" and its confidence without a space.
- The models are the same as in 0.5.0.
- More in `docs/demo.md` and `docs/heatmap.md`.

## 0.6.0 (2026-12-26)

New photos can now be picked for labelling and used to train the model further.

- `rde review` picks the photos in a folder that are most worth labelling, and `rde retrain` trains on them.
- In a test on a new country, the picked photos were slightly better than random ones on average. The ranges
  overlap, so this is not proof.
- Retraining costs some accuracy on the old places. Compare both models before you switch.
- `rde test-review` repeats the test. It needs a GPU.
- The default model and its files are the same as in 0.5.0.
- Steps, results and limits are in `docs/review.md`.

## 0.5.0 (2026-12-25)

`rde detect` now says when a photo looks unlike the training photos.

- The check is on by default. It finds new places well, but misses most potholes.
- When you change `model.weights`, change `unfamiliar.memory` too, or leave it empty to skip the check.
- `rde learn-familiar` makes the memory file for your own model, and `rde test-unfamiliar` scores it.
- The ONNX files are new because they also return image features. The boxes are the same. Delete the 0.4.0
  ones from `weights/` to get them.
- Photos that are not square take about twice as long while the check is on.
- Scores and limits are in `docs/unfamiliar.md`.

## 0.4.0 (2026-12-25)

The model can be compressed to a third of its ONNX size. PyTorch stays the default.

- `rde export` converts a trained model to ONNX, and `rde quantize` compresses that to INT8.
- `rde detect` and `rde evaluate` also accept ONNX files. The finished files are downloaded on first use.
- `rde benchmark` measures size and speed on your own CPU.
- Speed, size and accuracy of each version are in `docs/optimization.md`.
- Fixed: `rde evaluate` scored PyTorch models at 672 pixels instead of 640. Most scores published with
  0.3.0 were 0.01 to 0.03 too high. `docs/results.md` has the corrected ones.

## 0.3.0 (2026-12-25)

The detector now finds longitudinal, transverse and alligator cracks.

- Two trained YOLO11n models: a baseline, and a robust one that also saw blur, glare and low light.
- `rde detect` uses the robust model. It is downloaded on first use and checked before loading.
- `rde train` trains a model and continues an unfinished run. A Kaggle notebook runs the whole training.
- `rde evaluate` scores a model on clean photos and nine kinds of poor photos.
- `rde compare` puts two models side by side as a table or chart.
- Scores and known limits are in `docs/results.md`.

## 0.2.0 (2026-12-23)

The road damage dataset is ready for training. The detector still uses general pretrained weights.

- `rde download` fetches six parts of RDD2022 and can continue after an interruption.
- `rde prepare` converts the labels and builds the splits. Near-identical photos stay in the same split.
- Potholes, India and the drone photos are kept out of training.
- `rde check-data` looks for leaks and broken labels.
- `rde corrupt` adds motion blur, glare or low light at three levels.

## 0.1.0 (2026-12-23)

First working skeleton. It uses general pretrained weights and does not detect road damage yet.

- `rde detect` runs YOLO11n on one image and can save a copy with boxes.
- Settings come from a YAML file. Unknown keys and out-of-range values are rejected.
- Lint and tests run on every pull request.
