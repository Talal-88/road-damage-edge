# Changelog

Versions follow [Semantic Versioning](https://semver.org/).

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
