# Changelog

Versions follow [Semantic Versioning](https://semver.org/).

## 0.1.0 (2026-12-23)

First working skeleton. It uses general pretrained weights and does not detect road damage yet.

- `rde detect` runs YOLO11n on one image and can save a copy with boxes.
- Settings come from a YAML file. Unknown keys and out-of-range values are rejected.
- Lint and tests run on every pull request.
