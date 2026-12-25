# Results

## What was compared

Two YOLO11n models, trained on the same 14,311 photos with the same settings and random seed:

- **Baseline:** standard Ultralytics augmentation.
- **Robust:** half of the training photos also get motion blur, glare or low light at level 1 or 2.

Both ran for the full 100 epochs. Together with the scoring they took 7 hours 11 minutes on one Kaggle
Tesla T4. See [training.md](training.md) to repeat it.

The robust model was chosen as the default from the validation scores. The numbers below are from the
test split (1,791 photos), which was not used for any decision. mAP50 counts a detection as correct when
its box overlaps the labelled one by at least half.

## Accuracy

![mAP50 of both models as blur, glare and darkness get stronger](images/robustness.svg)

| Photos | Baseline | Robust | Change |
|---|---|---|---|
| clean | 0.651 | 0.637 | -0.014 |
| motion blur 1 | 0.261 | 0.516 | +0.255 |
| motion blur 2 | 0.094 | 0.413 | +0.319 |
| motion blur 3 | 0.026 | 0.226 | +0.199 |
| glare 1 | 0.627 | 0.627 | +0.000 |
| glare 2 | 0.522 | 0.609 | +0.087 |
| glare 3 | 0.324 | 0.507 | +0.183 |
| low light 1 | 0.608 | 0.619 | +0.011 |
| low light 2 | 0.331 | 0.468 | +0.136 |
| low light 3 | 0.016 | 0.135 | +0.119 |

- **Clean photos:** the robust model is slightly worse on the test split. On validation the two are
  level (0.630 each).
- **Level 3:** neither model saw this strength in training. The robust model still gains on all three
  kinds, so it learned more than the exact levels it was shown.
- **Motion blur:** the largest gain. Even light blur costs the baseline more than half of its score.

On clean test photos the robust model scores 0.640 for longitudinal, 0.581 for transverse and 0.689 for
alligator cracks. The full scores, with mAP50-95, precision and recall, are in [results/](../results).

**Correction:** most scores published with v0.3.0 were 0.01 to 0.03 too high. Ultralytics had scored the models at
672 x 672 pixels, while the detector runs at 640 x 640. All scores here are now measured at 640, on a laptop
CPU. The comparison between the two models leads to the same conclusions.

## Limits

- **It misses damage.** On clean test photos recall is about 0.57. Do not use it to decide that a road is
  safe.
- **Very dark photos do not work.** 0.135 is better than 0.016 but still too low to be useful.
- **The corruptions are simulated.** Real night photos and real camera shake may behave differently.
- **One training run each.** Small differences, such as 0.014 on clean photos, could be chance.
- **Potholes are not detected.** They are kept out of training on purpose, to test unfamiliar damage later.
- **Only four sources.** The scores are for roads like those in training. India and the drone photos have
  not been scored yet.
