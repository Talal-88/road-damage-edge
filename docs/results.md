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
| clean | 0.665 | 0.653 | -0.012 |
| motion blur 1 | 0.290 | 0.543 | +0.253 |
| motion blur 2 | 0.102 | 0.434 | +0.332 |
| motion blur 3 | 0.031 | 0.240 | +0.209 |
| glare 1 | 0.643 | 0.645 | +0.001 |
| glare 2 | 0.548 | 0.631 | +0.083 |
| glare 3 | 0.355 | 0.533 | +0.178 |
| low light 1 | 0.619 | 0.634 | +0.015 |
| low light 2 | 0.333 | 0.482 | +0.149 |
| low light 3 | 0.013 | 0.145 | +0.132 |

- **Clean photos:** the robust model is slightly worse on the test split. On validation the two are
  level (0.648 each).
- **Level 3:** neither model saw this strength in training. The robust model still gains on all three
  kinds, so it learned more than the exact levels it was shown.
- **Motion blur:** the largest gain. Even light blur costs the baseline more than half of its score.

On clean test photos the robust model scores 0.662 for longitudinal, 0.603 for transverse and 0.695 for
alligator cracks. The full scores, with mAP50-95, precision and recall, are in [results/](../results).

The robust model was scored again on a laptop CPU, on clean photos and level 3 motion blur. Both scores
matched to three decimals.

## Limits

- **It misses damage.** On clean test photos recall is about 0.60. Do not use it to decide that a road is
  safe.
- **Very dark photos do not work.** 0.145 is better than 0.013 but still too low to be useful.
- **The corruptions are simulated.** Real night photos and real camera shake may behave differently.
- **One training run each.** Small differences, such as 0.012 on clean photos, could be chance.
- **Potholes are not detected.** They are kept out of training on purpose, to test unfamiliar damage later.
- **Only four sources.** The scores are for roads like those in training. India and the drone photos have
  not been scored yet.
