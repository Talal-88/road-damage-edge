# Training

Two versions of the detector are trained, both starting from YOLO11n weights pretrained on COCO:

- **Baseline:** the standard Ultralytics augmentation.
- **Robust:** the same, but half of the training photos also get motion blur, glare or low light at
  level 1 or 2. Level 3 is never used in training, to test whether the gain carries over.

The settings are in [configs/default.yaml](../configs/default.yaml), and the scores are in
[results.md](results.md).

## On Kaggle

You need a Kaggle account with GPU and internet access turned on, which usually means a verified phone
number.

1. Create a notebook on Kaggle and import
   [notebooks/kaggle_train.ipynb](../notebooks/kaggle_train.ipynb) with **File > Import Notebook**.
2. In the settings panel, choose **GPU T4 x2** and turn **Internet** on.
3. Run all cells with `TIMING_ONLY = True`. The training cell prints how long everything would take.
4. Set `TIMING_ONLY = False` and use **Save Version > Save & Run All**. It keeps running when you close
   the browser.
5. If it says that training is not finished, open the notebook again, add the output of the finished
   version with **Add Input**, and repeat step 4. It continues from the last checkpoint.
6. When it is done, download the output: `runs/` and `road-damage-results.zip`.

Both models and the scoring took 7 hours 11 minutes in one session on a T4.

Set `SESSION_HOURS` below the session limit that Kaggle shows. The notebook stops before the limit,
because Kaggle may not keep the files of a session that was cut off.

## On your own GPU

`uv sync` installs the CPU build of PyTorch, so install a CUDA build that fits your driver first.

```powershell
uv run --no-sync rde train baseline --device 0
```

```powershell
uv run --no-sync rde train robust --robust --device 0
```

An unfinished run continues when you give the same command again. `--max-hours` stops it in time.

## Scoring

```powershell
uv run rde evaluate runs\robust\weights\best.pt results\robust_val.json --split val
```

This measures mAP on clean photos and on all nine corruptions. Every model sees exactly the same
corrupted photos. Decisions are made on `val`, and `test` is only used for the final scores.

To compare two score files of the same split, and optionally draw a chart:

```powershell
uv run rde compare results\baseline_test.json results\robust_test.json --chart docs\images\robustness.svg
```

The scores of the published models are in [results/](../results).
