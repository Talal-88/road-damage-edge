# Review queue

Labelling photos takes time, so it helps to label the ones that teach the model most. The review queue
picks them from a folder. After a person has labelled them, the model is trained further.

## Use

**1. Pick photos.** This looks through a folder, including subfolders, and copies 100 photos to a new one:

```powershell
uv run rde review path\to\photos outputs\queue --count 100
```

The new folder contains:

- **`images`:** the chosen photos, most useful first.
- **`suggestions`:** what the detector already found, as YOLO text files.
- **`labels`:** empty, your labels go here.
- **`classes.txt`:** the four damage types, in the order of their numbers.
- **`queue.csv`:** where each photo came from and why it was picked.

**2. Label them.** Use any tool that writes YOLO text files and save them in `labels`, with the name of the
photo. Write an empty file for a photo without damage. Photos without a file count as not checked and are
skipped, so you can stop at any time. Suggestions are never used as labels. Copy one to `labels` only after
you have checked it.

**3. Train.** This needs the prepared dataset ([data.md](data.md)) and, in practice, a GPU:

```powershell
uv run --no-sync rde retrain next outputs\queue --device 0
```

It continues from `model.weights` with the new photos and 1,000 old ones, so the model does not forget what
it knew. The new weights are in `runs\next\weights\last.pt`. They also know potholes, if you labelled some.
A memory file belongs to one model, so make a new one with `rde learn-familiar` ([unfamiliar.md](unfamiliar.md)).

## How photos are chosen

1. Unfamiliar photos go first. Familiar ones are only used when there are too few.
2. Each photo gets a doubt score: highest when the strongest box has a confidence of 0.5, and 0 when the
   detector is certain.
3. Photos are picked one at a time by doubt times the distance to the photos already picked. This avoids
   labelling the same spot twice.

Being unfamiliar is not enough on its own. In a trial on photos from India, 42% of the most unfamiliar
photos showed damage, the same as random photos. Taking the detector's doubt into account
raised it to 63%. This trial picked 200 of 2,000 photos, five times, and was used to choose the method.

## Test

The question is whether the chosen photos make a better model than the same number of random ones. India
plays a new city that the model has never seen:

- Its 7,706 photos, including potholes, are split into a pool and a test half. Photos of the same spot stay
  on one side.
- Each time, 2,000 photos of the pool "arrive", and 100 or 300 of them are labelled. The labels come from
  the dataset.
- Photos are chosen randomly, by unfamiliarity alone, or by the review queue.
- Everything is repeated three times with other photos, which gives 18 models.
- The main score is the mAP50 on the test half over longitudinal cracks, alligator cracks and potholes.
  Transverse cracks are left out, because India has too few of them. The normal test photos show whether
  the model forgets.

To repeat it, run [notebooks/kaggle_review.ipynb](../notebooks/kaggle_review.ipynb) on Kaggle.
