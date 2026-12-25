# Unfamiliar photos

A detector always answers, even for a road or a kind of damage it has never seen. This check compares a
photo with the training photos and says when they are too different.

## Use

`rde detect` adds a line such as `photo: familiar (distance 0.31, limit 0.45)`. To turn this off, leave
`unfamiliar.memory` empty in [configs/default.yaml](../configs/default.yaml).

A memory file belongs to one model file, and using it with another one is refused. Two are published and
downloaded on first use:

| `model.weights` | `unfamiliar.memory` |
|---|---|
| `weights/road-damage-robust.pt` | `weights/road-damage-robust-memory.npz` |
| `weights/road-damage-robust-int8.onnx` | `weights/road-damage-robust-int8-memory.npz` |

For any other model, make your own. This needs the prepared dataset and takes about 6 minutes on a laptop:

```powershell
uv run rde learn-familiar weights\my-memory.npz
```

ONNX files from v0.4.0 do not return features. Delete them from `weights/` to get the new ones.

## How it works

1. The network turns a photo into 256 numbers: the average of its last layer before it looks for boxes.
   For a square photo they come from the same run as the boxes, so the network does not run twice.
2. The memory holds these numbers for 3,000 random training photos.
3. The distance of a new photo is the cosine distance to its 10th nearest training photo.
4. The limit is set on the validation photos, so that 5% of normal photos are flagged by mistake.

**Photos that are not square** need a second run. Every photo in the dataset is square, so the grey border
that is normally added to other shapes looks strange to the network. The border is filled with a mirror
image instead. This does not change the boxes.

## Results

AUROC is the chance that an unfamiliar photo gets a larger distance than a normal test photo. 0.5 is
guessing and 1.0 is perfect. "Low confidence" uses the detector's own confidence instead.

| Photos | Count | Flagged | AUROC | AUROC, INT8 | Low confidence |
|---|---|---|---|---|---|
| Normal test photos | 1,791 | 4% | - | - | - |
| India | 3,047 | 68% | 0.95 | 0.94 | 0.84 |
| Drone photos | 1,182 | 71% | 0.94 | 0.89 | 0.62 |
| Potholes | 914 | 18% | 0.69 | 0.69 | 0.51 |
| Potholes, Japan only | 695 | 21% | 0.65 | 0.65 | 0.43 |

- **New places are found well**, and much better than with low confidence.
- **Potholes are mostly missed.** They cover a small part of a photo of an otherwise familiar road. "Japan
  only" compares photos from one country, so it is the fairer number.
- **INT8 flags fewer new places** at the same limit: 57% of India and 51% of the drone photos, against
  68% and 71%.

About 80 variants were compared: different layers, Mahalanobis and cosine distance, and small regions instead
of the whole photo. This was done on one half of the unfamiliar photos. The table uses only the other half.
Regions around the detections were little better than guessing for potholes. Comparing every small area of
the photo gained at most 0.02 there, but was clearly worse for India.

To repeat it:

```powershell
uv run rde test-unfamiliar weights\road-damage-robust-memory.npz results\unfamiliar.json
```

## Limits

- **Familiar does not mean safe.** The check does not reliably notice new damage on a familiar kind of road.
- **Bad conditions are flagged too.** Of 250 test photos, 61% were flagged after level 3 motion blur, 36%
  after glare and 80% after low light. That is useful, because the detector is weak there as well.
- **Very wide photos are flagged too often.** After cropping 200 normal photos to 16:9, 17% were flagged. For
  4:3, 3:4 and 9:16 it was 6 to 9%.
- **False alarms are uneven.** Normal photos from Japan are flagged most (8%), those from the Czech
  Republic never.
- **New places also mean new cameras.** The test cannot tell which of the two makes the photos look different.
