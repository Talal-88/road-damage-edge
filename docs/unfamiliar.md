# Unfamiliar photos

A detector always answers, even for a road or a kind of damage it has never seen. This check compares a
photo with the training photos and says when they are too different.

## Use

```powershell
uv run rde learn-familiar weights\road-damage-robust-memory.npz
```

This needs the prepared dataset and takes about 6 minutes on a laptop. Then set `unfamiliar.memory` in
[configs/default.yaml](../configs/default.yaml) to that file. `rde detect` now adds a line such as
`photo: familiar (distance 0.31, limit 0.45)`.

A memory file belongs to one model file. Using it with another one is refused. ONNX files from v0.4.0 do not
return features, so export them again with `rde export`.

## How it works

1. The network turns a photo into 256 numbers: the average of its last layer before it looks for boxes.
   For a square photo they come from the same run as the boxes, so the network does not run twice.
2. The memory holds these numbers for 3,000 random training photos.
3. The distance of a new photo is the cosine distance to its 10th nearest training photo.
4. The limit is set on the validation photos, so that 5% of normal photos are flagged by mistake.

**Photos that are not square** need a second run. Every photo in the dataset is square, so the grey border
that is normally added to other shapes looks strange to the network. The border is filled with a mirror
image instead. This does not change the boxes.
