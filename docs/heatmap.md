# Heatmap

Shows which parts of a photo led to the boxes. This helps to notice a model that is right for the wrong
reason, for example because it looks at the kerb instead of the crack.

```powershell
uv run rde detect path\to\photo.jpg --heatmap outputs\heatmap.jpg
```

Bright areas mattered most. When nothing was found, the map shows the strongest weak hint instead. It needs a
PyTorch model (`.pt`), because ONNX files cannot compute gradients.

## How it works

1. Run the photo through the network and take the scores of all boxes above the confidence limit.
2. Go backwards to find out how much each position of layer 13 raised those scores. Boxes of every size
   depend on this layer, and it still has a fine grid of 40 x 40.
3. Multiply that by how active the layer was at the same position, and stretch the result over the photo.

This is LayerCAM. The better-known Grad-CAM does the same with one average weight for the whole photo. That
suits a network that names a whole photo, but a box only depends on a small part of it.

## Does it show the right areas?

A heatmap can look convincing and still be wrong. To check, the hottest 10% of the photo is blurred until
nothing can be recognised there, and the photo goes through the detector again. If those areas really
mattered, the confidence should drop.

| Hidden area | Drop in confidence |
|---|---|
| Our heatmap (LayerCAM) | 76% |
| Plain Grad-CAM | 25% |
| Heatmap of another photo | 19% |

- **Photos:** 200 random test photos, of which the 128 with a detection and an earlier photo to borrow a
  heatmap from count.
- **Another photo's heatmap** is a stricter comparison than a random spot, because damage is often in the same
  part of the photo.
- **Choosing the method:** the layer and the method were picked on 48 validation photos, among six layers.
- **Limits:** this shows where the model looked, not whether it was right. Blurring also changes the photo in
  a way the model may not know, so a part of the drop comes from that.

To repeat it, prepare the dataset ([data.md](data.md)) and run this. It takes a few minutes:

```powershell
uv run rde test-heatmap results\heatmap.json
```
