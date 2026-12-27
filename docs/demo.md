# Demo page

```powershell
uv run rde demo
```

Then open http://127.0.0.1:7860. The first start takes longer, because it downloads the two models and the
memory file (about 10 MB). Press Ctrl+C to stop. Use `--port` if the port is taken.

## One photo

Choose your own photo or an example, add blur, glare or low light if you like, and press **Find damage**:

- **Familiar or not:** whether the photo looks like the training photos ([unfamiliar.md](unfamiliar.md)).
- **PyTorch and INT8:** the same model, normal and compressed, with size, time and boxes.
- **Where the model looked:** the heatmap of the PyTorch model ([heatmap.md](heatmap.md)).

The time is the fastest of five runs and covers the whole step from photo to boxes, with all CPU cores. It
still changes a little from one photo to the next. For careful measurements see [optimization.md](optimization.md).

## Review queue

Add up to 50 photos to see which ones are most worth labelling. This is only a preview. To make a folder for
labelling, use `rde review` ([review.md](review.md)).

## Privacy

- The page only listens on your own computer, and the photos stay there. Gradio's usage statistics, web fonts,
  run history and share button are turned off.
- Uploads are kept in a temporary folder. They are deleted after about an hour, and the folder is deleted when
  you stop the page with Ctrl+C.

## Limits

- The model misses damage and does not know potholes ([results.md](results.md)).
- Photos are made smaller, to at most 1280 pixels on the longer side, before anything else happens.
- `model.weights` must be a `.pt` file here, because the heatmap needs one.
