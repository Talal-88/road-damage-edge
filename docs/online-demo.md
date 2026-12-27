# Online demo

https://talal-88.github.io/road-damage-edge/ finds cracks in your browser, with nothing to install. The page
downloads the INT8 model and the engine once (about 21 MB). After that, your own device does all the work.

## Privacy

There is no server that could receive a photo: GitHub Pages only hands out files. The page also tells the
browser to block connections to any other website.

## Compared with `rde demo`

| | Online | Local ([demo.md](demo.md)) |
|---|---|---|
| Boxes from the INT8 model | yes | yes |
| Familiar or not | yes | yes |
| Blur, glare and low light | yes | yes |
| PyTorch model and speed comparison | no | yes |
| Heatmap | no | yes |
| Review queue | no | yes |

The engine is ONNX Runtime Web with one thread, because GitHub Pages cannot send the headers that browsers
want before they allow more. One photo took about 0.4 s on the test laptop (Ryzen 7 7730U). A photo that is
not square takes twice as long, because the familiar check needs a second run.

## Same results as Python

`web/steps.js` prepares the photo, removes duplicate boxes and measures how familiar the photo is. On 120
RDD2022 photos, half of them cut to a wide or tall shape, it gave the same boxes and the same familiar or
unfamiliar answer as the Python version. The scores differed by less than 0.000001.

This took some care. The first version resized photos with ordinary decimal numbers, while OpenCV uses whole
numbers, so some pixels were off by 1 out of 255. That was enough to change the list of boxes on 10 of the 120
photos and to move other scores by up to 0.12. The browser now copies OpenCV's arithmetic, and the tests
compare both versions on every change. It also shows a limit of the model: tiny changes in a photo can move a
score, so a box just above the 0.25 threshold should not be trusted much.

Your own photos can still give slightly different scores than in Python. Photos larger than 1280 pixels are
made smaller by the browser, and each browser does that in its own way. The random details of glare, blur and
low light differ too.

## Build it yourself

```powershell
uv run rde build-site outputs\site
```

```powershell
uv run python -m http.server 8000 --bind 127.0.0.1 --directory outputs\site
```

Then open http://127.0.0.1:8000. The engine comes from npm and is checked against a fixed hash. Every change on
`main` that affects the page is published by `.github/workflows/pages.yml`.
