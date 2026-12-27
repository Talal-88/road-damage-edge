// Runs the browser code on inputs from test_web.py and prints the results as JSON.
import { readFileSync } from "node:fs";
import { addCondition } from "../web/conditions.js";
import { distance, mirrorToSquare, resize, toBoxes, toInput } from "../web/steps.js";

const given = JSON.parse(readFileSync(0, "utf8"));
const settings = given.settings;
const list = ({ data, width, height }) => ({ data: Array.from(data), width, height });
const photos = given.photos.map((photo) => ({ ...photo, data: Uint8ClampedArray.from(photo.data) }));
const conditions = ["motion_blur", "glare", "low_light"];

const results = {
  resized: photos.map((photo) => list(resize(photo, 64, 48))),
  inputs: photos.map((photo) => Array.from(toInput(photo, settings.imageSize))),
  squares: photos.map((photo) => list(mirrorToSquare(photo))),
  boxes: photos.map((photo) => toBoxes(Float32Array.from(given.output), photo, settings)),
  distance: distance(given.features, Float32Array.from(given.memory), settings.neighbours),
  conditions: Object.fromEntries(
    conditions.map((kind) => [
      kind,
      [1, 3, 3].map((level) => list(addCondition(photos.at(-1), kind, level))),
    ]),
  ),
};
process.stdout.write(JSON.stringify(results));
