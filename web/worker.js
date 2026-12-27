// Runs the model away from the page, so that the page stays responsive.
import * as ort from "./vendor/ort.wasm.bundle.min.mjs";
import { addCondition } from "./conditions.js";
import { distance, mirrorToSquare, toBoxes, toInput } from "./steps.js";

ort.env.wasm.numThreads = 1; // more need special server headers, which GitHub Pages cannot send
ort.env.wasm.wasmPaths = {
  wasm: new URL("./vendor/ort-wasm-simd-threaded.wasm", import.meta.url).href,
};

async function get(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error(`could not load ${name} (${response.status})`);
  return response;
}

async function load() {
  const [settings, model, memory] = await Promise.all([
    get("settings.json").then((response) => response.json()),
    get("model.onnx").then((response) => response.arrayBuffer()),
    get("memory.bin").then((response) => response.arrayBuffer()),
  ]);
  const session = await ort.InferenceSession.create(new Uint8Array(model), {
    executionProviders: ["wasm"],
  });
  return { settings, session, memory: new Float32Array(memory) };
}

const ready = load();
ready.then(
  () => postMessage({ type: "ready" }),
  (error) => postMessage({ type: "failed", message: error.message }),
);

async function look({ session, settings }, photo) {
  const size = settings.imageSize;
  const input = new ort.Tensor("float32", toInput(photo, size), [1, 3, size, size]);
  const start = performance.now();
  const result = await session.run({ [session.inputNames[0]]: input });
  const [boxes, features] = session.outputNames.map((name) => result[name].data);
  return { boxes, features, milliseconds: performance.now() - start };
}

async function inspect({ id, photo, condition, level }) {
  const parts = await ready;
  const changed = condition ? addCondition(photo, condition, level) : photo;
  const first = await look(parts, changed);
  // The grey border of a photo that is not square would make it look unfamiliar.
  const square = photo.width === photo.height;
  const { features } = square ? first : await look(parts, mirrorToSquare(changed));
  postMessage({
    type: "result",
    id,
    photo: changed,
    boxes: toBoxes(first.boxes, changed, parts.settings),
    distance: distance(features, parts.memory, parts.settings.neighbours),
    limit: parts.settings.limit,
    milliseconds: first.milliseconds,
  });
}

// One photo at a time. While one is running, only the newest request is kept.
let waiting = null;
let busy = false;

onmessage = async ({ data }) => {
  waiting = data;
  if (busy) return;
  busy = true;
  while (waiting) {
    const request = waiting;
    waiting = null;
    try {
      await inspect(request);
    } catch (error) {
      postMessage({ type: "failed", message: error.message });
    }
  }
  busy = false;
};
