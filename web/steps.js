// The steps around the network, written to give the same results as the Python version.
// Photos are { data, width, height } with RGBA bytes, like the browser's ImageData.

const GREY = 114;
const ONE = 2048; // OpenCV stores the weights of a resize as whole numbers out of 2048

/** Round like Python does: halves go to the even neighbour. */
export function round(value) {
  const low = Math.floor(value);
  const rest = value - low;
  if (rest !== 0.5) return Math.round(value);
  return low % 2 === 0 ? low : low + 1;
}

/**
 * Resize with bilinear interpolation. This copies the whole-number arithmetic of OpenCV, because
 * the INT8 model gives visibly different scores when pixels are rounded in another way.
 */
export function resize(photo, width, height) {
  if (photo.width === width && photo.height === height) return photo;
  const columns = positions(photo.width, width);
  const rows = positions(photo.height, height);
  // At the left and right edge, OpenCV uses the outermost pixel alone.
  for (let x = 0; x < width; x++) {
    if (columns.first[x] === columns.second[x]) {
      columns.near[x] = ONE;
      columns.far[x] = 0;
    }
  }
  const from = photo.data;
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const top = rows.first[y] * photo.width;
    const bottom = rows.second[y] * photo.width;
    for (let x = 0; x < width; x++) {
      const left = columns.first[x];
      const right = columns.second[x];
      const near = columns.near[x];
      const far = columns.far[x];
      const to = (y * width + x) * 4;
      for (let c = 0; c < 3; c++) {
        const above = from[(top + left) * 4 + c] * near + from[(top + right) * 4 + c] * far;
        const below = from[(bottom + left) * 4 + c] * near + from[(bottom + right) * 4 + c] * far;
        const upper = (rows.near[y] * (above >> 4)) >> 16;
        const lower = (rows.far[y] * (below >> 4)) >> 16;
        data[to + c] = (upper + lower + 2) >> 2;
      }
      data[to + 3] = 255;
    }
  }
  return { data, width, height };
}

/** For every new pixel: the two old pixels around it, and the weight of each. */
function positions(from, to) {
  const first = new Int32Array(to);
  const second = new Int32Array(to);
  const near = new Int32Array(to);
  const far = new Int32Array(to);
  const step = 1 / (to / from);
  for (let i = 0; i < to; i++) {
    const place = Math.fround((i + 0.5) * step - 0.5);
    const low = Math.floor(place);
    const share = Math.fround(place - low);
    first[i] = Math.min(Math.max(low, 0), from - 1);
    second[i] = Math.min(Math.max(low + 1, 0), from - 1);
    near[i] = round(Math.fround(1 - share) * ONE);
    far[i] = round(share * ONE);
  }
  return { first, second, near, far };
}

/** Where a photo goes inside the square that the network sees. */
export function placement(width, height, size) {
  const scale = Math.min(size / width, size / height);
  const newWidth = Math.max(round(width * scale), 1);
  const newHeight = Math.max(round(height * scale), 1);
  return {
    width: newWidth,
    height: newHeight,
    left: round((size - newWidth) / 2 - 0.1),
    top: round((size - newHeight) / 2 - 0.1),
  };
}

/** Fit a photo into a grey square. Returns red, green and blue one after the other, from 0 to 1. */
export function toInput(photo, size) {
  const place = placement(photo.width, photo.height, size);
  const small = resize(photo, place.width, place.height);
  const area = size * size;
  const input = new Float32Array(3 * area).fill(GREY / 255);
  for (let y = 0; y < place.height; y++) {
    for (let x = 0; x < place.width; x++) {
      const from = (y * place.width + x) * 4;
      const to = (y + place.top) * size + x + place.left;
      for (let c = 0; c < 3; c++) input[c * area + to] = small.data[from + c] / 255;
    }
  }
  return input;
}

/** Fill the missing part of a square with a mirror image of the photo. */
export function mirrorToSquare(photo) {
  const { width, height } = photo;
  if (width === height) return photo;
  const size = Math.max(width, height);
  const top = Math.floor((size - height) / 2);
  const left = Math.floor((size - width) / 2);
  const from = new Uint32Array(photo.data.buffer, photo.data.byteOffset, width * height);
  const to = new Uint32Array(size * size);
  const columns = Int32Array.from({ length: size }, (_, x) => reflect(x - left, width));
  for (let y = 0; y < size; y++) {
    const row = reflect(y - top, height) * width;
    for (let x = 0; x < size; x++) to[y * size + x] = from[row + columns[x]];
  }
  return { data: new Uint8ClampedArray(to.buffer), width: size, height: size };
}

function reflect(place, length) {
  if (length === 1) return 0;
  const period = 2 * (length - 1);
  const inside = ((place % period) + period) % period;
  return inside < length ? inside : period - inside;
}

/** Turn the raw output into boxes in photo pixels, most confident first. */
export function toBoxes(output, photo, settings) {
  const { labels, confidence, iou, imageSize } = settings;
  const count = output.length / (4 + labels.length);
  const found = [];
  for (let i = 0; i < count; i++) {
    let best = 0;
    for (let k = 1; k < labels.length; k++) {
      if (output[(4 + k) * count + i] > output[(4 + best) * count + i]) best = k;
    }
    const score = output[(4 + best) * count + i];
    if (score <= confidence) continue;
    const [x, y, w, h] = [0, 1, 2, 3].map((row) => output[row * count + i]);
    found.push({ label: labels[best], score, box: [x - w / 2, y - h / 2, x + w / 2, y + h / 2] });
  }
  found.sort((a, b) => b.score - a.score);

  const place = placement(photo.width, photo.height, imageSize);
  const back = (value, border, small, large) =>
    Math.min(Math.max(((value - border) * large) / small, 0), large);
  return withoutDuplicates(found, iou).map(({ label, score, box: [x1, y1, x2, y2] }) => ({
    label,
    score,
    box: [
      back(x1, place.left, place.width, photo.width),
      back(y1, place.top, place.height, photo.height),
      back(x2, place.left, place.width, photo.width),
      back(y2, place.top, place.height, photo.height),
    ],
  }));
}

/** Drop boxes that mostly cover a more confident box of the same damage type. */
function withoutDuplicates(found, limit) {
  const kept = [];
  for (const one of found) {
    if (!kept.some((other) => other.label === one.label && overlap(other.box, one.box) > limit)) {
      kept.push(one);
    }
  }
  return kept;
}

function overlap(a, b) {
  const width = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const height = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (width <= 0 || height <= 0) return 0;
  const area = (box) => (box[2] - box[0]) * (box[3] - box[1]);
  return (width * height) / (area(a) + area(b) - width * height);
}

/** How far a photo is from the training photos. "memory" holds mean, spread and one row per photo. */
export function distance(features, memory, neighbours) {
  const size = features.length;
  const direction = new Float64Array(size);
  let length = 0;
  for (let i = 0; i < size; i++) {
    direction[i] = (features[i] - memory[i]) / memory[size + i];
    length += direction[i] ** 2;
  }
  length = Math.max(Math.sqrt(length), 1e-12);
  const similar = [];
  for (let start = 2 * size; start < memory.length; start += size) {
    let sum = 0;
    for (let i = 0; i < size; i++) sum += direction[i] * memory[start + i];
    similar.push(sum / length);
  }
  similar.sort((a, b) => b - a);
  return 1 - similar[neighbours - 1];
}
