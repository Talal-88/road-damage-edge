// Poor camera conditions, with the same strengths as corrupt.py. The random details differ from
// the Python version, so the pictures look alike but are not identical.

const BLUR_LENGTH = { 1: 0.01, 2: 0.02, 3: 0.04 };
const GLARE = { 1: [0.5, 0.15], 2: [0.8, 0.25], 3: [1.0, 0.4] };
const LOW_LIGHT = { 1: [0.35, 400], 2: [0.15, 150], 3: [0.06, 60] };
const PICKS = 4096;

/** Return a changed copy. The same photo and strength always give the same result. */
export function addCondition(photo, kind, level) {
  const random = generator(kind.length);
  return { motion_blur: motionBlur, glare, low_light: lowLight }[kind](photo, level, random);
}

/** A small repeatable random number generator (mulberry32). */
function generator(seed) {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let mixed = Math.imul(state ^ (state >>> 15), state | 1);
    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61);
    return ((mixed ^ (mixed >>> 14)) >>> 0) / 2 ** 32;
  };
}

function motionBlur({ data, width, height }, level, random) {
  const angle = random() * Math.PI;
  const length = Math.max(3, BLUR_LENGTH[level] * Math.max(width, height));
  const reach = Math.floor((Math.ceil(length) | 1) / 2);
  const steps = new Map();
  for (let i = 0; i <= 200; i++) {
    const along = (i / 200 - 0.5) * length;
    const x = Math.round(along * Math.cos(angle));
    const y = Math.round(along * Math.sin(angle));
    if (Math.max(Math.abs(x), Math.abs(y)) <= reach) steps.set(`${x},${y}`, [x, y]);
  }
  const line = [...steps.values()];
  const result = new Uint8ClampedArray(data.length);
  const inside = (value, size) => {
    const flipped = value < 0 ? -value - 1 : value >= size ? 2 * size - value - 1 : value;
    return Math.min(Math.max(flipped, 0), size - 1);
  };
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let [red, green, blue] = [0, 0, 0];
      for (const [dx, dy] of line) {
        const from = (inside(y + dy, height) * width + inside(x + dx, width)) * 4;
        red += data[from];
        green += data[from + 1];
        blue += data[from + 2];
      }
      const to = (y * width + x) * 4;
      result[to] = red / line.length;
      result[to + 1] = green / line.length;
      result[to + 2] = blue / line.length;
      result[to + 3] = 255;
    }
  }
  return { data: result, width, height };
}

function glare({ data, width, height }, level, random) {
  const [strength, spread] = GLARE[level];
  const radius = spread * Math.max(width, height);
  const curve = (size) => {
    const centre = (0.2 + 0.6 * random()) * size;
    return Float64Array.from({ length: size }, (_, i) =>
      Math.exp(-((i - centre) ** 2) / (2 * radius ** 2)),
    );
  };
  const [alongX, alongY] = [curve(width), curve(height)];
  const result = new Uint8ClampedArray(data);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const light = strength * alongX[x] * alongY[y];
      const at = (y * width + x) * 4;
      for (let c = 0; c < 3; c++) result[at + c] += (255 - result[at + c]) * light;
    }
  }
  return { data: result, width, height };
}

function lowLight({ data, width, height }, level, random) {
  const [light, photons] = LOW_LIGHT[level];
  // For every pixel value, many random results of collecting few photons.
  const table = new Uint8ClampedArray(256 * PICKS);
  for (let value = 0; value < 256; value++) {
    const expected = (value / 255) ** 2.2 * light * photons;
    for (let i = 0; i < PICKS; i++) {
      const share = Math.min(poisson(expected, random) / photons, 1);
      table[value * PICKS + i] = 255 * share ** (1 / 2.2);
    }
  }
  const result = new Uint8ClampedArray(data);
  for (let i = 0; i < result.length; i++) {
    if (i % 4 !== 3) result[i] = table[result[i] * PICKS + Math.floor(random() * PICKS)];
  }
  return { data: result, width, height };
}

/** Knuth's method. The mean stays below 150 here, so it is fast enough. */
function poisson(mean, random) {
  const limit = Math.exp(-mean);
  let count = 0;
  for (let product = random(); product > limit; product *= random()) count++;
  return count;
}
