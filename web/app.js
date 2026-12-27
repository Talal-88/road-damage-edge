const LONGEST_SIDE = 1280; // phone photos are much larger than what the network sees
const COLOUR = "#ffa500";

const find = (id) => document.getElementById(id);
const canvas = find("result");
const context = canvas.getContext("2d");
const status = find("status");
const worker = new Worker("./worker.js", { type: "module" });

let photo = null;
let latest = 0;

function say(text, kind = "") {
  status.textContent = text;
  status.className = kind;
}

async function open(source) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(source);
  } catch {
    say("This file is not a photo that your browser can open.", "bad");
    return;
  }
  const scale = Math.min(1, LONGEST_SIDE / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const pad = new OffscreenCanvas(width, height).getContext("2d");
  pad.fillStyle = "white"; // behind transparent pictures
  pad.fillRect(0, 0, width, height);
  pad.imageSmoothingQuality = "high";
  pad.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  photo = pad.getImageData(0, 0, width, height);
  look();
}

function look() {
  if (!photo) return;
  const condition = document.querySelector("input[name=condition]:checked").value;
  find("level").disabled = !condition;
  say("Looking for damage…");
  latest += 1;
  const { data, width, height } = photo;
  worker.postMessage({
    id: latest,
    photo: { data, width, height },
    condition,
    level: Number(find("level").value),
  });
}

function show({ photo: seen, boxes, distance, limit, milliseconds }) {
  canvas.width = seen.width;
  canvas.height = seen.height;
  context.putImageData(new ImageData(seen.data, seen.width, seen.height), 0, 0);
  const unit = Math.max(seen.width, seen.height) / 600;
  context.lineWidth = 2.5 * unit;
  context.font = `600 ${15 * unit}px system-ui, sans-serif`;
  context.textBaseline = "top";
  // The most confident box is drawn last, so its label stays readable.
  for (const { label, score, box } of [...boxes].reverse()) {
    const [x1, y1, x2, y2] = box;
    const text = `${label} ${score.toFixed(2)}`;
    const width = context.measureText(text).width + 8 * unit;
    const left = Math.max(0, Math.min(x1, seen.width - width));
    const top = Math.max(0, y1 - 21 * unit);
    context.strokeStyle = COLOUR;
    context.strokeRect(x1, y1, x2 - x1, y2 - y1);
    context.fillStyle = COLOUR;
    context.fillRect(left, top, width, 21 * unit);
    context.fillStyle = "black";
    context.fillText(text, left + 4 * unit, top + 3 * unit);
  }

  const found = boxes.map(({ label, score }) => `${label} ${score.toFixed(2)}`);
  const summary = found.length ? `Found: ${found.join(", ")}.` : "No damage found.";
  canvas.setAttribute("aria-label", `The photo with boxes. ${summary}`);
  find("found").textContent = summary;
  const numbers = `(distance ${distance.toFixed(2)}, limit ${limit.toFixed(2)})`;
  const strange = distance > limit;
  find("familiar").textContent = strange
    ? `Unfamiliar photo ${numbers}. Do not rely on the boxes, check it by hand.`
    : `Familiar photo ${numbers}. It looks like the training photos.`;
  find("familiar").className = strange ? "warn" : "";
  find("time").textContent = `The network took ${Math.round(milliseconds)} ms on your device.`;
  find("output").hidden = false;
  say("");
}

worker.onmessage = ({ data }) => {
  if (data.type === "result" && data.id === latest) show(data);
  if (data.type === "ready" && !photo) say("Ready. Choose a photo or an example.");
  if (data.type === "failed") say(`Something went wrong: ${data.message}`, "bad");
};
worker.onerror = () => say("Your browser could not start the detector. Try a newer one.", "bad");

find("file").addEventListener("change", ({ target }) => {
  if (target.files[0]) open(target.files[0]);
  target.value = ""; // so that the same photo can be chosen again
});
for (const button of document.querySelectorAll("#examples button")) {
  button.addEventListener("click", async () => {
    try {
      open(await (await fetch(button.querySelector("img").src)).blob());
    } catch {
      say("Could not load the example.", "bad");
    }
  });
}
document.querySelectorAll("input[name=condition]").forEach((one) => (one.onchange = look));
find("level").onchange = look;

const drop = find("drop");
addEventListener("dragover", (event) => {
  event.preventDefault();
  drop.classList.add("over");
});
addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) drop.classList.remove("over");
});
addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  if (event.dataTransfer.files[0]) open(event.dataTransfer.files[0]);
});
