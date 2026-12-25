"""Measure the size and speed of model files on this computer."""

import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROUNDS = 3
WARM_UP = 3
RUNS_PER_ROUND = 10


def load_runner(path: Path, image_size: int, threads: int) -> Callable[[], None]:
    """Return a function that runs the network once on a fixed random image."""
    image = np.random.default_rng(0).random((1, 3, image_size, image_size), dtype=np.float32)
    if path.suffix == ".onnx":
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        session = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        name = session.get_inputs()[0].name
        return lambda: session.run(None, {name: image})

    import torch
    from ultralytics import YOLO

    torch.set_num_threads(threads)
    # The layout Ultralytics uses on a CPU. The default one is much slower and would be unfair.
    layout = torch.channels_last
    model = YOLO(path).model.float().fuse().eval().to(memory_format=layout)
    tensor = torch.from_numpy(image).to(memory_format=layout)

    def run() -> None:
        with torch.inference_mode():
            model(tensor)

    return run


def time_model(path: Path, image_size: int, threads: int) -> list[float]:
    """Milliseconds per run, after a warm-up."""
    run = load_runner(path, image_size, threads)
    for _ in range(WARM_UP):
        run()
    times = []
    for _ in range(RUNS_PER_ROUND):
        start = time.perf_counter()
        run()
        times.append((time.perf_counter() - start) * 1000)
    return times


def time_in_new_process(path: Path, image_size: int, threads: int) -> list[float]:
    # PyTorch and ONNX Runtime keep their own busy threads, which would slow each other down.
    command = [sys.executable, "-m", "road_damage_edge.benchmark"]
    command += [str(path), str(image_size), str(threads)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise ValueError(f"could not run {path}: {done.stderr.strip().splitlines()[-1]}")
    return json.loads(done.stdout.splitlines()[-1])


def benchmark(models: list[Path], image_size: int, thread_counts: list[int]) -> dict:
    """Time every model. The models take turns, so a change in CPU speed affects them all."""
    for path in models:
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing")
    results = []
    for threads in thread_counts:
        times: dict[Path, list[float]] = {path: [] for path in models}
        for _ in range(ROUNDS):
            for path in models:
                times[path] += time_in_new_process(path, image_size, threads)
        results += [
            {
                "model": path.name,
                "size_mb": round(path.stat().st_size / 1e6, 2),
                "threads": threads,
                "median_ms": round(float(np.median(values)), 1),
                "p95_ms": round(float(np.percentile(values, 95)), 1),
                "runs": len(values),
            }
            for path, values in times.items()
        ]
    return {
        "cpu": platform.processor(),
        "system": platform.platform(),
        "image_size": image_size,
        "results": results,
    }


def table(report: dict) -> str:
    lines = [
        "| Model | Size (MB) | Threads | Median (ms) | 95% under (ms) |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {row['model']} | {row['size_mb']:.1f} | {row['threads']} "
        f"| {row['median_ms']:.1f} | {row['p95_ms']:.1f} |"
        for row in report["results"]
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    file, size, thread_count = sys.argv[1:]
    print(json.dumps(time_model(Path(file), int(size), int(thread_count))))
