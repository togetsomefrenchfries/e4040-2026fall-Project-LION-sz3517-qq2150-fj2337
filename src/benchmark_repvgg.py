# Date (first repository commit): 2026-12-20T19:18:18-05:00 | JinFangZhuo | b5c40b5
# Written by (per team responsibility table): Fangzhuo Jin <fj2337@columbia.edu>
# Contribution: CPU inference latency and throughput measurement.
# Team LION | Original project share: 33.3%. Planned follow-up (see README):
# W1 (2026-12-21 to 2026-12-27): FJ2 Fangzhuo Jin.
# W2 (2026-12-28 to 2027-01-03): FJ3 Fangzhuo Jin.
# Provenance: existing team Keras code. AI assistance added attribution comments.
# Individual authorship and originality declarations require the contributor's confirmation.

import json
import platform
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

WARMUP_RUNS = 20
TIMED_RUNS = 100
BATCH_SIZES = [1, 64]

original_path = Path("results/repvgg/best_model.keras")
fused_path = Path("results/repvgg_fusion/fused_model.keras")
output_dir = Path("results/benchmark")
output_dir.mkdir(parents=True, exist_ok=True)

print("Loading models...")
original = keras.models.load_model(original_path, compile=False)
fused = keras.models.load_model(fused_path, compile=False)

# Use validation images as preloaded benchmark inputs.
(x_all, _), _ = keras.datasets.cifar10.load_data()
split = np.load("data/cifar10_split.npz")

val_indices = split["val_indices"]
mean = split["mean"].astype(np.float32)
std = split["std"].astype(np.float32)

# Both models use the same compiled TensorFlow execution mode.
@tf.function
def original_forward(x):
    return original(x, training=False)

@tf.function
def fused_forward(x):
    return fused(x, training=False)


def run_once(function, batch):
    # .numpy() ensures the result has completed before timing stops.
    return function(batch).numpy()


def benchmark_pair(batch_size):
    indices = val_indices[:batch_size]
    images = x_all[indices].astype(np.float32) / 255.0
    images = (images - mean) / std
    batch = tf.convert_to_tensor(images, dtype=tf.float32)

    # Warm up each graph before timing.
    for _ in range(WARMUP_RUNS):
        run_once(original_forward, batch)
        run_once(fused_forward, batch)

    original_times = []
    fused_times = []

    # Alternate which model runs first to reduce ordering effects.
    for run in range(TIMED_RUNS):
        if run % 2 == 0:
            order = [
                (original_forward, original_times),
                (fused_forward, fused_times),
            ]
        else:
            order = [
                (fused_forward, fused_times),
                (original_forward, original_times),
            ]

        for function, measurements in order:
            start = time.perf_counter()
            run_once(function, batch)
            measurements.append(time.perf_counter() - start)

    original_median = float(np.median(original_times))
    fused_median = float(np.median(fused_times))

    return {
        "batch_size": batch_size,
        "original_median_latency_ms": original_median * 1000,
        "original_images_per_second": batch_size / original_median,
        "fused_median_latency_ms": fused_median * 1000,
        "fused_images_per_second": batch_size / fused_median,
        "latency_speedup": original_median / fused_median,
    }


results = []

for batch_size in BATCH_SIZES:
    print(f"\nBenchmarking batch size {batch_size}...")
    result = benchmark_pair(batch_size)
    results.append(result)

    print(
        "Original: "
        f"{result['original_median_latency_ms']:.3f} ms/batch, "
        f"{result['original_images_per_second']:.2f} images/s"
    )
    print(
        "Fused:    "
        f"{result['fused_median_latency_ms']:.3f} ms/batch, "
        f"{result['fused_images_per_second']:.2f} images/s"
    )
    print(f"Latency speedup: {result['latency_speedup']:.3f}x")

report = {
    "tensorflow_version": tf.__version__,
    "platform": platform.platform(),
    "processor": platform.processor(),
    "devices": [device.name for device in tf.config.list_physical_devices()],
    "precision": "float32",
    "execution_mode": "tf.function; output converted to NumPy",
    "warmup_runs_per_model": WARMUP_RUNS,
    "timed_runs_per_model": TIMED_RUNS,
    "latency_statistic": "median",
    "throughput_calculation": "batch size divided by median batch latency",
    "results": results,
}

output_path = output_dir / "benchmark_results.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("\nBenchmark completed.")
print(f"Results saved: {output_path}")
