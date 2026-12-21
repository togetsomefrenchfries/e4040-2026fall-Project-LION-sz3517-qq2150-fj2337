# Date (first repository commit): 2026-12-20T19:18:16-05:00 | JinFangZhuo | 2fd94de
# Written by (per team responsibility table): Fangzhuo Jin <fj2337@columbia.edu>
# Contribution: Seed-42 test evaluation of the plain, multi-branch and fused classifiers.
# Team LION | Original project share: 33.3%. Planned follow-up (see README):
# W1 (2026-12-21 to 2026-12-27): FJ1 Fangzhuo Jin.
# W2 (2026-12-28 to 2027-01-03): FJ4 Fangzhuo Jin.
# Provenance: existing team Keras code. AI assistance added attribution comments.
# Individual authorship and originality declarations require the contributor's confirmation.

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

BATCH_SIZE = 128

baseline_path = Path("results/baseline_symmetric/best_model.keras")
repvgg_path = Path("results/repvgg/best_model.keras")
fused_path = Path("results/repvgg_fusion/fused_model.keras")
output_dir = Path("results/final_evaluation")
output_dir.mkdir(parents=True, exist_ok=True)

print("Loading models...")
baseline = keras.models.load_model(baseline_path, compile=False)
repvgg = keras.models.load_model(repvgg_path, compile=False)
fused = keras.models.load_model(fused_path, compile=False)

# Build models that expose the values before softmax.
classifier = repvgg.get_layer("classifier")
repvgg_features = keras.Model(repvgg.input, classifier.input)
classifier_kernel, classifier_bias = classifier.get_weights()

fused_logits_model = keras.Model(
    fused.input,
    fused.get_layer("fused_logits").output,
)

# Load the untouched official test set.
(_, _), (x_test, y_test) = keras.datasets.cifar10.load_data()
y_test = y_test.reshape(-1)

# Use statistics calculated from the training split.
split = np.load("data/cifar10_split.npz")
mean = split["mean"].astype(np.float32)
std = split["std"].astype(np.float32)

baseline_correct = 0
repvgg_correct = 0
fused_correct = 0
matching_predictions = 0
max_logit_error = 0.0
total = 0

print(f"Evaluating {len(x_test)} test images...")

for start in range(0, len(x_test), BATCH_SIZE):
    end = min(start + BATCH_SIZE, len(x_test))

    x = x_test[start:end].astype(np.float32) / 255.0
    x = (x - mean) / std
    y = y_test[start:end]

    baseline_probs = baseline(x, training=False).numpy()
    repvgg_probs = repvgg(x, training=False).numpy()
    fused_probs = fused(x, training=False).numpy()

    baseline_pred = np.argmax(baseline_probs, axis=1)
    repvgg_pred = np.argmax(repvgg_probs, axis=1)
    fused_pred = np.argmax(fused_probs, axis=1)

    features = repvgg_features(x, training=False)
    repvgg_logits = (
        tf.linalg.matmul(features, classifier_kernel) + classifier_bias
    ).numpy()
    fused_logits = fused_logits_model(x, training=False).numpy()

    max_logit_error = max(
        max_logit_error,
        float(np.max(np.abs(repvgg_logits - fused_logits))),
    )

    baseline_correct += int(np.sum(baseline_pred == y))
    repvgg_correct += int(np.sum(repvgg_pred == y))
    fused_correct += int(np.sum(fused_pred == y))
    matching_predictions += int(np.sum(repvgg_pred == fused_pred))
    total += len(y)

baseline_accuracy = baseline_correct / total
repvgg_accuracy = repvgg_correct / total
fused_accuracy = fused_correct / total
agreement = matching_predictions / total
difference_pp = (repvgg_accuracy - baseline_accuracy) * 100

results = {
    "dataset": "CIFAR-10 official test set",
    "number_of_images": total,
    "baseline_accuracy": baseline_accuracy,
    "repvgg_accuracy": repvgg_accuracy,
    "fused_accuracy": fused_accuracy,
    "repvgg_minus_baseline_percentage_points": difference_pp,
    "matching_predictions": matching_predictions,
    "prediction_agreement": agreement,
    "max_absolute_logit_error": max_logit_error,
}

output_path = output_dir / "test_results.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("\nTest evaluation completed.")
print(f"Test images: {total}")
print(f"Baseline test accuracy: {baseline_accuracy:.4%}")
print(f"RepVGG test accuracy: {repvgg_accuracy:.4%}")
print(f"Fused RepVGG test accuracy: {fused_accuracy:.4%}")
print(f"RepVGG minus baseline: {difference_pp:+.2f} percentage points")
print(f"Prediction agreement: {matching_predictions}/{total} = {agreement:.4%}")
print(f"Maximum absolute logit error: {max_logit_error:.8f}")
print(f"Results saved: {output_path}")
