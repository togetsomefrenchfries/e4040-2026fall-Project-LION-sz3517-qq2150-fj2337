# Date (first repository commit): 2026-12-20T19:18:16-05:00 | JinFangZhuo | 2fd94de
# Written by (per team responsibility table): Fangzhuo Jin <fj2337@columbia.edu>
# Contribution: Seed-123 test evaluation of the plain and multi-branch classifiers.
# Team LION | Original project share: 33.3%. Planned follow-up (see README):
# W1 (2026-12-21 to 2026-12-27): FJ1 Fangzhuo Jin.
# W2 (2026-12-28 to 2027-01-03): FJ4 Fangzhuo Jin.
# Provenance: existing team Keras code. AI assistance added attribution comments.
# Individual authorship and originality declarations require the contributor's confirmation.

import json
from pathlib import Path

import numpy as np
from tensorflow import keras

BATCH_SIZE = 128

model_paths = {
    "baseline_seed123": Path("results/baseline_seed123/best_model.keras"),
    "repvgg_seed123": Path("results/repvgg_seed123/best_model.keras"),
}

output_dir = Path("results/final_evaluation")
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "test_results_seed123.json"

# Load the official CIFAR-10 test set.
(_, _), (x_test, y_test) = keras.datasets.cifar10.load_data()
y_test = y_test.reshape(-1)

# Use statistics computed from the original training split.
split = np.load("data/cifar10_split.npz")
mean = split["mean"].astype(np.float32)
std = split["std"].astype(np.float32)

results = {
    "seed": 123,
    "dataset": "CIFAR-10 official test set",
    "number_of_images": int(len(x_test)),
    "models": {},
}

for model_name, model_path in model_paths.items():
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"\nEvaluating {model_name}...")
    model = keras.models.load_model(model_path, compile=False)

    correct = 0

    for start in range(0, len(x_test), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(x_test))

        x = x_test[start:end].astype(np.float32) / 255.0
        x = (x - mean) / std
        y = y_test[start:end]

        probabilities = model(x, training=False).numpy()
        predictions = np.argmax(probabilities, axis=1)
        correct += int(np.sum(predictions == y))

    accuracy = correct / len(x_test)
    results["models"][model_name] = {
        "correct": correct,
        "test_accuracy": accuracy,
    }

    print(f"Correct: {correct}/{len(x_test)}")
    print(f"Test accuracy: {accuracy:.4%}")

baseline_acc = results["models"]["baseline_seed123"]["test_accuracy"]
repvgg_acc = results["models"]["repvgg_seed123"]["test_accuracy"]

difference = (repvgg_acc - baseline_acc) * 100
results["repvgg_minus_baseline_percentage_points"] = difference

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=2)

print("\nEvaluation completed.")
print(f"RepVGG minus baseline: {difference:+.2f} percentage points")
print(f"Results saved: {output_path}")
