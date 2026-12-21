# Date (first repository commit): 2026-12-20T19:18:18-05:00 | JinFangZhuo | d58d3ba
# Written by (per team responsibility table): Fangzhuo Jin <fj2337@columbia.edu>
# Contribution: Test accuracy for the seed-123 branch ablations.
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

original_project = Path(".")
manual_run = Path(".")

model_paths = {
    "no_1x1": (
        original_project
        / "results"
        / "ablation_no_1x1_seed123"
        / "best_model.keras"
    ),
    "no_identity": (
        manual_run
        / "results"
        / "ablation_no_identity_seed123"
        / "best_model.keras"
    ),
}

# Save separately from all previous evaluations.
output_dir = manual_run / "results" / "ablation_evaluation"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "test_results_seed123.json"

# Load the official CIFAR-10 test set.
(_, _), (x_test, y_test) = keras.datasets.cifar10.load_data()
y_test = y_test.reshape(-1)

# Use the same training-set statistics as the original experiments.
split = np.load(original_project / "data" / "cifar10_split.npz")
mean = split["mean"].astype(np.float32)
std = split["std"].astype(np.float32)

results = {
    "dataset": "CIFAR-10 official test set",
    "analysis": "exploratory ablation",
    "training_seed": 123,
    "number_of_images": int(len(x_test)),
    "models": {},
}

for name, model_path in model_paths.items():
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"\nEvaluating {name}...")
    model = keras.models.load_model(model_path, compile=False)
    correct = 0

    for start in range(0, len(x_test), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(x_test))

        images = x_test[start:end].astype(np.float32) / 255.0
        images = (images - mean) / std
        labels = y_test[start:end]

        predictions = model(images, training=False).numpy()
        predicted_classes = np.argmax(predictions, axis=1)
        correct += int(np.sum(predicted_classes == labels))

    accuracy = correct / len(x_test)
    results["models"][name] = {
        "correct": correct,
        "test_accuracy": accuracy,
    }

    print(f"Correct: {correct}/{len(x_test)}")
    print(f"Test accuracy: {accuracy:.4%}")

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=2)

print("\nAblation evaluation completed.")
print(f"Results saved: {output_path}")
