import csv
from pathlib import Path

import numpy as np
from tensorflow import keras


PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"
RESULTS = PROJECT / "results"

with np.load(DATA / "wafer_split_v1.npz") as split:
    val_idx = split["val_idx"]
    y_val = split["y_val"].ravel()

with np.load(DATA / "MixedWM38.npz") as data:
    images = data["arr_0"][val_idx].astype(np.uint8)[..., np.newaxis]

print(f"Validation wafers: {len(images)}")
rows = []

for run in ["run2", "run3"]:
    model = keras.models.load_model(RESULTS / run / "best_model.keras", compile=False)
    print(f"\n{run.upper()}")
    print("Angle   Accuracy   Drop from 0°   Predictions changed")

    for turns in range(4):
        angle = turns * 90

        # Rotate height and width. Each wafer keeps its original label.
        rotated = np.ascontiguousarray(np.rot90(images, k=turns, axes=(1, 2)))
        scores = model.predict(rotated, batch_size=64, verbose=0)
        predictions = scores.argmax(axis=1)
        accuracy = np.mean(predictions == y_val)

        if turns == 0:
            original_predictions = predictions
            original_accuracy = accuracy

        drop_pp = 100 * (original_accuracy - accuracy)
        changed_pct = 100 * np.mean(predictions != original_predictions)

        print(f"{angle:>3}°   {accuracy:>7.2%}   {drop_pp:>+9.2f} pp   {changed_pct:>8.2f}%")

        rows.append({
            "model": run,
            "angle_degrees": angle,
            "accuracy_pct": round(100 * accuracy, 3),
            "drop_from_original_pp": round(drop_pp, 3),
            "predictions_changed_pct": round(changed_pct, 3),
        })

output = RESULTS / "rotation_check.csv"
with output.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved results to {output}")