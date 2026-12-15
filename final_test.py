"""Evaluate the two saved wafer classifiers on the original held-out test maps."""
import csv
from pathlib import Path

import numpy as np
from tensorflow import keras

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"
RESULTS = PROJECT / "results"

with np.load(DATA / "wafer_split_v1.npz") as split:
    indices = split["test_idx"].ravel()
    patterns = split["class_patterns"].astype(bool)
    truth = patterns[split["y_test"].ravel()]
    for key in ("train_idx", "val_idx"):
        if np.intersect1d(indices, split[key]).size:
            raise ValueError(f"Test indices overlap with {key}.")

with np.load(DATA / "MixedWM38.npz") as data:
    if not np.array_equal(truth, data["arr_1"][indices]):
        raise ValueError("Saved test labels do not match the original wafer labels.")
    images = data["arr_0"][indices].astype(np.uint8)[..., None]

run3 = keras.models.load_model(RESULTS / "run3/best_model.keras", compile=False)
run4 = keras.models.load_model(RESULTS / "run4/best_model.keras", compile=False)
pred3 = patterns[run3.predict(images, batch_size=64, verbose=0).argmax(axis=1)]
pred4 = run4.predict(images, batch_size=64, verbose=0) >= 0.5

exact3 = np.all(pred3 == truth, axis=1)
exact4 = np.all(pred4 == truth, axis=1)
counts = truth.sum(axis=1)
groups = [("All wafers", np.ones(len(truth), dtype=bool))]
groups.extend((f"{n} defect types", counts == n) for n in range(5))

output = RESULTS / "final_test_exact_match.csv"
with output.open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["group", "wafers", "run3_correct", "run4_correct",
                     "run3_accuracy_pct", "run4_accuracy_pct", "run4_minus_run3_pp"])
    print(f"{'Group':<16} {'Wafers':>6} {'Run 3':>9} {'Run 4':>9} {'Gap (pp)':>10}")
    for name, mask in groups:
        total = int(mask.sum())
        if total == 0:
            continue
        correct3 = int(exact3[mask].sum())
        correct4 = int(exact4[mask].sum())
        pct3 = 100 * correct3 / total
        pct4 = 100 * correct4 / total
        gap = pct4 - pct3
        writer.writerow([name, total, correct3, correct4, round(pct3, 4),
                         round(pct4, 4), round(gap, 4)])
        print(f"{name:<16} {total:6d} {pct3:8.2f}% {pct4:8.2f}% {gap:+10.2f}")

print(f"Saved {output}")
