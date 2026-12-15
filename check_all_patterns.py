import csv
from pathlib import Path

import numpy as np
from tensorflow import keras


PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"
RESULTS = PROJECT / "results"

# Same order as the eight label columns in your project.
PATTERNS = (
    "Center", "Donut", "Edge-Loc", "Edge-Ring",
    "Loc", "Near-Full", "Scratch", "Random",
)


def ratio(numerator, denominator):
    if denominator == 0:
        return None
    return numerator / denominator


def percentage(value):
    return "N/A" if value is None else f"{value:.2%}"


def evaluate(method, actual, predicted):
    rows = []

    for column, pattern in enumerate(PATTERNS):
        truth = actual[:, column]
        flagged = predicted[:, column]

        tp = int(np.count_nonzero(truth & flagged))     # Correctly flagged
        fp = int(np.count_nonzero(~truth & flagged))    # False alarms
        fn = int(np.count_nonzero(truth & ~flagged))    # Missed cases

        rows.append({
            "method": method,
            "pattern": pattern,
            "actual": tp + fn,
            "flagged": tp + fp,
            "correct": tp,
            "false_alarms": fp,
            "missed": fn,
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
        })

    return rows


def print_table(method, rows):
    print(f"\n{method}")
    print(f"{'Pattern':<12} {'Actual':>6} {'Flagged':>7} {'Correct':>7} "
          f"{'False alarms':>12} {'Missed':>6} {'Precision':>10} "
          f"{'Recall':>9} {'F1':>9}")

    for row in rows:
        print(f"{row['pattern']:<12} {row['actual']:>6} {row['flagged']:>7} "
              f"{row['correct']:>7} {row['false_alarms']:>12} {row['missed']:>6} "
              f"{percentage(row['precision']):>10} "
              f"{percentage(row['recall']):>9} {percentage(row['f1']):>9}")


def main():
    with np.load(DATA / "wafer_split_v1.npz", allow_pickle=False) as split:
        test_idx = split["test_idx"].ravel()
        class_patterns = split["class_patterns"].astype(bool)
        saved_labels = class_patterns[split["y_test"].ravel()]

    with np.load(DATA / "MixedWM38.npz", allow_pickle=False) as data:
        maps = data["arr_0"][test_idx].astype(np.uint8)
        actual = data["arr_1"][test_idx].astype(bool)

    if actual.shape != (len(test_idx), len(PATTERNS)):
        raise ValueError(f"Unexpected test label shape: {actual.shape}")
    if not np.array_equal(actual, saved_labels):
        raise ValueError("Saved test labels do not match the original wafer labels.")

    images = maps.reshape(len(test_idx), 52, 52, 1)

    # Run 3 chooses a combination. Translate it into eight yes/no flags.
    run3 = keras.models.load_model(
        RESULTS / "run3" / "best_model.keras", compile=False
    )
    scores3 = run3.predict(images, batch_size=64, verbose=0)
    flags3 = class_patterns[scores3.argmax(axis=1)]

    # Run 4 gives one score per pattern. Keep the original threshold.
    run4 = keras.models.load_model(
        RESULTS / "run4" / "best_model.keras", compile=False
    )
    scores4 = run4.predict(images, batch_size=64, verbose=0)
    flags4 = scores4 >= 0.5

    methods = {
        "Run 3": flags3,
        "Run 4": flags4,
        "Batch search (either model)": flags3 | flags4,
    }

    print(f"Evaluated {len(test_idx):,} held-out test wafers.")
    all_rows = []
    for method, predicted in methods.items():
        rows = evaluate(method, actual, predicted)
        print_table(method, rows)
        all_rows.extend(rows)

    output = RESULTS / "test_per_pattern_metrics.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nSaved all 24 rows to {output}")


if __name__ == "__main__":
    main()