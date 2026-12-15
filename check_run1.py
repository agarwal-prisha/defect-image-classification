from pathlib import Path

import numpy as np
from tensorflow import keras

project = Path(__file__).resolve().parent

with np.load(project / "data/wafer_split_v1.npz") as split:
    indices = split["val_idx"]
    targets = split["y_val"]
    patterns = split["class_patterns"]
    train_targets = split["y_train"]

with np.load(project / "data/MixedWM38.npz") as data:
    images = data["arr_0"][indices].astype(np.uint8)[..., None]
    original_labels = data["arr_1"][indices]

model = keras.models.load_model(project / "results/run1/best_model.keras")
probs = model.predict(images, batch_size=64, verbose=0)
predictions = probs.argmax(axis=1)
counts = np.bincount(predictions, minlength=len(patterns))
majority_class = np.bincount(train_targets).argmax()

print("Labels match original wafers:", np.array_equal(original_labels, patterns[targets]))
print("Unique pixel values:", np.unique(images))
print("Classes actually predicted:", np.count_nonzero(counts), "of", len(patterns))
print(f"Share assigned to most predicted class: {counts.max() / len(targets):.1%}")
print(f"Saved model validation accuracy: {(predictions == targets).mean():.2%}")
print(f"Always predicting the training majority class: {(targets == majority_class).mean():.2%}")


with np.load(project / "data/wafer_split_v1.npz") as split:
    train_idx = split["train_idx"]
    y_train = split["y_train"]

rng = np.random.default_rng(42)
positions = np.concatenate([
    rng.choice(np.flatnonzero(y_train == class_id), size=2, replace=False)
    for class_id in range(len(patterns))
])
rng.shuffle(positions)

tiny_idx = train_idx[positions]
y_tiny = y_train[positions]

with np.load(project / "data/MixedWM38.npz") as data:
    X_tiny = data["arr_0"][tiny_idx].astype("float32")[..., None]
    assert np.array_equal(data["arr_1"][tiny_idx], patterns[y_tiny])

# Same architecture as Run 1, starting with fresh weights.
keras.utils.set_random_seed(42)
probe = keras.models.clone_model(model)
probe.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

print("\nMemorization check:", X_tiny.shape, "| classes:", len(np.unique(y_tiny)))

for epoch in range(0, 101, 10):
    if epoch > 0:
        probe.fit(X_tiny, y_tiny, batch_size=16, epochs=10, verbose=0)

    probs = probe.predict(X_tiny, verbose=0)
    predicted = probs.argmax(axis=1)
    accuracy = (predicted == y_tiny).mean()
    print(
        f"Epoch {epoch:3d} | accuracy: {accuracy:6.1%} | "
        f"classes predicted: {np.unique(predicted).size}/38"
    )
    if accuracy == 1.0:
        break