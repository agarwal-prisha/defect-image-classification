from pathlib import Path

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"
OUTPUT = PROJECT / "results" / "run1_lr0003"


def main():
    keras.utils.set_random_seed(42)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Reuse the exact split you already created.
    with np.load(DATA / "wafer_split_v1.npz") as split:
        train_idx = split["train_idx"]
        val_idx = split["val_idx"]
        y_train = split["y_train"]
        y_val = split["y_val"]
        num_classes = len(split["class_patterns"])

    with np.load(DATA / "MixedWM38.npz") as data:
        maps = data["arr_0"].astype(np.uint8)

    # Each wafer has shape (52, 52, 1): one channel of raw pixel values.
    X_train = maps[train_idx, ..., np.newaxis]
    X_val = maps[val_idx, ..., np.newaxis]
    del maps

    print(f"Training: {X_train.shape} | Validation: {X_val.shape}")
    print(f"Classes: {num_classes}")

    model = keras.Sequential([
        keras.Input(shape=(52, 52, 1)),
        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ], name="wafer_raw_cnn")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0003),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(OUTPUT / "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
        ),
        keras.callbacks.CSVLogger(str(OUTPUT / "training_history.csv")),
    ]

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=64,
        callbacks=callbacks,
    )


if __name__ == "__main__":
    main()