from pathlib import Path

import tensorflow as tf
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"
OUTPUT = PROJECT / "results" / "run4"


def augment_wafer(image, label):
    quarter_turns = tf.random.uniform(
        shape=(), minval=0, maxval=4, dtype=tf.int32
    )
    image = tf.image.rot90(image, k=quarter_turns)
    image = tf.image.random_flip_left_right(image)
    return image, label
def main():
    keras.utils.set_random_seed(42)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    with np.load(DATA / "wafer_split_v1.npz") as split:
        train_idx = split["train_idx"]
        val_idx = split["val_idx"]
        patterns = split["class_patterns"]

        y_train = patterns[split["y_train"]].astype(np.float32)
        y_val = patterns[split["y_val"]].astype(np.float32)

    print("Training labels:", y_train.shape)
    print("Validation labels:", y_val.shape)

    with np.load(DATA / "MixedWM38.npz") as data:
        maps = data["arr_0"].astype(np.uint8)

    # Each wafer has shape (52, 52, 1): one channel of raw pixel values.
    X_train = maps[train_idx, ..., np.newaxis]
    X_val = maps[val_idx, ..., np.newaxis]
    del maps

    print(f"Training: {X_train.shape} | Validation: {X_val.shape}")
    print("Training label shape:", y_train.shape)

    inputs = keras.Input(shape=(52, 52, 1), dtype="uint8", name="wafer_map")

    pixel_ids = keras.ops.squeeze(inputs, axis=-1)
    channels = keras.ops.one_hot(pixel_ids, num_classes=3, dtype="float32")

    x = layers.Conv2D(16, 3, padding="same", activation="relu")(channels)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(8, activation="sigmoid", name="defect_scores")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="wafer_multilabel_cnn")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0003),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="bit_accuracy", threshold=0.5)],
    )
    model.summary()

    print("Image shape reaching the first CNN layer:", channels.shape)
    assert tuple(channels.shape[1:]) == (52, 52, 3)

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

    train_data = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_data = train_data.shuffle(
        buffer_size=len(y_train),
        seed=42,
        reshuffle_each_iteration=True,
    )
    train_data = train_data.map(augment_wafer)
    train_data = train_data.batch(64).prefetch(tf.data.AUTOTUNE)

    model.fit(
        train_data,
        validation_data=(X_val, y_val),
        epochs=20,
        callbacks=callbacks,
    )

    run3 = keras.models.load_model(
        PROJECT / "results" / "run3" / "best_model.keras", compile=False
    )
    run4 = keras.models.load_model(OUTPUT / "best_model.keras", compile=False)

    # Run 3 picks a combination. Decode it into eight flags.
    run3_scores = run3.predict(X_val, batch_size=64, verbose=0)
    run3_flags = patterns[run3_scores.argmax(axis=1)].astype(bool)

    # Run 4 predicts the eight flags directly.
    run4_scores = run4.predict(X_val, batch_size=64, verbose=0)
    run4_flags = run4_scores >= 0.5

    true_flags = y_val.astype(bool)
    defect_counts = true_flags.sum(axis=1)

    run3_exact = (run3_flags == true_flags).all(axis=1)
    run4_exact = (run4_flags == true_flags).all(axis=1)

    print("\nValidation exact-match accuracy")
    print(f"{'Wafer group':<18} {'Count':>6} {'Run 3':>9} {'Run 4':>9}")

    groups = [("All wafers", np.ones(len(y_val), dtype=bool))]
    groups += [(f"{n} defect types", defect_counts == n) for n in range(5)]

    for name, mask in groups:
        if mask.any():
            print(
                f"{name:<18} {mask.sum():>6} "
                f"{run3_exact[mask].mean():>9.2%} "
                f"{run4_exact[mask].mean():>9.2%}"
            )


if __name__ == "__main__":
    main()