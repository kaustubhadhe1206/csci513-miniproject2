"""Train the in-lane classifier.

Input : one YOLO bounding box [xmin, ymin, xmax, ymax] in pixels of the 600x600 image,
        given to the model as a (1, 4) array.
Output: probability that the detected car is in the ego lane (> 0.5 means in-lane).

Run from inside `mp2_distance_predictor/`:

    python3 train_in_lane_model.py             # writes in_lane_model.h5

Design notes
------------
* Whether a car is in the ego lane depends on its lateral offset relative to its apparent
  size: an in-lane car's box centre stays close to the image centre column, and the allowed
  offset in pixels shrinks as the car gets further away (smaller box). A small ReLU MLP on
  the standardised box coordinates learns this boundary.
* The classes are imbalanced (~13:1 in-lane vs out-of-lane), so the loss is class-weighted
  (square-root weighting).
  Both mistakes matter in closed loop: a missed in-lane car looks like an empty road (unsafe),
  and a false in-lane call on a car in the next lane keeps the controller in FOLLOWING mode
  when the true distance is `inf` (breaks `notFollowWhenFarAway`).
* Preprocessing is a `Normalization(mean=..., variance=...)` layer inside the model, so the
  saved .h5 is self-contained and loads with a plain `keras.models.load_model`.
* The loss is spelled out in full (`'binary_crossentropy'`), see the README.
"""

import ast
import json
import os

import numpy as np
import pandas as pd

import keras
from keras import layers
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

SEED = 42
MODEL_NAME = "in_lane_model"
HIDDEN_UNITS = (64, 64, 32)
VAL_FRACTION = 0.3


def load_data(path="../dataset/annotations.csv"):
    df = pd.read_csv(path)
    df = df.dropna()  # Delete frames with no detections

    X = np.array([ast.literal_eval(bbox_str)[0] for bbox_str in df["bbox"]], dtype="float32")
    y = np.isfinite(df["distance"]).values.astype("float32")
    return X, y


def stratified_split(X, y, val_fraction, seed):
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for label in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == label))
        n_val = int(round(val_fraction * len(idx)))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    train_idx, val_idx = rng.permutation(train_idx), rng.permutation(val_idx)
    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]


def build_model(X_train):
    # This model takes in a bounding box of a car [[xmin, ymin, xmax, ymax]] and returns the
    # probability of the car being in ego lane.
    inputs = keras.Input(shape=(4,), name="bbox")
    x = layers.Normalization(
        mean=X_train.mean(axis=0).tolist(),
        variance=np.maximum(X_train.var(axis=0), 1e-6).tolist(),
        name="bbox_normalization",
    )(inputs)

    # Define your model architecture here
    for i, units in enumerate(HIDDEN_UNITS):
        x = layers.Dense(units, activation="relu", kernel_initializer="he_normal",
                         name=f"hidden_{i}")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="p_in_lane")(x)
    return keras.Model(inputs, outputs, name=MODEL_NAME)


def confusion(y_true, p, threshold=0.5):
    pred = p.ravel() > threshold
    true = y_true.ravel() > 0.5
    return {
        "accuracy": float((pred == true).mean()),
        "in_lane_called_out_of_lane": int((~pred & true).sum()),
        "out_of_lane_called_in_lane": int((pred & ~true).sum()),
        "n_in_lane": int(true.sum()),
        "n_out_of_lane": int((~true).sum()),
    }


def save_plots(history, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    blue, orange, ink = "#257de0", "#f47230", "#191919"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, label in [(axes[0], "loss", "binary cross-entropy"),
                           (axes[1], "accuracy", "accuracy")]:
        ax.plot(history.history[key], color=blue, lw=2, label="train")
        ax.plot(history.history[f"val_{key}"], color=orange, lw=2, label="validation")
        ax.set_xlabel("epoch")
        ax.set_ylabel(label)
        ax.set_title(f"In-lane model: {label}", color=ink, loc="left")
        ax.legend(frameon=False)
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{MODEL_NAME}_training.png"), dpi=130)
    plt.close(fig)


def main():
    keras.utils.set_random_seed(SEED)

    # ----------- import data and scaling ----------- #
    X, y = load_data()
    X_train, X_val, y_train, y_val = stratified_split(X, y, VAL_FRACTION, SEED)
    print(f"train samples: {len(X_train)} ({int(y_train.sum())} in-lane), "
          f"validation samples: {len(X_val)} ({int(y_val.sum())} in-lane)")

    # Square-root class weights: up-weight the rare out-of-lane class, but less than full
    # balancing, which over-corrects and starts calling real in-lane cars "out of lane".
    n_pos, n_neg = float(y_train.sum()), float(len(y_train) - y_train.sum())
    class_weight = {0: float(np.sqrt(n_pos / n_neg)), 1: 1.0}

    # ----------- create model ----------- #
    model = build_model(X_train)
    opt = keras.optimizers.Adam(learning_rate=0.003)
    model.compile(loss="binary_crossentropy", optimizer=opt, metrics=["accuracy"])
    model.summary()

    # ----------- define callbacks ----------- #
    log_dir = os.path.join("training_logs", MODEL_NAME)
    os.makedirs(log_dir, exist_ok=True)
    early_stopping = EarlyStopping(monitor="val_loss", patience=80, mode="min",
                                   restore_best_weights=True, verbose=0)
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=25,
                                  min_delta=1e-4, min_lr=1e-5, mode="min", verbose=0)
    # val_loss rather than val_accuracy: accuracy saturates near 99% and stops discriminating
    # between models, while the loss still rewards confident, well-separated predictions.
    checkpoint = ModelCheckpoint(filepath=f"{MODEL_NAME}.h5", monitor="val_loss",
                                 save_best_only=True, mode="min")

    # ----------- start training ----------- #
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val), epochs=1000, batch_size=64,
        class_weight=class_weight,
        callbacks=[early_stopping, reduce_lr, checkpoint], verbose=2)

    # ----------- verify the saved file the simulator will load ----------- #
    saved = keras.models.load_model(f"{MODEL_NAME}.h5")
    sample = np.array([[297, 300, 310, 313]])  # int64, exactly like the simulator passes it
    print("load check: bbox", sample.tolist(), "-> p(in lane) =",
          float(saved(sample)[0, 0].numpy()))

    metrics = {
        "train": confusion(y_train, saved.predict(X_train, verbose=0)),
        "validation": confusion(y_val, saved.predict(X_val, verbose=0)),
    }
    print(json.dumps(metrics, indent=2))
    with open(os.path.join(log_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    save_plots(history, log_dir)
    print(f"saved {MODEL_NAME}.h5 and training report in {log_dir}/")


if __name__ == "__main__":
    main()
