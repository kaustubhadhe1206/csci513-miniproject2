"""Train the distance regression model.

Input : one YOLO bounding box [xmin, ymin, xmax, ymax] in pixels of the 600x600 image,
        given to the model as a (1, 4) array.
Output: the (center-to-center) distance to the lead car in meters.

Run from inside `mp2_distance_predictor/`:

    python3 train_distance_model.py            # writes distance_model.h5

Design notes
------------
* All preprocessing lives inside the saved model, using only built-in Keras layers so that a
  plain `keras.models.load_model` works in the grading environment:
    - `Normalization(mean=..., variance=...)` standardises the raw pixel coordinates. The
      statistics are passed to the constructor (instead of `adapt()`) so they are stored in
      the layer config of the .h5 file.
    - `Rescaling(scale=std, offset=mean)` maps the network output back to meters, so the
      hidden layers work on a well-conditioned, unit-variance target.
* Distance is roughly inversely proportional to the height of the box below the horizon
  (`ymax - 300`), which is a smooth non-linear function, so a small ReLU MLP fits it well.
* The loss is spelled out in full (`'mean_squared_error'`), see the README.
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
MODEL_NAME = "distance_model"
HIDDEN_UNITS = (128, 128, 64)
VAL_FRACTION = 0.3
# Error is reported per distance band; 40 m is the FOLLOWING/CRUISING boundary in the specs.
DISTANCE_BANDS = [(0, 15), (15, 30), (30, 45), (45, 90)]


def load_data(path="../dataset/annotations.csv"):
    df = pd.read_csv(path)
    df = df.dropna()  # Delete frames with no detections
    df = df[np.isfinite(df["distance"])]  # Delete out-of-lane cars
    df = df[df["distance"] > 1.0]  # Delete the collision frame (distance 0), not a real sample

    X = np.array([ast.literal_eval(bbox_str)[0] for bbox_str in df["bbox"]], dtype="float32")
    y = df[["distance"]].values.astype("float32")
    return X, y


def train_val_split(X, y, val_fraction, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_val = int(round(val_fraction * len(X)))
    val, train = idx[:n_val], idx[n_val:]
    return X[train], X[val], y[train], y[val]


def build_model(X_train, y_train):
    # This model takes in a bounding box of a car [[xmin, ymin, xmax, ymax]] and returns the
    # distance to the car.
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
    x = layers.Dense(1, name="distance_standardized")(x)
    outputs = layers.Rescaling(
        scale=float(y_train.std()), offset=float(y_train.mean()), name="distance_meters"
    )(x)
    return keras.Model(inputs, outputs, name=MODEL_NAME)


def report(y_true, y_pred):
    err = (y_pred - y_true).ravel()
    y_true = y_true.ravel()
    metrics = {
        "n": int(len(err)),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "p95_abs_err": float(np.percentile(np.abs(err), 95)),
        "bands": {},
    }
    for lo, hi in DISTANCE_BANDS:
        sel = (y_true >= lo) & (y_true < hi)
        if sel.any():
            metrics["bands"][f"{lo}-{hi}m"] = {
                "n": int(sel.sum()),
                "mae": float(np.abs(err[sel]).mean()),
                "bias": float(err[sel].mean()),
            }
    return metrics


def save_plots(history, y_val, pred_val, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    blue, orange, ink, muted = "#257de0", "#f47230", "#191919", "#666666"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.plot(history.history["loss"], color=blue, lw=2, label="train")
    ax.plot(history.history["val_loss"], color=orange, lw=2, label="validation")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE (m²)")
    ax.set_title("Distance model: loss", color=ink, loc="left")
    ax.legend(frameon=False)

    ax = axes[1]
    lim = [0, max(float(y_val.max()), float(pred_val.max())) + 2]
    ax.plot(lim, lim, color=muted, lw=1, ls="--", label="perfect")
    ax.scatter(y_val, pred_val, s=10, color=blue, alpha=0.5, edgecolors="none",
               label="validation sample")
    ax.axvline(40, color=muted, lw=1, ls=":")
    ax.text(40.5, lim[1] * 0.04, "40 m mode boundary", color=muted, fontsize=8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("true distance (m)")
    ax.set_ylabel("predicted distance (m)")
    ax.set_title("Distance model: validation", color=ink, loc="left")
    ax.legend(frameon=False, loc="upper left")

    for ax in axes:
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{MODEL_NAME}_training.png"), dpi=130)
    plt.close(fig)


def main():
    keras.utils.set_random_seed(SEED)

    # ----------- import data and scaling ----------- #
    X, y = load_data()
    X_train, X_val, y_train, y_val = train_val_split(X, y, VAL_FRACTION, SEED)
    print(f"train samples: {len(X_train)}, validation samples: {len(X_val)}")

    # ----------- create model ----------- #
    model = build_model(X_train, y_train)
    opt = keras.optimizers.Adam(learning_rate=0.003)
    model.compile(loss="mean_squared_error", optimizer=opt)
    model.summary()

    # ----------- define callbacks ----------- #
    log_dir = os.path.join("training_logs", MODEL_NAME)
    os.makedirs(log_dir, exist_ok=True)
    early_stopping = EarlyStopping(monitor="val_loss", patience=80, mode="min",
                                   restore_best_weights=True, verbose=0)
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=25,
                                  min_delta=1e-4, min_lr=1e-5, mode="min", verbose=0)
    checkpoint = ModelCheckpoint(filepath=f"{MODEL_NAME}.h5", monitor="val_loss",
                                 save_best_only=True, mode="min")

    # ----------- start training ----------- #
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val), epochs=1000, batch_size=64,
        callbacks=[early_stopping, reduce_lr, checkpoint], verbose=2)

    # ----------- verify the saved file the simulator will load ----------- #
    saved = keras.models.load_model(f"{MODEL_NAME}.h5")
    sample = np.array([[297, 300, 310, 313]])  # int64, exactly like the simulator passes it
    print("load check: bbox", sample.tolist(), "->",
          float(saved(sample)[0, 0].numpy()), "m")

    pred_val = saved.predict(X_val, verbose=0)
    metrics = report(y_val, pred_val)
    print(json.dumps(metrics, indent=2))
    with open(os.path.join(log_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    save_plots(history, y_val, pred_val, log_dir)
    print(f"saved {MODEL_NAME}.h5 and training report in {log_dir}/")


if __name__ == "__main__":
    main()
