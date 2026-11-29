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


def load_data():
    df = pd.read_csv('../dataset/annotations.csv')
    df = df.dropna()  # Delete frames with no detections

    X = np.array([ast.literal_eval(bbox_str)[0] for bbox_str in df['bbox']], dtype='float32')
    y = np.isfinite(df['distance']).values.astype('float32')
    return X, y


def split(X, y, val_fraction=0.3):
    # split each class separately so both sets have some out-of-lane cars
    rng = np.random.default_rng(SEED)
    train_idx, val_idx = [], []
    for label in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == label))
        n_val = int(round(val_fraction * len(idx)))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    train_idx, val_idx = rng.permutation(train_idx), rng.permutation(val_idx)
    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]


def build_model(X_train):
    # Input: bounding box [xmin, ymin, xmax, ymax], output: probability that the car is in our lane.
    # Normalization is inside the model so the .h5 works on its own in the simulator.
    inputs = keras.Input(shape=(4,))
    x = layers.Normalization(mean=X_train.mean(axis=0).tolist(),
                             variance=np.maximum(X_train.var(axis=0), 1e-6).tolist())(inputs)
    x = layers.Dense(64, activation='relu', kernel_initializer='he_normal')(x)
    x = layers.Dense(64, activation='relu', kernel_initializer='he_normal')(x)
    x = layers.Dense(32, activation='relu', kernel_initializer='he_normal')(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    return keras.Model(inputs, outputs)


def confusion(y_true, p):
    pred = p.ravel() > 0.5
    true = y_true.ravel() > 0.5
    return {
        'accuracy': float((pred == true).mean()),
        'in_lane_called_out_of_lane': int((~pred & true).sum()),
        'out_of_lane_called_in_lane': int((pred & ~true).sum()),
    }


def save_plot(history, log_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key in zip(axes, ['loss', 'accuracy']):
        ax.plot(history.history[key], color='#257de0', label='train')
        ax.plot(history.history[f'val_{key}'], color='#f47230', label='validation')
        ax.set_xlabel('epoch')
        ax.set_title(f'In-lane model {key}')
        ax.legend()
    axes[0].set_yscale('log')
    fig.tight_layout()
    fig.savefig(os.path.join(log_dir, f'{MODEL_NAME}_training.png'), dpi=130)
    plt.close(fig)


def main():
    keras.utils.set_random_seed(SEED)

    # ----------- import data ----------- #
    X, y = load_data()
    X_train, X_val, y_train, y_val = split(X, y)
    print(f'train: {len(X_train)} ({int(y_train.sum())} in lane), '
          f'validation: {len(X_val)} ({int(y_val.sum())} in lane)')

    # there are way fewer out-of-lane samples, so give them a bit more weight
    n_pos, n_neg = float(y_train.sum()), float(len(y_train) - y_train.sum())
    class_weight = {0: float(np.sqrt(n_pos / n_neg)), 1: 1.0}

    # ----------- create model ----------- #
    model = build_model(X_train)
    opt = keras.optimizers.Adam(learning_rate=0.003)
    model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])
    model.summary()

    # ----------- define callbacks ----------- #
    log_dir = os.path.join('training_logs', MODEL_NAME)
    os.makedirs(log_dir, exist_ok=True)
    early_stopping = EarlyStopping(monitor='val_loss', patience=80, mode='min',
                                   restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=25,
                                  min_delta=1e-4, min_lr=1e-5, mode='min')
    # val_loss instead of val_accuracy, accuracy gets stuck around 99%
    checkpoint = ModelCheckpoint(filepath=f'{MODEL_NAME}.h5', monitor='val_loss',
                                 save_best_only=True, mode='min')

    # ----------- start training ----------- #
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val), epochs=1000, batch_size=64,
        class_weight=class_weight,
        callbacks=[early_stopping, reduce_lr, checkpoint], verbose=2)

    # ----------- check the saved model ----------- #
    saved = keras.models.load_model(f'{MODEL_NAME}.h5')
    sample = np.array([[297, 300, 310, 313]])  # same format the simulator uses
    print('test bbox', sample.tolist(), '-> p(in lane) =', float(saved(sample)[0, 0].numpy()))

    metrics = {'train': confusion(y_train, saved.predict(X_train, verbose=0)),
               'validation': confusion(y_val, saved.predict(X_val, verbose=0))}
    print(json.dumps(metrics, indent=2))
    with open(os.path.join(log_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    save_plot(history, log_dir)


if __name__ == '__main__':
    main()
