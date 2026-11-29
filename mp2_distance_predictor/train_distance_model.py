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


def load_data():
    df = pd.read_csv('../dataset/annotations.csv')
    df = df.dropna()  # Delete frames with no detections
    df = df[np.isfinite(df['distance'])]  # Delete out-of-lane cars
    df = df[df['distance'] > 1.0]  # one frame has distance 0 (collision), skip it

    X = np.array([ast.literal_eval(bbox_str)[0] for bbox_str in df['bbox']], dtype='float32')
    y = df[['distance']].values.astype('float32')
    return X, y


def split(X, y, val_fraction=0.3):
    idx = np.random.default_rng(SEED).permutation(len(X))
    n_val = int(round(val_fraction * len(X)))
    val, train = idx[:n_val], idx[n_val:]
    return X[train], X[val], y[train], y[val]


def build_model(X_train, y_train):
    # Input: bounding box [xmin, ymin, xmax, ymax], output: distance in meters.
    # Normalization/Rescaling are inside the model so the .h5 works on its own in the simulator.
    inputs = keras.Input(shape=(4,))
    x = layers.Normalization(mean=X_train.mean(axis=0).tolist(),
                             variance=np.maximum(X_train.var(axis=0), 1e-6).tolist())(inputs)
    x = layers.Dense(128, activation='relu', kernel_initializer='he_normal')(x)
    x = layers.Dense(128, activation='relu', kernel_initializer='he_normal')(x)
    x = layers.Dense(64, activation='relu', kernel_initializer='he_normal')(x)
    x = layers.Dense(1)(x)
    # network predicts a normalized distance, scale it back to meters
    outputs = layers.Rescaling(scale=float(y_train.std()), offset=float(y_train.mean()))(x)
    return keras.Model(inputs, outputs)


def save_plot(history, y_val, pred_val, log_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(history.history['loss'], color='#257de0', label='train')
    ax1.plot(history.history['val_loss'], color='#f47230', label='validation')
    ax1.set_yscale('log')
    ax1.set_xlabel('epoch')
    ax1.set_ylabel('MSE')
    ax1.set_title('Distance model loss')
    ax1.legend()

    lim = [0, max(float(y_val.max()), float(pred_val.max())) + 2]
    ax2.plot(lim, lim, '--', color='gray')
    ax2.scatter(y_val, pred_val, s=10, alpha=0.5, color='#257de0')
    ax2.axvline(40, color='gray', ls=':')
    ax2.set_xlabel('true distance (m)')
    ax2.set_ylabel('predicted distance (m)')
    ax2.set_title('Validation predictions')
    fig.tight_layout()
    fig.savefig(os.path.join(log_dir, f'{MODEL_NAME}_training.png'), dpi=130)
    plt.close(fig)


def main():
    keras.utils.set_random_seed(SEED)

    # ----------- import data ----------- #
    X, y = load_data()
    X_train, X_val, y_train, y_val = split(X, y)
    print(f'train: {len(X_train)}, validation: {len(X_val)}')

    # ----------- create model ----------- #
    model = build_model(X_train, y_train)
    opt = keras.optimizers.Adam(learning_rate=0.003)
    model.compile(loss='mean_squared_error', optimizer=opt)  # don't use 'mse', see README
    model.summary()

    # ----------- define callbacks ----------- #
    log_dir = os.path.join('training_logs', MODEL_NAME)
    os.makedirs(log_dir, exist_ok=True)
    early_stopping = EarlyStopping(monitor='val_loss', patience=80, mode='min',
                                   restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=25,
                                  min_delta=1e-4, min_lr=1e-5, mode='min')
    checkpoint = ModelCheckpoint(filepath=f'{MODEL_NAME}.h5', monitor='val_loss',
                                 save_best_only=True, mode='min')

    # ----------- start training ----------- #
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val), epochs=1000, batch_size=64,
        callbacks=[early_stopping, reduce_lr, checkpoint], verbose=2)

    # ----------- check the saved model ----------- #
    saved = keras.models.load_model(f'{MODEL_NAME}.h5')
    sample = np.array([[297, 300, 310, 313]])  # same format the simulator uses
    print('test bbox', sample.tolist(), '->', float(saved(sample)[0, 0].numpy()), 'm')

    pred_val = saved.predict(X_val, verbose=0)
    err = (pred_val - y_val).ravel()
    metrics = {'mae': float(np.abs(err).mean()), 'rmse': float(np.sqrt((err ** 2).mean()))}
    # error at different distances
    for lo, hi in [(0, 15), (15, 30), (30, 45), (45, 90)]:
        sel = (y_val.ravel() >= lo) & (y_val.ravel() < hi)
        if sel.any():
            metrics[f'{lo}-{hi}m'] = {'n': int(sel.sum()), 'mae': float(np.abs(err[sel]).mean()),
                                      'bias': float(err[sel].mean())}
    print(json.dumps(metrics, indent=2))
    with open(os.path.join(log_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    save_plot(history, y_val, pred_val, log_dir)


if __name__ == '__main__':
    main()
