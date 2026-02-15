from __future__ import annotations

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks


def make_sequences(df, feature_cols, label_col, seq_len: int):
    X_list, y_list, idx_list = [], [], []
    Xv = df[feature_cols].values.astype(np.float32)
    yv = df[label_col].values.astype(np.float32)

    for i in range(seq_len - 1, len(df)):
        X_list.append(Xv[i - seq_len + 1:i + 1])
        y_list.append(yv[i])
        idx_list.append(df.index[i])

    return np.stack(X_list), np.array(y_list), np.array(idx_list)


def build_lstm_binary_classifier(seq_len: int, n_features: int, lstm_units=32, dense_units=16, dropout=0.2):
    model = models.Sequential([
        layers.Input(shape=(seq_len, n_features)),
        layers.LSTM(lstm_units, dropout=dropout),
        layers.Dense(dense_units, activation="relu"),
        layers.Dropout(dropout),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model


def fit_lstm_classifier(
    X_tr, y_tr, X_va, y_va,
    lr=1e-3, epochs=100, batch_size=64, patience=10, verbose=1
):
    n_features = X_tr.shape[2]
    seq_len = X_tr.shape[1]

    model = build_lstm_binary_classifier(seq_len, n_features)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )

    es = callbacks.EarlyStopping(
        monitor="val_auc", mode="max",
        patience=patience, restore_best_weights=True
    )

    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_va, y_va),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=[es],
        verbose=verbose,
    )
    return model, history

def make_sequences_multi(df_, feature_cols, label_col, seq_len: int):
    """
    Build sequences per ticker and stack them.
    df_ must be MultiIndex with levels ['Ticker','Date'].
    Returns:
      X: (n_samples, seq_len, n_features)
      y: (n_samples,)
      idx: MultiIndex aligned to last row of each sequence
    """
    import numpy as np
    import pandas as pd

    X_list, y_list, idx_list = [], [], []
    for t, g in df_.groupby(level="Ticker"):
        g = g.sort_index(level="Date")
        Xv = g[feature_cols].values.astype(np.float32)
        yv = g[label_col].values.astype(np.float32)

        for i in range(seq_len - 1, len(g)):
            X_list.append(Xv[i - seq_len + 1:i + 1])
            y_list.append(yv[i])
            idx_list.append(g.index[i])  # (Ticker, Date)

    idx = pd.MultiIndex.from_tuples(idx_list, names=df_.index.names)
    return np.stack(X_list), np.array(y_list), idx

