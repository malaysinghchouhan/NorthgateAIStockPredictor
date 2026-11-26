"""Deep learning sequence models: LSTM, GRU, BiLSTM, Transformer."""
from __future__ import annotations

import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False


def set_seeds(seed=42):
    if TF_AVAILABLE:
        tf.random.set_seed(seed)
    np.random.seed(seed)


def make_sequences(X, y, L=60, horizon=1):
    Xs, ys = [], []
    for i in range(len(X) - L - horizon + 1):
        Xs.append(X[i:i+L])
        ys.append(y[i + L + horizon - 1])
    return np.array(Xs), np.array(ys)


def build_lstm(L, n_features, units=64, dropout=0.2):
    m = models.Sequential([
        layers.Input((L, n_features)),
        layers.LSTM(units, return_sequences=True),
        layers.Dropout(dropout),
        layers.LSTM(units // 2),
        layers.Dropout(dropout),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="huber", metrics=["mae"])
    return m


def build_gru(L, n_features, units=64, dropout=0.2):
    m = models.Sequential([
        layers.Input((L, n_features)),
        layers.GRU(units, return_sequences=True),
        layers.Dropout(dropout),
        layers.GRU(units // 2),
        layers.Dropout(dropout),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="huber", metrics=["mae"])
    return m


def build_bilstm(L, n_features, units=64, dropout=0.2):
    m = models.Sequential([
        layers.Input((L, n_features)),
        layers.Bidirectional(layers.LSTM(units, return_sequences=True)),
        layers.Dropout(dropout),
        layers.Bidirectional(layers.LSTM(units // 2)),
        layers.Dropout(dropout),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="huber", metrics=["mae"])
    return m


def transformer_block(x, heads=4, key_dim=32, ff=64, drop=0.1):
    a = layers.MultiHeadAttention(num_heads=heads, key_dim=key_dim)(x, x)
    a = layers.Dropout(drop)(a)
    x = layers.LayerNormalization()(x + a)
    f = layers.Dense(ff, activation="relu")(x)
    f = layers.Dense(x.shape[-1])(f)
    f = layers.Dropout(drop)(f)
    return layers.LayerNormalization()(x + f)


def build_transformer(L, n_features, heads=4, drop=0.1):
    inp = layers.Input((L, n_features))
    # positional encoding (sinusoidal)
    pos = _positional_encoding(L, n_features)
    x = inp + pos
    x = transformer_block(x, heads=heads, drop=drop)
    x = transformer_block(x, heads=heads, drop=drop)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(drop)(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1)(x)
    m = models.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="huber", metrics=["mae"])
    return m


def _positional_encoding(L, d_model):
    pe = np.zeros((L, d_model))
    position = np.arange(L)[:, None]
    div_term = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return tf.constant(pe[np.newaxis, ...], dtype=tf.float32)


def train_dl_model(build_fn, X_train, y_train, X_val, y_val, X_test, y_test, L=60, epochs=100, batch_size=64, patience=12):
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow not available")
    from sklearn.preprocessing import StandardScaler
    # scale features using train stats
    n_feat = X_train.shape[1]
    scaler = StandardScaler().fit(X_train)
    Xtr_s = scaler.transform(X_train)
    Xval_s = scaler.transform(X_val)
    Xte_s = scaler.transform(X_test)
    # sequences
    Xtr_seq, ytr_seq = make_sequences(Xtr_s, y_train, L=L)
    Xval_seq, yval_seq = make_sequences(Xval_s, y_val, L=L)
    Xte_seq, yte_seq = make_sequences(Xte_s, y_test, L=L)
    # scale target
    y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
    ytr_s = y_scaler.transform(ytr_seq.reshape(-1, 1)).ravel()
    yval_s = y_scaler.transform(yval_seq.reshape(-1, 1)).ravel()
    yte_s = y_scaler.transform(yte_seq.reshape(-1, 1)).ravel()

    model = build_fn(L, n_feat)
    es = callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    hist = model.fit(Xtr_seq, ytr_s, validation_data=(Xval_seq, yval_s),
                     epochs=epochs, batch_size=batch_size, callbacks=[es], shuffle=False, verbose=0)
    # predict
    pred_s = model.predict(Xte_seq, verbose=0).ravel()
    pred = y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()
    actual = y_scaler.inverse_transform(yte_s.reshape(-1, 1)).ravel()
    return model, hist, pred, actual, scaler, y_scaler
