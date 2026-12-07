"""Optional recurrent forecaster, refitted per fold with train-only scaling."""

import numpy as np
from sklearn.preprocessing import MinMaxScaler


def recurrent(train, horizon, architecture="SimpleRNN", epochs=30, window=36):
    import tensorflow as tf

    if len(train) <= window + horizon:
        raise ValueError("Insufficient history")
    if architecture not in {"SimpleRNN", "LSTM", "GRU"}:
        raise ValueError("Unknown architecture")
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(28)
    scaler = MinMaxScaler()
    values = scaler.fit_transform(np.asarray(train).reshape(-1, 1))
    X = np.array(
        [values[i - window : i] for i in range(window, len(values) - horizon + 1)]
    )
    y = np.array(
        [values[i : i + horizon, 0] for i in range(window, len(values) - horizon + 1)]
    )
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(window, 1)),
            getattr(tf.keras.layers, architecture)(32),
            tf.keras.layers.Dense(horizon),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    model.fit(X, y, epochs=epochs, batch_size=16, shuffle=False, verbose=0)
    prediction = model.predict(values[-window:][None, ...], verbose=0).reshape(-1, 1)
    return scaler.inverse_transform(prediction).ravel()
