"""Shared temporal encoder and daily listwise objective."""
import numpy as np
import tensorflow as tf
from tensorflow import keras


@keras.utils.register_keras_serializable(package="stock_ranking")
def listwise_loss(labels, scores):
    labels = tf.cast(tf.reshape(labels, [-1]), scores.dtype)
    scores = tf.reshape(scores, [-1])
    distribution = tf.math.divide_no_nan(labels, tf.reduce_sum(labels))
    return -tf.reduce_sum(distribution * tf.nn.log_softmax(scores))


def train_lstm(panel, config, mean, scale, variant, output):
    keras.utils.set_random_seed(config["seed"])
    tf.config.experimental.enable_op_determinism()
    layers = keras.layers
    regularizer = keras.regularizers.l2(config["l2"])
    sequence = keras.Input((panel.lookback, len(mean)), name="sequence")
    hidden = layers.LSTM(config["lstm_units"], return_sequences=True,
                         kernel_regularizer=regularizer)(sequence)
    hidden = layers.Dropout(config["dropout"])(hidden)
    hidden = layers.LSTM(config["lstm_units"])(hidden)
    inputs = {"sequence": sequence}
    use_sectors = variant != "no_sector"
    if use_sectors:
        sector = keras.Input((), dtype="int32", name="sector")
        inputs["sector"] = sector
        embedding = layers.Embedding(len(panel.sector_names), config["embedding_dim"])(sector)
        hidden = layers.Concatenate()([hidden, embedding])
    hidden = layers.Dense(config["head_units"], activation="relu",
                          kernel_regularizer=regularizer)(hidden)
    hidden = layers.Dropout(config["dropout"])(hidden)
    model = keras.Model(inputs, layers.Dense(1)(hidden))
    loss = keras.losses.BinaryCrossentropy(from_logits=True) if variant == "pointwise" else listwise_loss
    model.compile(optimizer=keras.optimizers.Adam(config["learning_rate"]), loss=loss)

    def day_inputs(day):
        values = {"sequence": (panel.windows(day) - mean) / scale}
        if use_sectors:
            values["sector"] = panel.sectors
        return values

    stock_count = len(panel.tickers)
    signature = {"sequence": tf.TensorSpec((stock_count, panel.lookback, len(mean)), tf.float32)}
    if use_sectors:
        signature["sector"] = tf.TensorSpec((stock_count,), tf.int32)

    def dataset(split):
        days = panel.splits[split]
        if variant != "pointwise":
            days = days[panel.labels[days].any(axis=1)]

        def batches():
            for day in days:
                yield day_inputs(day), panel.labels[day, :, None].astype("float32")

        return tf.data.Dataset.from_generator(
            batches, output_signature=(signature, tf.TensorSpec((stock_count, 1), tf.float32))
        ).apply(tf.data.experimental.assert_cardinality(len(days))).prefetch(1)

    history = model.fit(
        dataset("train"), validation_data=dataset("validation"),
        epochs=config["epochs"], verbose=2,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=config["patience"],
                                                 restore_best_weights=True)],
    )
    model.save(output / f"{variant}.keras")
    scores = np.stack([model(day_inputs(day), training=False).numpy().ravel()
                       for day in panel.splits["test"]])
    return scores, history.history
