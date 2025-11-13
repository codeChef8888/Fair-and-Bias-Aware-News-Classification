# backend/app/models/lstm_model.py

import tensorflow as tf
from tensorflow.keras import layers, Sequential
from tensorflow.keras.saving import register_keras_serializable

# ------------------------------
# Custom Vectorized LSTM Cell
# ------------------------------
@register_keras_serializable(package='Custom', name='VectorizedLSTMCell')
class VectorizedLSTMCell(layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.state_size = [units, units]
        self.output_size = units

    def build(self, input_shape):
        input_dim = input_shape[-1]
        self.W_x = self.add_weight(shape=(input_dim, 4*self.units),
                                   initializer='glorot_uniform', name='W_x')
        self.W_h = self.add_weight(shape=(self.units, 4*self.units),
                                   initializer='glorot_uniform', name='W_h')
        self.b = self.add_weight(shape=(4*self.units,),
                                 initializer='zeros', name='b')

    def call(self, inputs, states):
        h_prev, c_prev = states
        z = tf.matmul(inputs, self.W_x) + tf.matmul(h_prev, self.W_h) + self.b
        f, i, c_hat, o = tf.split(z, num_or_size_splits=4, axis=1)
        f = tf.sigmoid(f)
        i = tf.sigmoid(i)
        c_hat = tf.tanh(c_hat)
        o = tf.sigmoid(o)
        c = f * c_prev + i * c_hat
        h = o * tf.tanh(c)
        return h, [h, c]

# ------------------------------
# Build Custom LSTM Model
# ------------------------------
def build_custom_lstm_model(
    vocab_size,
    max_length,
    num_classes,
    embedding_dim=128,
    lstm_units=[128, 64],
    dropout_rate=0.5,
    bidirectional=True
):
    model = Sequential()
    model.add(layers.Input(shape=(max_length,)))
    model.add(layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim))

    # Add LSTM layers
    for i, units in enumerate(lstm_units):
        return_sequences = i < len(lstm_units) - 1  # all but last layer return sequences
        rnn_layer = layers.RNN(VectorizedLSTMCell(units), return_sequences=return_sequences)
        if bidirectional:
            rnn_layer = layers.Bidirectional(rnn_layer)
        model.add(rnn_layer)
        model.add(layers.Dropout(dropout_rate))
        model.add(layers.BatchNormalization())

    # Output layer
    model.add(layers.Dense(num_classes, activation='softmax'))

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
