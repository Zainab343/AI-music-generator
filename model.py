"""
Step 3: Deep learning model (stacked LSTM) that learns note-sequence patterns.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation, BatchNormalization, Input


def build_model(sequence_length, n_vocab):
    model = Sequential([
        Input(shape=(sequence_length, 1)),
        LSTM(256, return_sequences=True),
        Dropout(0.3),
        LSTM(256, return_sequences=True),
        Dropout(0.3),
        LSTM(256),
        BatchNormalization(),
        Dense(256),
        Activation('relu'),
        Dropout(0.3),
        Dense(n_vocab),
        Activation('softmax'),
    ])
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model
