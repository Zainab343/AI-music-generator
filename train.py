"""
Step 4: Train the model on the preprocessed note sequences.

Usage:
    python train.py --notes notes.pkl --epochs 50 --seq_len 50
"""

import argparse
import pickle
import numpy as np
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint
from model import build_model


def prepare_sequences(notes, sequence_length):
    pitch_names = sorted(set(notes))
    note_to_int = {p: i for i, p in enumerate(pitch_names)}

    network_input = []
    network_output = []

    for i in range(len(notes) - sequence_length):
        seq_in = notes[i:i + sequence_length]
        seq_out = notes[i + sequence_length]
        network_input.append([note_to_int[n] for n in seq_in])
        network_output.append(note_to_int[seq_out])

    n_patterns = len(network_input)
    n_vocab = len(pitch_names)

    # reshape and normalize for LSTM: (samples, timesteps, features)
    X = np.reshape(network_input, (n_patterns, sequence_length, 1)) / float(n_vocab)
    y = to_categorical(network_output, num_classes=n_vocab)

    return X, y, note_to_int, pitch_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--notes', type=str, default='notes.pkl')
    parser.add_argument('--seq_len', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--out_weights', type=str, default='music_model.weights.h5')
    parser.add_argument('--out_vocab', type=str, default='vocab.pkl')
    args = parser.parse_args()

    with open(args.notes, 'rb') as f:
        notes = pickle.load(f)

    if len(notes) <= args.seq_len:
        raise ValueError(
            f"Only {len(notes)} notes available but seq_len={args.seq_len}. "
            "Use more MIDI files or a shorter --seq_len."
        )

    X, y, note_to_int, pitch_names = prepare_sequences(notes, args.seq_len)
    n_vocab = len(pitch_names)
    print(f"Training samples: {X.shape[0]}, vocab size: {n_vocab}")

    # save vocab + sequence length so generate.py can rebuild the mapping later
    with open(args.out_vocab, 'wb') as f:
        pickle.dump({
            'pitch_names': pitch_names,
            'note_to_int': note_to_int,
            'seq_len': args.seq_len,
        }, f)

    model = build_model(args.seq_len, n_vocab)
    model.summary()

    checkpoint = ModelCheckpoint(
        args.out_weights, monitor='loss', verbose=1,
        save_best_only=True, save_weights_only=True, mode='min'
    )

    model.fit(X, y, epochs=args.epochs, batch_size=args.batch_size, callbacks=[checkpoint])

    # also save final weights in case the last epoch isn't the "best" checkpoint
    model.save_weights(args.out_weights)
    print(f"Saved weights to {args.out_weights} and vocab to {args.out_vocab}")


if __name__ == '__main__':
    main()
