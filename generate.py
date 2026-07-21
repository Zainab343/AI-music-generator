"""
Step 5: Generate new note sequences from the trained model and write them out as MIDI.

Usage:
    python generate.py --weights music_model.weights.h5 --vocab vocab.pkl --length 200 --out output.mid
"""

import argparse
import pickle
import numpy as np
from music21 import stream, note, chord, instrument
from model import build_model


def generate_notes(model, network_input_seed, pitch_names, note_to_int, n_vocab, length, temperature=1.0):
    int_to_note = {i: p for p, i in note_to_int.items()}
    pattern = list(network_input_seed)
    prediction_output = []

    for _ in range(length):
        input_seq = np.reshape(pattern, (1, len(pattern), 1)) / float(n_vocab)
        prediction = model.predict(input_seq, verbose=0)[0]

        # temperature sampling instead of pure argmax -> more musically varied output
        preds = np.log(np.clip(prediction, 1e-8, 1.0)) / temperature
        exp_preds = np.exp(preds)
        probs = exp_preds / np.sum(exp_preds)
        index = np.random.choice(len(probs), p=probs)

        result = int_to_note[index]
        prediction_output.append(result)

        pattern.append(index)
        pattern = pattern[1:]

    return prediction_output


def notes_to_midi(prediction_output, out_path, instrument_name='Piano'):
    offset = 0
    output_notes = []

    for pattern in prediction_output:
        if ('.' in pattern) or pattern.isdigit():
            # it's a chord, stored as dot-separated pitch classes
            chord_notes = [note.Note(int(n)) for n in pattern.split('.')]
            for n in chord_notes:
                n.storedInstrument = instrument.Piano()
            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)
        offset += 0.5  # eighth-note spacing between events

    midi_stream = stream.Stream(output_notes)
    midi_stream.write('midi', fp=out_path)
    print(f"Saved generated music to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='music_model.weights.h5')
    parser.add_argument('--vocab', type=str, default='vocab.pkl')
    parser.add_argument('--length', type=int, default=200, help='Number of notes/chords to generate')
    parser.add_argument('--temperature', type=float, default=1.0,
                         help='>1.0 = more random/creative, <1.0 = safer/more repetitive')
    parser.add_argument('--out', type=str, default='output.mid')
    args = parser.parse_args()

    with open(args.vocab, 'rb') as f:
        vocab = pickle.load(f)
    pitch_names = vocab['pitch_names']
    note_to_int = vocab['note_to_int']
    seq_len = vocab['seq_len']
    n_vocab = len(pitch_names)

    model = build_model(seq_len, n_vocab)
    model.load_weights(args.weights)

    # random seed sequence to kick off generation
    seed = list(np.random.randint(0, n_vocab, size=seq_len))

    prediction_output = generate_notes(
        model, seed, pitch_names, note_to_int, n_vocab, args.length, args.temperature
    )
    notes_to_midi(prediction_output, args.out)


if __name__ == '__main__':
    main()
