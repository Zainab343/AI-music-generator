"""
Step 1 & 2: Collect MIDI data + preprocess into note sequences.

Two data source modes:
  --source corpus   -> uses music21's built-in Bach chorale corpus (no download needed,
                        great for testing the whole pipeline immediately)
  --source folder    -> reads every .mid/.midi file from a folder you provide
                        (use this for your real classical/jazz MIDI dataset)

Free MIDI datasets you can download for --source folder:
  - Classical Piano Midi Page: http://www.piano-midi.de/
  - MAESTRO Dataset (classical piano): https://magenta.tensorflow.org/datasets/maestro
  - Jazz MIDI: https://bushgrafts.com/jazz/ (Doug McKenzie jazz piano transcriptions)

Output: notes.pkl - a pickled list of note/chord strings, e.g.
  ['C4', '3.7.10', 'D#5', ...]
  A single note is stored as its pitch name ("C4").
  A chord is stored as dot-separated pitch-class integers ("3.7.10").
"""

import argparse
import pickle
import glob
import os
from music21 import converter, instrument, note, chord, corpus


def extract_notes_from_stream(midi_stream):
    """Given a music21 Score/Stream, return a flat list of note/chord tokens."""
    notes = []
    try:
        parts = instrument.partitionByInstrument(midi_stream)
    except Exception:
        parts = None

    if parts:  # file has instrument parts -> just take the first instrument's notes
        notes_to_parse = parts.parts[0].recurse()
    else:
        notes_to_parse = midi_stream.flat.notes

    for element in notes_to_parse:
        if isinstance(element, note.Note):
            notes.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            notes.append('.'.join(str(n) for n in element.normalOrder))
    return notes


def collect_from_folder(folder):
    all_notes = []
    midi_files = glob.glob(os.path.join(folder, '**', '*.mid'), recursive=True)
    midi_files += glob.glob(os.path.join(folder, '**', '*.midi'), recursive=True)
    if not midi_files:
        raise FileNotFoundError(f"No .mid/.midi files found in {folder}")

    for i, file in enumerate(midi_files):
        print(f"Parsing {i+1}/{len(midi_files)}: {file}")
        try:
            midi_stream = converter.parse(file)
            all_notes.extend(extract_notes_from_stream(midi_stream))
        except Exception as e:
            print(f"  skipped ({e})")
    return all_notes


def collect_from_corpus(composer='bach', limit=20):
    """Uses music21's bundled corpus so you can test the pipeline with zero downloads."""
    all_notes = []
    paths = corpus.getComposer(composer)[:limit]
    for i, path in enumerate(paths):
        print(f"Parsing {i+1}/{len(paths)}: {path.name}")
        try:
            midi_stream = corpus.parse(path)
            all_notes.extend(extract_notes_from_stream(midi_stream))
        except Exception as e:
            print(f"  skipped ({e})")
    return all_notes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', choices=['corpus', 'folder'], default='corpus')
    parser.add_argument('--folder', type=str, default='midi_data',
                         help='Folder containing .mid/.midi files (used when --source folder)')
    parser.add_argument('--composer', type=str, default='bach',
                         help='Composer name in music21 corpus (used when --source corpus)')
    parser.add_argument('--limit', type=int, default=20,
                         help='Max number of pieces to parse from the corpus')
    parser.add_argument('--out', type=str, default='notes.pkl')
    args = parser.parse_args()

    if args.source == 'folder':
        all_notes = collect_from_folder(args.folder)
    else:
        all_notes = collect_from_corpus(args.composer, args.limit)

    print(f"\nExtracted {len(all_notes)} note/chord events, "
          f"{len(set(all_notes))} unique tokens.")

    with open(args.out, 'wb') as f:
        pickle.dump(all_notes, f)
    print(f"Saved to {args.out}")


if __name__ == '__main__':
    main()
