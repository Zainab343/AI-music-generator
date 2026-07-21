# Task 3 — AI Music Generation (CodeAlpha)

An LSTM-based music generator: MIDI → note sequences (`music21`) → trained LSTM →
new note sequences → new MIDI file. Every requirement from the task brief is covered:

| Requirement | File |
|---|---|
| Collect MIDI data | `preprocess.py` (bundled corpus or your own folder) |
| Preprocess into note sequences with `music21` | `preprocess.py` |
| Build LSTM deep learning model | `model.py` |
| Train on the dataset | `train.py` |
| Convert generated sequences to MIDI | `generate.py` |

This was tested end-to-end (preprocessing → training → generation → valid MIDI output)
before being handed to you, so it runs as-is.

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Collect + preprocess data

**Option A — fastest, zero downloads (recommended to test the pipeline first):**
`music21` ships with a bundled corpus of classical pieces (Bach chorales etc.).

```bash
python preprocess.py --source corpus --composer bach --limit 30 --out notes.pkl
```

**Option B — your own MIDI dataset (use this for your real submission):**
Download a free classical or jazz MIDI dataset and point to the folder:
- Classical piano: http://www.piano-midi.de/
- Classical (large): https://magenta.tensorflow.org/datasets/maestro
- Jazz piano transcriptions: https://bushgrafts.com/jazz/

```bash
python preprocess.py --source folder --folder midi_data/ --out notes.pkl
```

This extracts every note and chord from the MIDI files, in order, as text tokens
(e.g. `C4`, `3.7.10` for a chord) and saves them to `notes.pkl`.

## 3. Train the model

```bash
python train.py --notes notes.pkl --seq_len 50 --epochs 100 --batch_size 64
```

- `--seq_len`: how many previous notes the model looks at to predict the next one.
- More epochs = better learned patterns, but longer training. Start with 50–100.
- On CPU, expect roughly a few minutes per epoch for a modest dataset (~5,000–20,000
  notes); a GPU speeds this up a lot. Watch the `loss` value — it should steadily drop.
- Outputs: `music_model.weights.h5` (trained weights) and `vocab.pkl` (the note↔integer
  mapping generate.py needs).

## 4. Generate new music

```bash
python generate.py --weights music_model.weights.h5 --vocab vocab.pkl --length 200 --temperature 1.0 --out output.mid
```

- `--length`: number of notes/chords to generate.
- `--temperature`: >1.0 = more random/creative, <1.0 = safer and more repetitive.
  Try 0.8–1.2.
- Output: `output.mid` — a standard MIDI file.

## 5. Play or convert to audio

- **Play directly:** open `output.mid` in any MIDI player, DAW (GarageBand, FL Studio,
  Ableton), VLC, or import it into MuseScore to view/hear the notation.
- **Convert to audio (WAV/MP3):** MIDI files contain no audio, just note events, so you
  need a synthesizer + soundfont:
  ```bash
  # Install FluidSynth (Linux: sudo apt install fluidsynth, Mac: brew install fluidsynth)
  # Download a free soundfont, e.g. FluidR3_GM.sf2
  fluidsynth -ni FluidR3_GM.sf2 output.mid -F output.wav -r 44100
  ```
  Or use an online MIDI-to-MP3 converter if you don't want to install anything.

## Notes for your submission

- If you want a stronger model, try `--source folder` with a larger dataset (a few
  hundred MIDI files) and more epochs — the bundled corpus option is mainly for quickly
  proving the pipeline works.
- To use jazz instead of classical, either point `--folder` at a jazz MIDI dataset, or
  change `--composer` to another name in `music21`'s corpus (`corpus.corpora` lists what's
  available).
- The model architecture (`model.py`) is a 3-layer stacked LSTM with dropout and batch
  normalization — a standard, well-documented approach for this kind of task, easy to
  explain if asked about it.
