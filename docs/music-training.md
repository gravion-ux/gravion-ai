# Gravion Melody — training data rules

Author: Priyanshu Kumar Thakur

## What Melody trains on

1. **Real traditional folk melodies** — the Nottingham Music
   Database (cleaned MIDI edition by Jukedeck, GPL-3.0). The
   tunes are traditional; the dataset is downloaded locally for
   training only and is never shipped or committed with Gravion.
   Only the trained weights ship.
2. **Gravion-owned procedural patterns** — scale/chord motif,
   variation and cadence rules in `tools/train_generative.py`.
3. **Your own compositions** — anything you compose yourself in
   a DAW (BandLab, FL Studio, or any other) and export as MIDI
   can be added the same way: drop the `.mid` files in a folder
   and point the trainer at it.

## What Melody never trains on

- **BandLab Sounds / loops** — BandLab's terms explicitly ban
  using Sounds to train machine-learning models.
- **FL Studio stock samples/loops** — licensed for making music,
  not for training a model that ships.
- Any sample pack, loop library, or copyrighted song
  transcription whose licence does not clearly allow training.

A DAW is a composing tool here, not a data source: compose in
BandLab or FL Studio, export **your own** melody as MIDI, and
that export is clean training data because the composition is
yours.

## Retrain

```bash
python3 tools/train_generative.py melody --folk-dir /path/to/midi-folder
```

The folder may hold folk-dataset MIDIs, your own DAW exports, or
both. Melodies are transposed to their best-fitting major key,
quantized to eighth notes, and mapped onto the 13 diatonic
degrees the model speaks; tunes that do not fit are skipped.
