# Building the evaluation set

No audio is redistributed here. The manifest describes clips drawn from public corpora.

| Content type | Source | Clips |
|---|---|---|
| read speech | LibriSpeech (openslr.org/12) | 100 |
| multi-speaker | VCTK 0.92 | 100 |
| music | MUSDB18 | 100 |
| singing | VocalSet | 100 |
| synthetic speech | XTTS-v2 / F5-TTS / CosyVoice 2 | 100 |

All clips: 4 s, mono, peak-normalised, resampled per scheme at load time.

## Manifest format

`manifest.csv` with one row per clip; see `manifest.example.csv`.

| column | meaning |
|---|---|
| `dataset` | content type, one of the five above |
| `clip_id` | unique id, `<dataset>_<index>` |
| `source` | original utterance/track identifier |
| `group` | speaker or artist, for stratification |
| `dur` | seconds (4.0) |

## Index convention -- this matters for leakage

Within each content type, index order is fixed and carries meaning:

| indices | use |
|---|---|
| 0-2 | attack fitting (template / footprint) |
| 3-22 | **test set** -- every reported number |
| 23-99 | free (held out; used for baseline training in the comparison) |

Scripts honour this split via `TRAIN_PER_DS` and `TEST_OFFSET`. Changing the manifest
order changes which clips are which, so regenerate results if you rebuild it.
