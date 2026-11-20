# How Fragile Is Your Watermark?

Training-free structural removal of neural audio watermarks — diagnostic probes, the
matched attacks they select, and a threshold-free fragility score.


---

## What this is

Watermark robustness is usually reported as one number: bit accuracy under a fixed
battery of distortions. That treats every scheme identically and hides the two questions
an attacker actually asks — *where* in the signal does this mark live, and *which*
perturbation removes it most cheaply.

This repository takes the attacker's view. From a handful of clean/watermarked pairs it
computes four structural probes, uses them to select a single **matched** attack, and
scores the result on an accuracy-versus-quality frontier.

| Probe | What it measures | Attack it selects |
|---|---|---|
| Concentration | mark energy in one narrow band | band-stop notch |
| Coherence | payload replicated across bands | band-sweep (low-pass) |
| Estimability | host-independent template | template subtraction |
| Linearity | additive in the payload bits | estimation subtraction |

## What this is *not*

**No watermarking scheme is bundled here.** The implementations belong to their authors and
carry a range of licences — MIT, Apache-2.0, GPL-3.0, and in several cases none stated.
Vendoring them would either misrepresent those licences or force this repository onto the
most restrictive one.

Instead each scheme sits behind a thin adapter, which is our own code and redistributes
nothing. The four permissively licensed schemes are in `requirements.txt`, so pip fetches
them from their authors; install the rest yourself if you have the right to use them.
Anything missing reports what it is and how to get it, and the rest of the roster keeps
working.

## The ten schemes

`Key` is what you pass to the scripts (e.g. `MODELS=audioseal,wavmark`). `Adapter` says
whether an adapter for it lives in `src/adapters/`; every scheme without one returns a
placeholder telling you how to obtain it.

| Scheme | Adapter | Repo | Licence |
|---|---|---|---|
| audiowmark | — |https://github.com/swesterfeld/audiowmark|![GPL-3.0 license](https://img.shields.io/github/license/swesterfeld/audiowmark)|
| WavMark | ✅ |https://github.com/wavmark/wavmark|![MIT license](https://img.shields.io/github/license/wavmark/wavmark)|
| AudioSeal | ✅ |https://github.com/facebookresearch/audioseal|![MIT license](https://img.shields.io/github/license/facebookresearch/audioseal)|
| SilentCipher | ✅ |https://github.com/sony/silentcipher|![MIT license](https://img.shields.io/github/license/sony/silentcipher)|
| DNN-AWM | — |https://github.com/kosta-pmf/dnn-audio-watermarking|![GPL-3.0 license](https://img.shields.io/github/license/kosta-pmf/dnn-audio-watermarking)|
| Timbre | — |https://github.com/TimbreWatermarking/TimbreWatermarking|![GPL-3.0 license](https://img.shields.io/github/license/TimbreWatermarking/TimbreWatermarking)|
| WMCodec | — |https://github.com/zjzser/WMCodec|![No license](https://img.shields.io/github/license/zjzser/WMCodec)|
|VoiceMark | — |https://huggingface.co/spaces/haiyunli/VoiceMark|![No license](https://img.shields.io/badge/license-not_specified-lightgrey)|
| AWARE | ✅ |https://github.com/deepmark/aware|![MIT license](https://img.shields.io/github/license/deepmark/aware)|
| AlignMark | — |https://huggingface.co/haiyunli/AlignMark|![Apache-2.0 License](https://img.shields.io/badge/license-Apache--2.0-green)|

**WMCodec and VoiceMark state no licence.** That is all rights reserved, not permissive, so
they are referenced and never vendored.

## Install

```bash
pip install -r requirements.txt
```

That installs the four schemes which have adapters and permissive licences — AudioSeal,
WavMark, SilentCipher and AWARE, all MIT. 

Few things worth knowing:

The remaining six schemes are not installed for you: WMCodec and VoiceMark state no licence,
DNN-AWM and Timbre are GPL-3.0, audiowmark is an external binary, and AlignMark has no
adapter yet.

## Data

Clips are 4 s, mono, peak-normalised, resampled per scheme at load time. **No audio is
redistributed here** — the manifest describes clips drawn from public corpora.

If no manifest exists, the first run downloads LibriSpeech test-clean (~350 MB, cached)
and builds one. To do it explicitly, or to change the clip count:

```bash
python -m experiments.build_librispeech          # 100 clips
N_PER=200 python -m experiments.build_librispeech # more, for tighter intervals
AUTO_FETCH=0 ...                                 # never fetch; fail with instructions
LIBRISPEECH_URL=...                              # another mirror, or a file:// path
```

That gives **read speech only**. A full evaluation spans five content types — read speech,
multi-speaker (VCTK), music (MUSDB18), singing (VocalSet) and synthetic speech — and
speech-only means are systematically different: PESQ is valid throughout, content-specific
failures never show up, and schemes look more uniform than they are. `data/README.md` lists
the corpora and the manifest format.

**Index order carries meaning.** Within each content type: `0-2` fit the attack, `3-22` are
the test set, the rest are held out. Scripts honour this via `TRAIN_PER_DS` / `TEST_OFFSET`,
so rebuilding the manifest changes which clips are which.

## Running it

```bash
python -m experiments.run_probes          # probe signatures per scheme
python -m experiments.run_attacks         # matched removals at the operating point
python -m experiments.compute_fragility   # accuracy-quality frontier, fragility score
python -m experiments.attack_grid         # every attack against every scheme
python -m experiments.probe_budget_sweep  # how few pairs the diagnosis needs
```

Each writes to `results/` and prints what it wrote; runs are resumable and never overwrite
an existing result file. All options are environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `MODELS` | all available | comma-separated scheme keys |
| `DATA_DIR` | `./data` | directory holding `manifest.csv` and `clips/` |
| `RESULTS_DIR` | `./results` | lets parallel runs avoid racing on CSV merges |
| `N_PER_DS` | 20 | test clips per content type |
| `TRAIN_PER_DS` | 3 | clips used to fit an attack |
| `PESQ_STOP` | 3.5 | transparency threshold |

**Cost varies by more than 10× across schemes, so budget from the slow end.** WavMark and
AWARE dominate for opposite reasons — WavMark's decoder is expensive and the probes call it
tens of times per clip; AWARE embeds by optimisation at ~10 s/clip, and the probes need 39
embeds per clip, which makes a 100-clip probe run a multi-hour job.

| Step | Rough cost, 100 clips/scheme |
|---|---|
| probes | 4 min (AudioSeal) … 50 min (WavMark) … ~11 h (AWARE) |
| matched attacks | 1 min (AudioSeal) … 20 min (WavMark) |
| fragility | 4–30 s/clip depending on scheme |
| attack grid | ~9 min/scheme; WavMark ~2 h, since it decodes at every swept strength |

## Adding a scheme

Everything scheme-specific sits behind one small class, so adding one touches two files.
Copy `src/adapters/_example.py` to `src/adapters/<scheme>_adapter.py`, implement the
contract below, expose a module-level `build()`, and point that scheme's `_SPEC` entry in
`src/adapters/__init__.py` at your module.

| member | contract |
|---|---|
| `name`, `native_sr`, `nbits` | class attributes |
| `random_msg(rng)` | a random payload in the scheme's own type |
| `msg_to_bits(msg)` | → `uint8` array of length `nbits` |
| `bits_to_msg(bits)` | exact inverse of the above |
| `embed(host, msg)` | → watermarked audio, **same length and alignment as `host`** |
| `decode(audio)` | → `(detected: bool, bits or None)` |

Two failure modes worth knowing, because neither raises:

**Import the upstream package inside `__init__`, not at module level.** The registry imports
adapter modules to discover what is available, so a missing import at module level takes
down the whole registry instead of one scheme.

**Align `embed` output.** Several schemes pad, trim or resample internally. The probes
compare host and watermarked frame by frame, so a one-sample offset corrupts every probe
silently — no error, just wrong numbers.

A correctly wired adapter round-trips its own payload at ~100% bit accuracy on clean audio;
much lower usually means an alignment or bit-order bug.

## Three things worth knowing before you trust a number

**PESQ is speech-only.** It is not valid on music or singing, so every PESQ figure here
is computed over speech content only. Audio-mode ViSQOL covers all five content types
and is reported alongside.

**The attack grid reports two selection rules.** `bit_acc` takes the strongest attack
strength that still measures transparent — achievable, because quality can be measured
from the two signals the attacker already holds. `oracle_bit_acc` takes the strength that
minimises bit accuracy, which needs decoder access the threat model denies, and is biased
low. Report the first; the second is a lower bound only.

**Chance is 50%, not 0%.** A scheme driven to ~50% bit accuracy has lost its payload —
that is a successful removal, not a partial one. `bit_acc` returns `0.0` only when nothing
was detected at all, which is a different event and must not be averaged in as if it were
a very good removal.

## Citation

If you use this work, please cite:

```bibtex
@INPROCEEDINGS{Kumara:FragileWatermarking,
  AUTHOR="Likhith Kumara",
  TITLE="How Fragile is Your Watermark? {Training-Free} Structural Removal of Neural
  Audio Watermarks",
  BOOKTITLE="2026 Asia Pacific Signal and Information Processing Association Annual
  Summit and Conference (APSIPA ASC) (APSIPA ASC 2026)",
  YEAR=2026
}
```
