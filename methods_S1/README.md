# Methods S1: local Whisper transcription and quality-control utilities

Scripts accompanying *Protocol for local transcription and quality control of mental health research audio using OpenAI Whisper* (STAR Protocols).

| File | Purpose | Protocol step |
|---|---|---|
| `transcribe_local.py` | Transcribe one file locally; save the unedited transcript, the full Whisper result and a run record (input SHA-256, settings, versions, hardware, model-load and inference time, real-time factor) in a new run directory | Steps 7-12 |
| `score_transcript.py` | Word error rate (WER) of an unedited ASR transcript against a reference prepared by listening, with substitution/deletion/insertion counts and the normalization settings | Quantification and statistical analysis |
| `benchmark_models.py` | Same audio, same reference, same workstation: runs several checkpoints (default tiny, base, small, turbo) and writes `comparison.csv` and `environment.json` | Quantification and statistical analysis |
| `test_utilities.py` | Offline tests of the scoring and checksum utilities (no model download) | - |
| `requirements-protocol.txt` | Pinned Whisper release | Step 3 |

## Setup

```bash
python -m venv .venv            # or: conda create -n whisper python=3.12
# activate the environment, install PyTorch for your platform, then:
python -m pip install "setuptools<81" wheel
python -m pip install --no-build-isolation -r requirements-protocol.txt
python -m pip freeze > requirements-resolved.txt
ffmpeg -version
python -m unittest test_utilities.py -v
```

`openai-whisper==20240930` is a source-only release whose build imports `pkg_resources`; with setuptools 81 or later the plain `pip install` fails with `ModuleNotFoundError: No module named 'pkg_resources'`. The two-step install above avoids this.

Model weights are downloaded on first use (to `~/.cache/whisper`). Do this during an authorized setup session with non-sensitive audio; afterwards, transcription of identifiable recordings runs offline.

## Usage

```bash
# one transcription
python transcribe_local.py raw_audio/test.m4a --model small --language en --device cpu --out transcripts_raw

# score an unedited transcript against an independent reference
python score_transcript.py reference.txt transcripts_raw/<run>/transcript_raw.txt --out qc/wer.json

# matched-input model comparison
python benchmark_models.py raw_audio/test.m4a reference.txt --models tiny base small turbo --out benchmark
```

## Scoring convention

Both texts are Unicode-normalized (NFKC), curly apostrophes are unified, text is lowercased and punctuation is removed. Contractions are kept as written, so a spoken "I'm" transcribed as "I am" counts as an error; change this only if the project's transcription specification says otherwise, and report the convention with the score. WER is computed on the unedited ASR output, never on a reviewed transcript used as its own reference. A zero-word reference gives an undefined WER; inserted words are still counted.

## Notes

- Never paste identifiable transcripts into remote services for troubleshooting.
- Run directories are time-stamped and never overwritten; keep the raw output immutable and make reviewed copies separately.
- The tests check software correctness only. ASR accuracy must be established on the target population, language and recording conditions.
