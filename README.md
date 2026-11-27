# WhisperAI

Code and example materials for local transcription of mental health research audio with OpenAI Whisper.

**Protocol for local transcription and quality control of mental health research audio using OpenAI Whisper** (submitted to STAR Protocols)

Ziv Ben-Zion\*, Meirav Har-Even\*, Finn Rabe, Nachshon Korem, Achim Burrer, Philipp Homan, Erich Seifritz, Teddy Lazebnik, Ilan Harpaz-Rotem, Or Duek†, and Tobias R. Spiller†
\* equal contribution (first authors); † equal contribution (senior authors)

Earlier tutorial version (preprint): https://osf.io/preprints/osf/9fue8 · OSF project: https://osf.io/ce3am/

## Contents

**Demonstration materials (original tutorial)**
1. `test.m4a` - example audio file (46-s scripted English recording; no participant data).
2. `test_transciption.txt` - example machine-generated transcript of `test.m4a` from the original tutorial (first-pass ASR output, not a verified reference).
3. `WhisperAITutorialCode.txt` - original single-file Python example from the tutorial.

**Methods S1: local transcription and quality-control utilities** (`methods_S1/`)
- `transcribe_local.py` - local transcription that saves the unedited transcript, the full Whisper result and a run record (input SHA-256, settings, software versions, hardware, model-load and inference time, real-time factor).
- `score_transcript.py` - word error rate (WER) against a reference prepared by listening, with substitution/deletion/insertion counts and the normalization settings.
- `benchmark_models.py` - matched-input comparison of Whisper checkpoints (default tiny, base, small, turbo) on one workstation.
- `test_utilities.py` - offline tests of the scoring and checksum utilities.
- `requirements-protocol.txt` - pinned Whisper release (`openai-whisper==20240930`).

**Benchmark outputs** (`benchmark/`): the reference transcript prepared by listening, the model comparison (WER, inference time, real-time factor) and the run records underlying Table 3 of the protocol.

See `methods_S1/README.md` for setup and usage. Note that `openai-whisper==20240930` must be installed with `setuptools<81` and `--no-build-isolation`.

## Contact

Technical questions: Ziv Ben-Zion (zbenzion@univ.haifa.ac.il)
Lead contact: Tobias R. Spiller (tobias.spiller@access.uzh.ch)
