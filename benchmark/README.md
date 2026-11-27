# Benchmark outputs underlying Table 3

- `reference_test_m4a.txt` - reference transcript of `test.m4a` prepared by listening to the audio (the speaker deviated from the written script in several places; the reference follows the audio).
- `comparison.csv` - WER (with substitutions, deletions, insertions and reference word count), model-load time, and inference time / real-time factor (mean, min, max over 3 repeats) for tiny, base, small and turbo.
- `runs/` - one directory per run: unedited transcript, full Whisper result, run metadata (input SHA-256, settings, versions, timing) and WER.
- `environment.json`, `hardware.txt`, `requirements-resolved.txt`, `download_times.txt` - software and hardware record.

Command used (from `methods_S1/`):

    python benchmark_models.py test.m4a reference_test_m4a.txt --models tiny base small turbo --language en --device cpu --repeats 3 --out benchmark

Table 3 in the manuscript reports inference time over four runs per model (this session plus one earlier single run on the same laptop); WER was identical in every run.
