"""Matched-input comparison of Whisper checkpoints (Methods S1).

Runs the same audio through each model on the same workstation, saves one run
directory per model (via transcribe_local.py), scores each unedited transcript
against the same manually verified reference (via score_transcript.py), and
writes a comparison CSV plus the hardware/software record.

Model loading is timed separately from inference; the real-time factor (RTF)
is inference seconds divided by audio seconds.

Example:
  python benchmark_models.py raw_audio/test.m4a reference.txt \
      --models tiny base small turbo --language en --device cpu --out benchmark
"""
import argparse
import csv
import json
import time
from pathlib import Path

from score_transcript import score
from transcribe_local import environment_record, transcribe


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("reference", help="UTF-8 reference transcript prepared by listening")
    ap.add_argument("--models", nargs="+", default=["tiny", "base", "small", "turbo"])
    ap.add_argument("--language", default="en")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="benchmark")
    ap.add_argument("--repeats", type=int, default=3,
                    help="transcriptions per model (timing is summarized across repeats; default 3)")
    a = ap.parse_args()

    import statistics

    import whisper

    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    reference = Path(a.reference).read_text(encoding="utf-8")
    rows = []
    for name in a.models:
        t0 = time.perf_counter()
        model = whisper.load_model(name, device=a.device)
        load_s = time.perf_counter() - t0
        times, texts, first = [], [], None
        for rep in range(a.repeats):
            run_dir, meta = transcribe(a.audio, model_name=name, language=a.language, device=a.device,
                                       out_root=out_root / "runs", model=model,
                                       load_seconds=load_s if rep == 0 else None)
            hyp = (run_dir / "transcript_raw.txt").read_text(encoding="utf-8")
            sc = score(reference, hyp)
            (run_dir / "wer.json").write_text(json.dumps(sc, ensure_ascii=False, indent=2), encoding="utf-8")
            times.append(meta["inference_seconds"])
            texts.append(hyp)
            if first is None:
                first = (run_dir, meta, sc)
        run_dir, meta, sc = first
        audio_s = meta["audio_duration_seconds"]
        mean_t = statistics.mean(times)
        rows.append({
            "model": name,
            "wer": sc["wer"], "substitutions": sc["substitutions"], "deletions": sc["deletions"],
            "insertions": sc["insertions"], "reference_words": sc["reference_words"],
            "identical_output_across_repeats": len(set(texts)) == 1,
            "model_load_seconds": round(load_s, 2),
            "repeats": a.repeats,
            "inference_seconds_mean": round(mean_t, 3),
            "inference_seconds_min": round(min(times), 3),
            "inference_seconds_max": round(max(times), 3),
            "audio_seconds": audio_s,
            "rtf_mean": round(mean_t / audio_s, 4) if audio_s else None,
            "first_run_dir": run_dir.name,
        })
        print(f"{name:>6}: WER={sc['wer']} (S={sc['substitutions']} D={sc['deletions']} I={sc['insertions']} "
              f"N={sc['reference_words']}) load={load_s:.1f}s inference mean={mean_t:.2f}s "
              f"[{min(times):.2f}-{max(times):.2f}] identical={len(set(texts)) == 1}")
        del model

    with open(out_root / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    env = environment_record(a.device)
    (out_root / "environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_root / 'comparison.csv'} and {out_root / 'environment.json'}")


if __name__ == "__main__":
    main()
