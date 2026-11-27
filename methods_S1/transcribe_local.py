"""Local Whisper transcription with an execution record (Methods S1).

Transcribes one audio file with openai-whisper on the local machine and writes,
into a new run directory:
  transcript_raw.txt   unedited first-pass transcript (UTF-8)
  whisper_result.json  full result returned by Whisper (text, segments, language)
  run_metadata.json    input checksum, settings, software versions, hardware, timing

The machine-generated output is never overwritten: each run gets its own
time-stamped directory. Identifiable audio is processed locally only; model
weights must already be cached (or be downloadable during an authorized setup).

Example:
  python transcribe_local.py raw_audio/test.m4a --model small --language en \
      --device cpu --out transcripts_raw
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def audio_duration_seconds(path):
    """Duration from ffprobe (None if ffprobe is unavailable)."""
    exe = shutil.which("ffprobe")
    if exe is None:
        return None
    out = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                         capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return None


def ffmpeg_version():
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    out = subprocess.run([exe, "-version"], capture_output=True, text=True)
    return out.stdout.splitlines()[0] if out.stdout else None


def environment_record(device):
    import torch
    import whisper
    try:
        from importlib.metadata import version
        whisper_version = version("openai-whisper")
    except Exception:
        whisper_version = getattr(whisper, "__version__", None)
    rec = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "openai_whisper": whisper_version,
        "ffmpeg": ffmpeg_version(),
        "device": device,
    }
    if device == "cpu":
        rec["torch_threads"] = torch.get_num_threads()
    if torch.cuda.is_available():
        rec["gpu"] = torch.cuda.get_device_name(0)
    return rec


def new_run_dir(out_root, label=None):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = run_id if label is None else f"{run_id}_{label}"
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=False)
    return out


def transcribe(source, model_name="small", language="en", task="transcribe", device="cpu",
               out_root="transcripts_raw", temperature=0.0, coded_id=None, model=None,
               load_seconds=None):
    """Run one transcription and save the unedited output plus the execution record.

    Returns (run_dir, metadata). If a loaded model is passed, model loading is skipped
    and the caller should pass the measured load_seconds (otherwise it is recorded as None).
    """
    import whisper

    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(source)
    if task not in ("transcribe", "translate"):
        raise ValueError("task must be 'transcribe' or 'translate'")

    if model is None:
        t0 = time.perf_counter()
        model = whisper.load_model(model_name, device=device)
        load_seconds = time.perf_counter() - t0

    settings = {"language": language, "task": task, "temperature": temperature,
                "fp16": device != "cpu", "verbose": False}
    t1 = time.perf_counter()
    result = model.transcribe(str(source), **settings)
    inference_seconds = time.perf_counter() - t1

    text = result.get("text", "").strip()
    if not text or not result.get("segments"):
        print("WARNING: empty or partial transcript - treat as a failed run, not a negative finding.",
              file=sys.stderr)

    duration = audio_duration_seconds(source)
    out = new_run_dir(out_root, label=model_name)
    (out / "transcript_raw.txt").write_text(text + "\n", encoding="utf-8")
    (out / "whisper_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    meta = {
        "input_coded_id": coded_id or source.stem,
        "input_sha256": sha256_of(source),
        "audio_duration_seconds": duration,
        "model": model_name,
        "decoding": settings,
        "detected_or_specified_language": result.get("language"),
        "model_load_seconds": None if load_seconds is None else round(load_seconds, 3),
        "inference_seconds": round(inference_seconds, 3),
        "real_time_factor": round(inference_seconds / duration, 4) if duration else None,
        "n_segments": len(result.get("segments", [])),
        "environment": environment_record(device),
        "run_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    return out, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", help="path to the input audio file")
    ap.add_argument("--model", default="small", help="Whisper model or checkpoint (default: small)")
    ap.add_argument("--language", default="en", help="spoken language code; use None for auto-detection")
    ap.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--out", default="transcripts_raw", help="root folder for run directories")
    ap.add_argument("--coded-id", default=None, help="non-identifying ID to record instead of the file name")
    a = ap.parse_args()
    language = None if str(a.language).lower() == "none" else a.language
    out, meta = transcribe(a.audio, a.model, language, a.task, a.device, a.out, coded_id=a.coded_id)
    print(f"Saved run to {out}")
    print(f"inference {meta['inference_seconds']} s | RTF {meta['real_time_factor']}")


if __name__ == "__main__":
    main()
