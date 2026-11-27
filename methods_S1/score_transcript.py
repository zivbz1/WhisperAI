"""Word error rate (WER) for one reference/hypothesis pair (Methods S1).

WER = (S + D + I) / N, where S, D and I are word substitutions, deletions and
insertions in a minimum-edit alignment and N is the number of reference words.
The same normalization is applied to both texts, and the settings are written
to the output so the score can be reproduced. A zero-word reference has an
undefined WER (reported as null); inserted words are still counted.

Example:
  python score_transcript.py reference.txt transcripts_raw/<run>/transcript_raw.txt \
      --out qc/wer_small.json
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

APOSTROPHES = "’‘ʼ"


def normalize(text, lowercase=True, remove_punctuation=True):
    """Return a list of word tokens after the stated normalization."""
    text = unicodedata.normalize("NFKC", text)
    for ch in APOSTROPHES:
        text = text.replace(ch, "'")
    if lowercase:
        text = text.lower()
    if remove_punctuation:
        # keep letters, digits, apostrophes inside words and whitespace
        text = re.sub(r"[^\w\s']", " ", text)
        text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    return text.split()


def align_counts(ref, hyp):
    """Minimum-edit alignment; returns substitutions, deletions, insertions, hits."""
    n, m = len(ref), len(hyp)
    # dp[i][j] = (cost, S, D, I)
    dp = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = (0, 0, 0, 0)
    for i in range(1, n + 1):
        c = dp[i - 1][0]
        dp[i][0] = (c[0] + 1, c[1], c[2] + 1, c[3])
    for j in range(1, m + 1):
        c = dp[0][j - 1]
        dp[0][j] = (c[0] + 1, c[1], c[2], c[3] + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                continue
            s = dp[i - 1][j - 1]; d = dp[i - 1][j]; ins = dp[i][j - 1]
            options = [(s[0] + 1, s[1] + 1, s[2], s[3]),
                       (d[0] + 1, d[1], d[2] + 1, d[3]),
                       (ins[0] + 1, ins[1], ins[2], ins[3] + 1)]
            dp[i][j] = min(options)
    cost, S, D, I = dp[n][m]
    hits = n - S - D
    return S, D, I, hits


def score(reference_text, hypothesis_text, lowercase=True, remove_punctuation=True):
    ref = normalize(reference_text, lowercase, remove_punctuation)
    hyp = normalize(hypothesis_text, lowercase, remove_punctuation)
    S, D, I, hits = align_counts(ref, hyp)
    N = len(ref)
    return {
        "wer": None if N == 0 else round((S + D + I) / N, 6),
        "substitutions": S, "deletions": D, "insertions": I, "hits": hits,
        "reference_words": N, "hypothesis_words": len(hyp),
        "normalization": {"unicode": "NFKC", "apostrophes_unified": True,
                          "lowercase": lowercase, "remove_punctuation": remove_punctuation,
                          "contractions": "kept as written (I'm and I am differ)"},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference", help="UTF-8 reference transcript prepared by listening")
    ap.add_argument("hypothesis", help="UTF-8 unedited ASR transcript")
    ap.add_argument("--keep-case", action="store_true", help="do not lowercase")
    ap.add_argument("--keep-punctuation", action="store_true", help="do not strip punctuation")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    a = ap.parse_args()
    res = score(Path(a.reference).read_text(encoding="utf-8"), Path(a.hypothesis).read_text(encoding="utf-8"),
                lowercase=not a.keep_case, remove_punctuation=not a.keep_punctuation)
    res["reference_file"] = Path(a.reference).name
    res["hypothesis_file"] = str(a.hypothesis)
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
