"""Offline tests for the scoring and checksum utilities (no model download needed).

Run:  python -m unittest test_utilities.py -v
These tests check software correctness only; they say nothing about ASR accuracy.
"""
import hashlib
import tempfile
import unittest
from pathlib import Path

from score_transcript import normalize, score


class TestNormalize(unittest.TestCase):
    def test_case_punctuation_and_apostrophes(self):
        self.assertEqual(normalize("I’m HERE, now."), ["i'm", "here", "now"])

    def test_keep_case(self):
        self.assertEqual(normalize("Hello World", lowercase=False), ["Hello", "World"])


class TestWER(unittest.TestCase):
    def test_identical(self):
        r = score("the cat sat", "The cat sat.")
        self.assertEqual(r["wer"], 0.0)
        self.assertEqual(r["hits"], 3)

    def test_substitution(self):
        r = score("as i delve into", "as i develop into")
        self.assertEqual((r["substitutions"], r["deletions"], r["insertions"]), (1, 0, 0))
        self.assertAlmostEqual(r["wer"], 0.25)

    def test_deletion(self):
        r = score("and in an intersection", "and an intersection")
        self.assertEqual((r["substitutions"], r["deletions"], r["insertions"]), (0, 1, 0))
        self.assertAlmostEqual(r["wer"], 0.25)

    def test_insertion(self):
        r = score("a b", "a x b")
        self.assertEqual((r["substitutions"], r["deletions"], r["insertions"]), (0, 0, 1))
        self.assertAlmostEqual(r["wer"], 0.5)

    def test_contraction_counts_as_error(self):
        # "I am" vs "I'm": 1 substitution + 1 deletion under the default convention
        r = score("i am motivated", "i'm motivated")
        self.assertEqual(r["substitutions"] + r["deletions"] + r["insertions"], 2)

    def test_empty_reference_is_undefined(self):
        r = score("", "words inserted during silence")
        self.assertIsNone(r["wer"])
        self.assertEqual(r["insertions"], 4)


class TestChecksum(unittest.TestCase):
    def test_sha256_matches_hashlib(self):
        try:
            from transcribe_local import sha256_of
        except ImportError:
            self.skipTest("transcribe_local not importable")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.bin"
            p.write_bytes(b"abc" * 1000)
            self.assertEqual(sha256_of(p), hashlib.sha256(b"abc" * 1000).hexdigest())


if __name__ == "__main__":
    unittest.main()
