"""Tests de la lógica de análisis de la fase 2 que pone números en el informe (F4b y F6)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase2_analysis import gap_insertions, split_word_flags  # noqa: E402


def test_gap_insertions_assigns_to_preceding_clip():
    refs = ["hola mundo", "adiós amigo"]
    assert gap_insertions(refs, "hola mundo gracias gracias adiós amigo") == [2, 0]
    assert gap_insertions(refs, "hola mundo adiós amigo y ya") == [0, 2]
    assert gap_insertions(refs, "hola mundo adiós amigo") == [0, 0]


def test_gap_insertions_ignores_insertions_before_first_aligned_word():
    assert gap_insertions(["hola mundo"], "eh hola mundo") == [0]


def _words(words, labels):
    return pd.DataFrame(dict(clip_id="c", condition="noise_post_20", word=words, label=labels))


def test_split_word_flags_marks_split_proper_noun():
    w = _words(["el", "señor", "don", "lapp", "llegó"], ["real", "real", "substitution", "hallucinated", "real"])
    flags = split_word_flags(w, pd.Series({"c": "el señor Dunlap llegó"}))
    assert flags.tolist() == [False, False, False, True, False]


def test_split_word_flags_ignores_real_copies_and_unrelated_insertions():
    w = _words(["el", "señor", "llegó", "el", "señor", "gracias"], ["real"] * 3 + ["hallucinated"] * 3)
    flags = split_word_flags(w, pd.Series({"c": "el señor Dunlap llegó"}))
    assert not flags.any()
