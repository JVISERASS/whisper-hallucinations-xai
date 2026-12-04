"""Selección de palabras objetivo para las explicaciones."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.labeling import align


def select_targets(words: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Palabras objetivo con columna `role` ∈ {hallucinated, twin, real_clean} y `twin_word_idx`.

    Gemela de una palabra alucinada = la palabra real con la que queda alineada (match) al alinear
    la secuencia alucinada contra la secuencia de palabras reales del mismo transcript. Así una
    palabra repetida dentro de la frase ("de") se empareja con su aparición correspondiente.
    """
    out = []
    hall = words[(words.label == "hallucinated") & (words.condition != "clean")]
    for (clip, cond), h in hall.groupby(["clip_id", "condition"]):
        tr = words[(words.clip_id == clip) & (words.condition == cond)]
        real = tr[tr.label == "real"].sort_values("word_idx")
        h = h.sort_values("word_idx")
        twin_of = {}
        for op, i, j in align(list(real.word), list(h.word)):
            if op == "match":
                twin_of[j] = i
        for j, r in enumerate(h.itertuples(index=False)):
            row = r._asdict()
            if j in twin_of:
                tw = real.iloc[twin_of[j]].to_dict()
                out.append(dict(row, role="hallucinated", twin_word_idx=int(tw["word_idx"])))
                out.append(dict(tw, role="twin", twin_word_idx=int(r.word_idx)))
            else:
                out.append(dict(row, role="hallucinated", twin_word_idx=-1))
    clean = words[(words.condition == "clean") & (words.label == "real")]
    for _, g in clean.groupby("clip_id"):
        pick = g.iloc[rng.choice(len(g), size=min(3, len(g)), replace=False)]
        for r in pick.itertuples(index=False):
            out.append(dict(r._asdict(), role="real_clean", twin_word_idx=-1))
    df = pd.DataFrame(out)
    return df.drop_duplicates(["clip_id", "condition", "word_idx", "role"]).reset_index(drop=True)
