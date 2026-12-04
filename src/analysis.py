"""Análisis compartidos sobre las salidas de scripts/run_explanations.py (una sola implementación)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.labeling import align

N_PROMPT = 4  # SOT, idioma, tarea, notimestamps
FRAMES_PER_WIN = 100  # 1 s


def twin_pairs(tok: pd.DataFrame):
    """Itera (fila alucinada, fila gemela) para cada token alucinado con gemela."""
    tw = tok[tok.role == "twin"].set_index(["clip_id", "condition", "word_idx", "tok_offset"])
    for r in tok[(tok.role == "hallucinated") & (tok.twin_word_idx >= 0)].itertuples():
        key = (r.clip_id, r.condition, r.twin_word_idx, r.tok_offset)
        if key in tw.index:
            yield r, tw.loc[key]


def copy_signature(tok: pd.DataFrame, maps) -> tuple[np.ndarray, np.ndarray]:
    """Fracción de |Δ| de la oclusión de texto en la gemela y su token previo (prompt excluido, B6), y su azar 2/L."""
    frac, chance = [], []
    for r, q in twin_pairs(tok):
        p = int(q.tok_pos)
        t = np.abs(np.asarray(maps[f"{r.clip_id}|{r.condition}|{r.tok_pos}|txt"])).copy()
        t[:N_PROMPT] = 0
        n_ctx = len(t) - N_PROMPT
        if t.sum() > 0 and p < len(t) and n_ctx > 0:
            frac.append(t[max(0, p - 1): p + 1].sum() / t.sum())
            chance.append(2 / n_ctx)
    return np.array(frac), np.array(chance)


def relisten(tok: pd.DataFrame, maps) -> tuple[np.ndarray, np.ndarray]:
    """¿El segundo de mayor oclusión dentro de la voz [speech_f0, speech_f1) coincide entre alucinada y gemela? (C4)"""
    hit, chance = [], []
    for r, q in twin_pairs(tok):
        w0 = int(r.speech_f0) // FRAMES_PER_WIN
        w1 = int(np.ceil(r.speech_f1 / FRAMES_PER_WIN))
        oh = np.asarray(maps[f"{r.clip_id}|{r.condition}|{r.tok_pos}|occ"])[w0:w1]
        ot = np.asarray(maps[f"{r.clip_id}|{r.condition}|{int(q.tok_pos)}|occ"])[w0:w1]
        if len(oh) == 0:
            continue
        hit.append(bool(np.argmax(oh) == np.argmax(ot)))
        chance.append(1 / len(oh))
    return np.array(hit), np.array(chance)


def completeness_rate(g: pd.DataFrame, tol: float = 0.05) -> float:
    """Fracción de tokens CON IG calculado que cumplen completitud (los no muestreados por C3 no cuentan)."""
    v = g.ig_completeness_err.dropna()
    return float((v < tol).mean()) if len(v) else float("nan")


def event_typology(words: pd.DataFrame, min_copy: float = 0.5) -> pd.DataFrame:
    """Un evento = (clip, condición) con palabras alucinadas. `copia` si ≥ min_copy de sus palabras se alinean
    (Levenshtein) con las palabras reales del mismo transcript; si no, `nuevo` (exploratorio)."""
    rows = []
    for (clip, cond), g in words.groupby(["clip_id", "condition"], sort=False):
        g = g.sort_values("word_idx")
        h = g[g.label == "hallucinated"]
        if h.empty:
            continue
        matched = sum(op == "match" for op, _, _ in align(list(g[g.label == "real"].word), list(h.word)))
        frac = matched / len(h)
        rows.append(dict(clip_id=clip, condition=cond, n_words=len(h), copy_frac=frac,
                         type="copia" if frac >= min_copy else "nuevo", audio_share=float(h.audio_share.median()),
                         text=" ".join(h.word)))
    return pd.DataFrame(rows)
