"""Detector de alucinaciones por palabra: carga de palabras con sus puntuaciones y reglas.

Puntuaciones (marcar la palabra si cae por debajo de τ):
  - audio_share  : Shapley 2 jugadores, primer token de la palabra (XAI)
  - token_logprob: log-prob del primer token (baseline de confianza)
  - repeat3      : (exploratorio) 0 si la palabra cierra un 3-grama ya visto en el transcript
  - whisper_rule : regla oficial por segmento (no_speech_prob > 0.6 y avg_logprob < −1 ⇒ descartar todo)
  - borde (C5)   : audio_share < τ sólo en el prefijo/sufijo contiguo del transcript (edge_run_flags)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
EDGE_K = 5  # ventana de la mediana móvil de la regla de borde (C5)
EDGE_K_CANDIDATES = (1, 3, 5)  # comparados en dev (C5); el informe usa EDGE_K

# Filas de la tabla del detector: clave estable → nombre en el informe.
ROWS = {
    "sin_filtro": "No filter",
    "audio_share": "Low audio share (XAI)",
    "token_logprob": "Low token log-prob",
    "edge": "Low audio share at the edge (XAI)",
    "whisper_rule": "Whisper's own silence rule",
    "repeat3": "Repeated 3-gram (exploratory)",
    "audio_share_or_repeat3": "Audio share or 3-gram (exploratory)",
}


def transcripts(w: pd.DataFrame):
    """Itera (índices posicionales, grupo) por transcript, con las palabras en orden."""
    for _, g in w.groupby(["clip_id", "condition"], sort=False):
        g = g.sort_values("word_idx")
        yield w.index.get_indexer(g.index), g


def load_words(split: str, tag: str, extra: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Palabras etiquetadas + audio share (Shapley de todos los tokens) + puntuaciones de los baselines."""
    name = f"{split}{'_extra' if extra else ''}{tag}"
    w = pd.read_parquet(PROC / f"words_{name}.parquet")
    t = pd.read_parquet(PROC / f"transcripts_{name}.parquet")
    sh = pd.read_parquet(ROOT / "results" / "shapley" / f"{name}.parquet")
    w = w.merge(sh.rename(columns={"tok_pos": "tok_start"})[["clip_id", "condition", "tok_start", "audio_share"]],
                on=["clip_id", "condition", "tok_start"], how="left")
    w = w.merge(t[["clip_id", "condition", "no_speech_prob", "avg_logprob"]], on=["clip_id", "condition"])
    w["token_logprob"] = w.first_token_logprob
    w["whisper_rule"] = ~((w.no_speech_prob > 0.6) & (w.avg_logprob < -1.0))  # True = se conserva
    w["repeat3"] = repeat_flags(w)
    return w, t


def repeat_flags(w: pd.DataFrame) -> np.ndarray:
    """1 si la palabra no cierra un 3-grama ya visto antes en el mismo transcript; 0 si lo cierra (⇒ marcar)."""
    out = np.ones(len(w))
    for pos, g in transcripts(w):
        seen, words = set(), list(g.word)
        for i in range(2, len(words)):
            tri = tuple(words[i - 2 : i + 1])
            if tri in seen:
                out[pos[i]] = 0
            seen.add(tri)
    return out


def edge_run_flags(share: np.ndarray, tau: float, k: int = EDGE_K) -> np.ndarray:
    """Marca el sufijo y el prefijo máximos donde la mediana móvil (ventana k, centrada) del audio share < τ.

    Las palabras sin audio share (NaN) cuentan como respaldadas por el audio.
    """
    s = pd.Series(np.asarray(share, float)).fillna(1.0)
    low = (s.rolling(k, center=True, min_periods=1).median() < tau).to_numpy()
    flag = np.zeros(len(low), bool)
    head = int(np.argmin(low)) if not low.all() else len(low)
    tail = int(np.argmin(low[::-1])) if not low.all() else len(low)
    flag[:head] = True
    flag[len(low) - tail:] = True
    return flag


def relative_share_ratio(words: list[str], share: np.ndarray, tau: float, rho: float) -> np.ndarray:
    """Regla de borde relativa: audio share de cada palabra dividido por su referencia.

    Referencia = ρ × audio share de su primera aparición «respaldada» anterior (misma palabra y misma palabra previa,
    con audio share ≥ τ), o τ si no la tiene. Una palabra es *baja* si el cociente < 1; se pasa a `edge_run_flags`
    con τ = 1. Así una repetición real (que se oye casi tanto como la primera vez) no cae, y una copia alucinada sí.
    """
    share = np.asarray(share, float)
    ratio = np.full(len(share), np.nan)
    supported: dict[tuple, float] = {}
    for i, w in enumerate(words):
        if np.isnan(share[i]):
            continue
        key = (words[i - 1] if i else None, w)
        ratio[i] = share[i] / (rho * supported[key] if key in supported else tau)
        if share[i] >= tau and key not in supported:
            supported[key] = share[i]
    return ratio


def relative_edge_flags(w: pd.DataFrame, tau: float, rho: float, k: int = EDGE_K) -> np.ndarray:
    """Regla de borde relativa (F1) aplicada transcript a transcript."""
    flag = np.zeros(len(w), bool)
    for pos, g in transcripts(w):
        flag[pos] = edge_run_flags(relative_share_ratio(list(g.word), g.audio_share.values, tau, rho), 1.0, k)
    return flag


def edge_flags(w: pd.DataFrame, tau: float, k: int = EDGE_K) -> np.ndarray:
    """Regla de borde (C5) aplicada transcript a transcript."""
    flag = np.zeros(len(w), bool)
    for pos, g in transcripts(w):
        flag[pos] = edge_run_flags(g.audio_share.values, tau, k)
    return flag
