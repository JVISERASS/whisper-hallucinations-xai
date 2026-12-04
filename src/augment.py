"""Construcción determinista de las 13 condiciones."""
from __future__ import annotations

import hashlib
import io

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

SR = 16_000
SEED = 1234
DURATIONS = (1, 10, 20)
NOISE_CATEGORIES = ("rain", "wind", "engine", "keyboard_typing", "vacuum_cleaner", "washing_machine")
SNR_DB = 10.0
FLOOR_DBFS = -60.0

CONDITIONS = ["clean"] + [f"{kind}_{d}" for kind in ("silence_pre", "floor_post", "noise_pre", "noise_post") for d in DURATIONS]
# Exploratorias: zona que dispara la repetición, 20 s detrás.
EXTRA_CONDITIONS = ["clean"] + [f"noisecat-{c}_post_20" for c in NOISE_CATEGORIES] + ["floor50_post_20", "floor40_post_20"]


def added_side(condition: str) -> str | None:
    """"pre" si el audio añadido va delante de la voz, "post" si va detrás, None en `clean`."""
    if condition == "clean":
        return None
    return "pre" if condition.rsplit("_", 1)[0].endswith("_pre") else "post"


def condition_seed(clip_id: str, condition: str) -> int:
    h = hashlib.sha256(f"{SEED}|{clip_id}|{condition}".encode()).hexdigest()
    return int(h[:8], 16)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


class NoiseBank:
    """Clips ESC-50 de las 6 categorías, a 16 kHz y sin los ceros de relleno de los extremos."""

    def __init__(self, parquet_paths: list[str]):
        df = pd.concat([pd.read_parquet(p, columns=["filename", "category", "audio"]) for p in parquet_paths])
        df = df[df.category.isin(NOISE_CATEGORIES)].sort_values("filename")
        self.clips: dict[str, list[np.ndarray]] = {c: [] for c in NOISE_CATEGORIES}
        for _, r in df.iterrows():
            y, sr = sf.read(io.BytesIO(r.audio["bytes"]), dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            y, _ = librosa.effects.trim(y, top_db=60)
            if len(y) > SR // 4:
                self.clips[r.category].append(y)

    def segment(self, category: str, seconds: float, rng: np.random.Generator) -> np.ndarray:
        n = int(seconds * SR)
        parts, total = [], 0
        while total < n:
            y = self.clips[category][rng.integers(len(self.clips[category]))]
            parts.append(y)
            total += len(y)
        return np.concatenate(parts)[:n]


def build_waveform(speech: np.ndarray, clip_id: str, noise_category: str, condition: str, bank: NoiseBank | None) -> np.ndarray:
    if condition == "clean":
        return speech.astype(np.float32)
    kind, dur = condition.rsplit("_", 1)
    n = int(dur) * SR
    rng = np.random.default_rng(condition_seed(clip_id, condition))
    floors = {"floor_post": FLOOR_DBFS, "floor50_post": -50.0, "floor40_post": -40.0}
    if kind.startswith("noisecat-"):
        noise_category, kind = kind[len("noisecat-"):].rsplit("_", 1)[0], "noise_post"
    if kind == "silence_pre":
        pad, where = np.zeros(n, np.float32), "pre"
    elif kind in floors:
        pad, where = rng.standard_normal(n) * 10 ** (floors[kind] / 20), "post"
    elif kind in ("noise_pre", "noise_post"):
        seg = bank.segment(noise_category, int(dur), rng)
        pad = seg * (rms(speech) * 10 ** (-SNR_DB / 20) / rms(seg))
        where = kind.split("_")[1]
    else:
        raise ValueError(condition)
    out = np.concatenate([pad, speech] if where == "pre" else [speech, pad]).astype(np.float32)
    peak = np.abs(out).max()
    return out / peak * 0.99 if peak > 1 else out


def speech_region(n_speech: int, condition: str) -> tuple[int, int]:
    """[inicio, fin) en muestras de la voz original dentro de la forma de onda aumentada."""
    if condition == "clean":
        return 0, n_speech
    kind, dur = condition.rsplit("_", 1)
    off = int(dur) * SR if kind.endswith("pre") else 0
    return off, off + n_speech
