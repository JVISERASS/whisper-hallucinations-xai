"""Paso 7: detector de alucinaciones por palabra.

Puntuaciones y reglas en src/detection.py. τ se fija en dev: máximo recall con ≤ 5 % de palabras reales marcadas.
En test se usan los τ congelados. `fit` además compara la ventana k de la regla de borde (C5) en dev.

Uso:
    python scripts/detector.py fit --split dev
    OPEN_TEST=1 python scripts/detector.py eval --split test   # sólo al final
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detection import EDGE_K, EDGE_K_CANDIDATES, PROC, edge_flags, load_words  # noqa: E402
from src.labeling import align, normalize  # noqa: E402
from src.splits import require_split  # noqa: E402

OUT = ROOT / "results" / "detector"
BUDGET = 0.05
SCORES = ["audio_share", "token_logprob"]


def fit_threshold(score: np.ndarray, is_hall: np.ndarray, budget: float = BUDGET) -> float:
    real = np.sort(score[~is_hall])
    # marcar si score < τ ⇒ τ = cuantil `budget` de las reales (como mucho budget de reales marcadas)
    return float(real[int(np.floor(budget * len(real)))]) if len(real) else -np.inf


def evaluate(w: pd.DataFrame, refs: dict, flag: np.ndarray) -> dict:
    lab = w.label.values
    hall, real = lab == "hallucinated", lab == "real"
    tp = (flag & hall).sum()
    kept = w[~flag]
    errs = n_ref = 0
    for (clip, cond), g in w.groupby(["clip_id", "condition"]):
        hyp = list(kept[(kept.clip_id == clip) & (kept.condition == cond)].word)
        ref = normalize(refs[clip])
        errs += sum(op != "match" for op, _, _ in align(ref, hyp))
        n_ref += len(ref)
    return dict(
        recall=tp / max(1, hall.sum()), precision=tp / max(1, flag.sum()),
        real_flagged=(flag & real).sum() / max(1, real.sum()),
        halluc_remaining=int((~flag & hall).sum()), halluc_before=int(hall.sum()), wer=errs / n_ref,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "eval"])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="_large-v3")
    a = ap.parse_args()
    require_split(a.split)
    OUT.mkdir(parents=True, exist_ok=True)
    w, _ = load_words(a.split, a.tag)
    refs = pd.read_parquet(PROC / "clips.parquet").set_index("clip_id").reference.to_dict()
    lab = w[w.label.isin(["real", "hallucinated"])]
    is_hall = (lab.label == "hallucinated").values
    th_path = OUT / f"thresholds{a.tag}.json"
    if a.cmd == "fit":
        assert a.split == "dev"
        th = {s: fit_threshold(lab[s].values, is_hall) for s in SCORES}
        th_path.write_text(json.dumps(th, indent=2))
    else:
        th = json.loads(th_path.read_text())
    as_flag = (w.audio_share < th["audio_share"]).values
    flags = {
        "sin_filtro": np.zeros(len(w), bool),
        "audio_share": as_flag,
        "token_logprob": (w.token_logprob < th["token_logprob"]).values,
        "edge": edge_flags(w, th["audio_share"]),
        "whisper_rule": ~w.whisper_rule.values,
        "repeat3": (w.repeat3 < 0.5).values,
        "audio_share_or_repeat3": as_flag | (w.repeat3 < 0.5).values,
    }
    res = {k: evaluate(w, refs, f) for k, f in flags.items()}
    if a.cmd == "fit":  # elección de k de la regla de borde (C5), sólo en dev
        ks = pd.DataFrame({k: evaluate(w, refs, edge_flags(w, th["audio_share"], k)) for k in EDGE_K_CANDIDATES}).T
        ks.index.name = "k"
        print(f"regla de borde por k (elegido k={EDGE_K}):\n{ks.round(3).to_string()}")
        ks.to_csv(OUT / f"fit_edge_k_{a.split}{a.tag}.csv")
    df = pd.DataFrame(res).T
    print(df.round(3).to_string())
    df.to_csv(OUT / f"{a.cmd}_{a.split}{a.tag}.csv")


if __name__ == "__main__":
    main()
