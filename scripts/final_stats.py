"""Contraste de H1 y H2. Mismo código para dev y test.

H1 (inferencia principal, B4): AUROC del audio share (primer token; bajo ⇒ alucinada) con IC 95 %
    bootstrap agrupado por clip; H1 se acepta si la cota inferior > 0.5.
    (i) alucinada vs gemela (B5, emparejada); (ii) alucinada vs todas las palabras reales.
    Se reporta también el Mann-Whitney unilateral (optimista: pseudo-replicación).
H2: recall del detector audio share vs log-prob con los umbrales de dev (≤ 5 % reales marcadas);
    IC 95 % bootstrap por clip de la diferencia de recall.
Sensibilidad: H1 repetido excluyendo las condiciones con audio delante (`*_pre_*`), donde la
    etiqueta temporal de una repetición exacta es ambigua.
Tipología (exploratoria, C7): eventos de copia frente a contenido nuevo, y eventos con frases de cierre.

Uso:
    python scripts/final_stats.py --split dev
    OPEN_TEST=1 python scripts/final_stats.py --split test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis import event_typology  # noqa: E402
from src.augment import added_side  # noqa: E402
from src.detection import load_words  # noqa: E402
from src.splits import require_split  # noqa: E402
from src.stats import auroc_ci, clustered_bootstrap  # noqa: E402


CLOSING = r"gracias|suscr[ií]b|subt[ií]tul|amara|pr[oó]ximo v[ií]deo"  # frases de cierre tipo outro


def h1(df: pd.DataFrame, label: str) -> dict:
    y = df.is_hall
    v, lo, hi = auroc_ci(df, y, "audio_share")
    lp, lplo, lphi = auroc_ci(df, y, "token_logprob")
    mw = mannwhitneyu(df[y].audio_share, df[~y].audio_share, alternative="less")
    return dict(comparison=label, n_hall=int(y.sum()), n_ref=int((~y).sum()), n_clips=int(df.clip_id.nunique()),
                auroc=v, ci=[lo, hi], accepted=bool(lo > 0.5), auroc_logprob=lp, ci_logprob=[lplo, lphi],
                mannwhitney_p=float(mw.pvalue))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="_large-v3")
    a = ap.parse_args()
    require_split(a.split)
    res = {"split": a.split}

    # --- H1 (i): emparejada, desde las explicaciones ---
    tok = pd.read_parquet(ROOT / "results" / "explanations" / f"{a.split}{a.tag}" / "tokens.parquet")
    f = tok[tok.is_first_token & tok.role.isin(["hallucinated", "twin"])].assign(is_hall=lambda d: d.role == "hallucinated")
    res["H1_twin"] = h1(f, "alucinada vs gemela")
    post = f[f.condition.map(added_side) != "pre"]
    res["H1_twin_sin_pre"] = h1(post, "alucinada vs gemela, sin audio delante (C6)")

    # --- H1 (ii) y H2: todas las palabras, desde Shapley sobre todos los tokens ---
    w_all, _ = load_words(a.split, a.tag)
    w = w_all
    w = w[w.label.isin(["real", "hallucinated"])].assign(is_hall=lambda d: d.label == "hallucinated")
    res["H1_all"] = h1(w, "alucinada vs todas las reales")

    th = json.loads((ROOT / "results" / "detector" / f"thresholds{a.tag}.json").read_text())

    def recall_diff(d: pd.DataFrame) -> float:
        h = d[d.is_hall]
        return float((h.audio_share < th["audio_share"]).mean() - (h.token_logprob < th["token_logprob"]).mean()) if len(h) else np.nan

    v, lo, hi = clustered_bootstrap(w, recall_diff)
    h = w[w.is_hall]
    r = w[~w.is_hall]
    res["H2"] = dict(
        recall_audio_share=float((h.audio_share < th["audio_share"]).mean()),
        recall_logprob=float((h.token_logprob < th["token_logprob"]).mean()),
        real_flagged_audio_share=float((r.audio_share < th["audio_share"]).mean()),
        real_flagged_logprob=float((r.token_logprob < th["token_logprob"]).mean()),
        recall_diff=v, ci=[lo, hi], accepted=bool(lo > 0), thresholds=th,
    )
    out = ROOT / "results" / "final"
    out.mkdir(parents=True, exist_ok=True)

    # --- Tipología de eventos (exploratoria, C7) ---
    ev = event_typology(w_all)
    ev["closing"] = ev.text.str.contains(CLOSING, regex=True)
    ev.to_csv(out / f"events_{a.split}{a.tag}.csv", index=False)
    res["typology"] = {typ: dict(events=int((ev.type == typ).sum()), words=int(ev[ev.type == typ].n_words.sum()),
                                 audio_share_median=float(ev[ev.type == typ].audio_share.median()))
                       for typ in ("copia", "nuevo")}
    res["typology"]["closing_events"] = int(ev.closing.sum())
    (out / f"{a.split}{a.tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    print(json.dumps(res, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
