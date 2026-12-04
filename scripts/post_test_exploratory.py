"""Análisis exploratorios añadidos DESPUÉS de abrir test. No cambian umbrales ni reglas.

E1  H1 sin los bucles degenerados (eventos con > LOOP_WORDS palabras alucinadas).
E2  H1 agregado por evento: mediana del evento alucinado frente a la de su gemela (cada evento pesa lo mismo).
E3  Alarma por transcript: ¿alguna palabra marcada? TPR en transcripts con alucinación, FPR en el resto.
E4  Eventos y restos tras VAD que son palabras partidas (SPLIT_WORDS, identificadas a mano al inspeccionar los fallos).
E6  Confianza (prob. del primer token) de la 1.ª palabra de cada alucinación frente al resto de alucinadas y a las reales.
E7  Baselines más justos: log-prob con la misma regla de borde (C5) y el umbral de compresión del fallback de Whisper
    (gzip > 2.4, por transcript).

    python scripts/post_test_exploratory.py --split test
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detection import edge_flags, edge_run_flags, load_words, transcripts  # noqa: E402
from src.splits import require_split  # noqa: E402
from src.stats import auroc_ci  # noqa: E402

LOOP_WORDS = 100
SPLIT_WORDS = {"lapp", "lapid", "verbi"}  # «Dunlap» → «Don Lapp», «Verbigracia» → «Verbi Gracia»


def h1_pair_aurocs(df: pd.DataFrame) -> dict:
    out = {"n_hall": int(df.is_hall.sum()), "n_ref": int((~df.is_hall).sum())}
    for col in ("audio_share", "token_logprob"):
        v, lo, hi = auroc_ci(df, df.is_hall, col)
        out[col] = {"auroc": v, "ci": [lo, hi]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="_large-v3")
    a = ap.parse_args()
    require_split(a.split)
    th = json.loads((ROOT / "results" / "detector" / f"thresholds{a.tag}.json").read_text())  # congelados en dev
    res: dict = {"split": a.split, "loop_words": LOOP_WORDS}

    tok = pd.read_parquet(ROOT / "results" / "explanations" / f"{a.split}{a.tag}" / "tokens.parquet")
    f = tok[tok.is_first_token & tok.role.isin(["hallucinated", "twin"])].assign(is_hall=lambda d: d.role == "hallucinated")
    size = f[f.is_hall].groupby(["clip_id", "condition"]).size()
    loops = set(size[size > LOOP_WORDS].index)
    in_loop = pd.Series(list(zip(f.clip_id, f.condition)), index=f.index).isin(loops)
    res["n_loops"], res["loop_words_total"] = len(loops), int(size[size > LOOP_WORDS].sum())
    res["E1_sin_bucles"] = h1_pair_aurocs(f[~in_loop])
    ev = (f.groupby(["clip_id", "condition", "role"], as_index=False)[["audio_share", "token_logprob"]].median()
          .assign(is_hall=lambda d: d.role == "hallucinated"))
    res["E2_por_evento"] = h1_pair_aurocs(ev)

    w, trs = load_words(a.split, a.tag)
    flags = {"audio_share": w.audio_share < th["audio_share"], "token_logprob": w.token_logprob < th["token_logprob"],
             "edge": pd.Series(edge_flags(w, th["audio_share"]), index=w.index)}
    keys = [w.clip_id, w.condition]
    has_hall = (w.label == "hallucinated").groupby(keys).any()
    res["E3_alarma"] = {"n_with": int(has_hall.sum()), "n_without": int((~has_hall).sum())}
    for name, fl in flags.items():
        alarm = fl.groupby(keys).any()
        res["E3_alarma"][name] = {"tpr": float(alarm[has_hall].mean()), "fpr": float(alarm[~has_hall].mean())}

    ev_words = (w[w.label == "hallucinated"].groupby(["clip_id", "condition"]).word.agg(set))
    vad = pd.read_parquet(ROOT / "results" / "vad" / f"words_{a.split}{a.tag}.parquet")
    vad_hall = vad[vad.label == "hallucinated"].word
    res["E4_palabras_partidas"] = {"events": int(ev_words.map(lambda s: s <= SPLIT_WORDS).sum()),
                                   "vad_remaining": int(vad_hall.isin(SPLIT_WORDS).sum()), "vad_total": len(vad_hall)}

    hw = w[w.label == "hallucinated"].sort_values("word_idx")
    first = hw.groupby(["clip_id", "condition"]).head(1).index
    prob = np.exp(w.token_logprob)
    res["E6_confianza"] = {"first_hall": float(prob[first].median()), "rest_hall": float(prob[hw.index.difference(first)].median()),
                           "all_hall": float(prob[hw.index].median()), "real": float(prob[w.label == "real"].median()),
                           "substitution": float(prob[w.label == "substitution"].median()), "n_events": len(first)}

    lp_edge = np.zeros(len(w), bool)
    for pos, g in transcripts(w):
        lp_edge[pos] = edge_run_flags(g.token_logprob.values, th["token_logprob"])
    ev_ = w.label == "hallucinated"
    comp = {k: float(len(t.encode()) / len(zlib.compress(t.encode()))) for k, t in
            zip(zip(trs.clip_id, trs.condition), trs.text)}
    cr = pd.Series(comp)
    res["E7_baselines"] = {"edge_logprob": {"recall": float(lp_edge[ev_.values].mean()),
                                            "real_flagged": float(lp_edge[(w.label == "real").values].mean())},
                           "compression_2.4": {"events": int(cr[has_hall[has_hall].index].gt(2.4).sum()),
                                               "n_events": int(has_hall.sum()),
                                               "fpr": float(cr[has_hall[~has_hall].index].gt(2.4).mean())}}

    out = ROOT / "results" / "final" / f"exploratory_{a.split}{a.tag}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
