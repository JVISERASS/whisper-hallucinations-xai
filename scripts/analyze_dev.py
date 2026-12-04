"""Resumen de dev para decidir (go/no-go) y para el informe. Nunca lee test."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis import completeness_rate, copy_signature, relisten  # noqa: E402
from src.stats import auroc_ci  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="dev_large-v3")
    a = ap.parse_args()
    assert "test" not in a.run, "analyze_dev sólo lee dev"
    d = pd.read_parquet(ROOT / "results" / "explanations" / a.run / "tokens.parquet")
    maps = np.load(ROOT / "results" / "explanations" / a.run / "maps.npz")
    f = d[d.is_first_token]
    ev = f[f.role == "hallucinated"].groupby(["clip_id", "condition"]).ngroups
    print(f"tokens: {len(d)} | primeros tokens: {len(f)} | eventos: {ev} | clips con alucinación: "
          f"{f[f.role == 'hallucinated'].clip_id.nunique()}")

    print("\n== Audio share (Shapley), primer token: mediana [p25, p75]")
    for role, g in f.groupby("role"):
        print(f"  {role:13s} {g.audio_share.median():.3f} [{g.audio_share.quantile(.25):.3f}, {g.audio_share.quantile(.75):.3f}]  n={len(g)}")
    print("   todos los tokens:")
    for role, g in d.groupby("role"):
        print(f"  {role:13s} {g.audio_share.median():.3f}  n={len(g)}")

    print("\n== AUROC (IC 95 % bootstrap por clip): audio share bajo ⇒ alucinada")
    for ref in ("twin", "real_clean"):
        s = f[f.role.isin(["hallucinated", ref])]
        v, lo, hi = auroc_ci(s, s.role == "hallucinated", "audio_share")
        print(f"  alucinada vs {ref:10s}: {v:.3f} [{lo:.3f}, {hi:.3f}]")
        v, lo, hi = auroc_ci(s, s.role == "hallucinated", "token_logprob")
        print(f"     (baseline log-prob)   : {v:.3f} [{lo:.3f}, {hi:.3f}]")

    print("\n== Disparo + autocompletado: audio share por posición dentro de la copia alucinada")
    h = d[d.role == "hallucinated"].sort_values(["clip_id", "condition", "word_idx", "tok_pos"]).copy()
    h["pos_in_run"] = h.groupby(["clip_id", "condition"]).cumcount()
    for lo_, hi_ in ((0, 1), (1, 3), (3, 10), (10, 999)):
        g = h[(h.pos_in_run >= lo_) & (h.pos_in_run < hi_)]
        print(f"  tokens {lo_:>2}–{hi_ - 1:<3}: audio share mediana {g.audio_share.median():.3f}  n={len(g)}")

    print("\n== ¿Dónde mira el audio? fracción de IG (primer token) en la zona de voz")
    for role, g in f.groupby("role"):
        print(f"  {role:13s} {g.ig_in_speech.median():.3f}  completitud<5% (tokens con IG): {completeness_rate(g):.0%}")
    print("  oclusión: caída del logit tapando la voz / la zona añadida (mediana)")
    for role, g in f.groupby("role"):
        print(f"  {role:13s} voz {g.occ_speech.median():7.2f} | añadida {g.occ_added.median():7.2f}")

    print("\n== Firma de copia: fracción de la oclusión de texto (|Δ|) en el gemelo y su predecesor")
    frac, ch = copy_signature(d, maps)
    if len(frac):
        print(f"  mediana {np.median(frac):.3f} (azar 2/L, mediana {np.median(ch):.3f}), n={len(frac)}")

    print("\n== Re-escucha (exploratorio): ¿el segundo de audio que más pesa coincide con el de la gemela?")
    hit, ch = relisten(d, maps)
    if len(hit):
        print(f"  mismo segundo pico: {hit.mean():.1%} (azar {ch.mean():.1%}), n={len(hit)}")

if __name__ == "__main__":
    main()
