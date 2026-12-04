"""Veredictos de los sanity checks → results/sanity/<run>/verdicts.json + report/scorecard.tex.

A1  pasa si, con todo el decoder randomizado (etapa all+embeddings), median ρ(original, randomizado) −
    median ρ(original, energía) < 0 con IC 95 % bootstrap por clip; falla si > 0; inconcluso si el IC contiene 0.
A2  por modo y por referencia (aleatorio, energía): ganancia de deletion = AUC_ref − AUC_método (> 0 mejor),
    ganancia de insertion = AUC_método − AUC_ref (> 0 mejor), cada una con IC 95 % por clip.
    fiel = las 4 ganancias con IC > 0; parcial = las 2 de aleatorio con IC > 0; no fiel = resto.
A3  completitud de IG < 5 % en ≥ 95 % de los tokens de dev con IG.
A4  estabilidad (ρ mediana ≥ 0.7) entre baselines y entre modelos; etiqueta: fiable = A1 pasa y A2 fiel;
    usar con cautela = A1 pasa y A2 parcial, o A1 inconcluso y A2 fiel; no fiable = resto.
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
from src.analysis import completeness_rate  # noqa: E402
from src.stats import clustered_bootstrap  # noqa: E402
from src.report_text import en  # noqa: E402

METHODS = {"ig": "IG (audio only)", "occlusion": "Occlusion (1\\,s)", "attention": "Cross-attention"}
A1_COL = {"ig": ("rho_ig", "rho_ig_energy"), "occlusion": ("rho_occ", "rho_occ_energy"),
          "attention": ("rho_attn", "rho_attn_energy")}


def ci_verdict(lo: float, hi: float, good_if_negative: bool) -> str:
    if good_if_negative:
        return "pasa" if hi < 0 else ("falla" if lo > 0 else "inconcluso")
    return "pasa" if lo > 0 else ("falla" if hi < 0 else "inconcluso")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="dev_large-v3")
    a = ap.parse_args()
    s = ROOT / "results" / "sanity" / a.run
    v: dict = {"A1": {}, "A2": {}, "A3": {}, "A4": {}}

    c = pd.read_parquet(s / "cascading_randomization.parquet")
    last = c[c.stage == "all+embeddings"]
    for meth, (col, ref) in A1_COL.items():
        if col not in last:
            continue
        est, lo, hi = clustered_bootstrap(last, lambda d, col=col, ref=ref: float(d[col].median() - d[ref].median()))
        v["A1"][meth] = dict(rho_randomized=float(last[col].median()), rho_energy=float(last[ref].median()),
                             diff=est, ci=[lo, hi], verdict=ci_verdict(lo, hi, good_if_negative=True))

    di = pd.read_parquet(s / "deletion_insertion.parquet")
    di = di[di.informative].copy()
    di["m"] = di.method.str.replace(r"random\d+", "random", regex=True)
    v["A2"]["n_informative_tokens"] = int(di.groupby(["clip_id", "condition", "tok_pos"]).ngroups)
    for meth in METHODS:
        gains = {}
        for ref in ("random", "energy"):
            for mode in ("deletion", "insertion"):
                def gain(d, meth=meth, ref=ref, mode=mode):
                    g = d[d["mode"] == mode].groupby("m").auc.median()
                    return float(g[ref] - g[meth]) if mode == "deletion" else float(g[meth] - g[ref])
                est, lo, hi = clustered_bootstrap(di, gain)
                gains[f"{mode}_vs_{ref}"] = dict(gain=est, ci=[lo, hi], beats=bool(lo > 0))
        rnd = gains["deletion_vs_random"]["beats"] and gains["insertion_vs_random"]["beats"]
        eng = gains["deletion_vs_energy"]["beats"] and gains["insertion_vs_energy"]["beats"]
        v["A2"][meth] = dict(gains=gains, verdict="fiel" if (rnd and eng) else ("parcial" if rnd else "no fiel"),
                             auc_deletion=float(di[(di.m == meth) & (di["mode"] == "deletion")].auc.median()),
                             auc_insertion=float(di[(di.m == meth) & (di["mode"] == "insertion")].auc.median()))
    for ctrl in ("energy", "random"):
        v["A2"][ctrl] = dict(auc_deletion=float(di[(di.m == ctrl) & (di["mode"] == "deletion")].auc.median()),
                             auc_insertion=float(di[(di.m == ctrl) & (di["mode"] == "insertion")].auc.median()))

    tok = pd.read_parquet(ROOT / "results" / "explanations" / a.run / "tokens.parquet")
    rate = completeness_rate(tok[tok.is_first_token])
    v["A3"] = dict(rate_all=rate, passes=bool(rate >= 0.95),
                   by_role={r: completeness_rate(g) for r, g in tok[tok.is_first_token].groupby("role")})

    stab = {}
    if (s / "stability_baseline.parquet").exists():
        sb = pd.read_parquet(s / "stability_baseline.parquet")
        stab["ig_baseline"] = float(sb.rho_ig_baseline.median())
        stab["occlusion_baseline"] = float(sb.rho_occ_baseline.median())
    if (s / "stability_model.parquet").exists():
        sm = pd.read_parquet(s / "stability_model.parquet")
        if len(sm):
            stab.update(ig_model=float(sm.rho_ig_model.median()), occlusion_model=float(sm.rho_occ_model.median()),
                        attention_model=float(sm.rho_attn_model.median()), n_model=int(len(sm)))
    v["A4"]["stability"] = stab
    labels = {}
    for meth in METHODS:
        a1 = v["A1"].get(meth, {}).get("verdict", "n/a")
        a2 = v["A2"][meth]["verdict"]
        if a1 == "pasa" and a2 == "fiel":
            labels[meth] = "fiable (en esta auditoría)"
        elif (a1 == "pasa" and a2 == "parcial") or (a1 == "inconcluso" and a2 == "fiel"):
            labels[meth] = "usar con cautela"
        else:
            labels[meth] = "no fiable"
    v["A4"]["labels"] = labels
    (s / "verdicts.json").write_text(json.dumps(v, indent=2, ensure_ascii=False))

    def st(key):
        x = stab.get(key)
        # truncado (no redondeado): 0.698 no debe leerse como 0.70 frente al umbral 0.7
        return "--" if x is None or not np.isfinite(x) else f"{np.floor(x * 100) / 100:.2f}{'' if x >= 0.7 else '$^\\dagger$'}"

    lines = ["\\begin{tabular}{lcccccccl}", "\\toprule",
             "Method & Randomisation ($\\rho$ rand. / energy) & Del.$\\downarrow$ & Ins.$\\uparrow$ & Faithfulness & Completeness & Stab. baseline & "
             "Stab. model & Label \\\\", "\\midrule"]
    stab_key = {"ig": ("ig_baseline", "ig_model"), "occlusion": ("occlusion_baseline", "occlusion_model"),
                "attention": (None, "attention_model")}
    a3s = f"{'pass' if v['A3']['passes'] else 'fail'} ({100 * v['A3']['rate_all']:.0f}\\,\\%)"
    for meth, name in METHODS.items():
        a1 = v["A1"].get(meth)
        a1s = f"{en(a1['verdict'])} ({a1['rho_randomized']:.2f} / {a1['rho_energy']:.2f})" if a1 else "--"
        a2 = v["A2"][meth]
        b, mo = stab_key[meth]
        lines.append(f"{name} & {a1s} & {a2['auc_deletion']:.2f} & {a2['auc_insertion']:.2f} & {en(a2['verdict'])} & {a3s if meth == 'ig' else 'n/a'} & "
                     f"{st(b) if b else 'n/a'} & {st(mo)} & {en(labels[meth])} \\\\")
    for ctrl, name in (("energy", "Energy (control)"), ("random", "Random (control)")):
        lines.append(f"{name} & -- & {v['A2'][ctrl]['auc_deletion']:.2f} & {v['A2'][ctrl]['auc_insertion']:.2f} & "
                     "-- & -- & -- & -- & control \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "report" / "scorecard.tex").write_text("\n".join(lines))
    print(json.dumps({k: v[k] for k in ("A1", "A3", "A4")}, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
