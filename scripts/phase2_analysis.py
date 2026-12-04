"""Fase 2: análisis en CPU de lo que produce scripts/phase2_gpu.py.

    OPEN_TEST=1 .venv/bin/python scripts/phase2_analysis.py [--root results/phase2]  → <root>/analysis.json

Cada bloque se salta si faltan sus datos (los pasos de GPU llegan por partes).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPEN_TEST", "1")

from src.detection import edge_flags, load_words, relative_edge_flags, relative_share_ratio, edge_run_flags  # noqa: E402
from src.stats import auroc_ci, clustered_bootstrap  # noqa: E402
from src.targets import select_targets  # noqa: E402
from scripts.final_stats import h1  # noqa: E402

RHOS = (0.3, 0.4, 0.5, 0.6, 0.7)
BUDGET = 0.05
TH = json.loads((ROOT / "results/detector/thresholds_large-v3.json").read_text())


def auroc_or_none(d: pd.DataFrame, positive: pd.Series, score: str) -> dict | None:
    """AUROC con IC agrupado por clip, o None si falta una de las dos clases."""
    if positive.sum() == 0 or (~positive).sum() == 0:
        return None
    v, lo, hi = auroc_ci(d, positive, score)
    return dict(auroc=v, ci=[lo, hi])


def jdump(x):
    return json.dumps(x, indent=1, ensure_ascii=False, default=lambda v: None if v is None else float(v))


# ---------------------------------------------------------------- F1
def both_copies(f1: pd.DataFrame) -> pd.DataFrame:
    """Transcripts de repetición real en los que Whisper escribe la 2.ª copia (≥ 80 % de las palabras)."""
    n2 = f1[f1.role == "copia_2"].groupby(["clip_id", "condition"]).size()
    nref = f1.groupby(["clip_id", "condition"]).n_ref.first()
    ok = (n2.reindex(nref.index, fill_value=0) >= 0.8 * nref)
    return ok.rename("both").reset_index()


def rep_flags(g: pd.DataFrame, rule: str, rho: float | None = None) -> np.ndarray:
    g = g.sort_values("word_idx")
    if rule == "edge":
        return edge_run_flags(g.audio_share.values, TH["audio_share"])
    return edge_run_flags(relative_share_ratio(list(g.word), g.audio_share.values, TH["audio_share"], rho), 1.0)


def rep_false_deletion(f1: pd.DataFrame, cond: str, rule: str, rho=None) -> float:
    """% de palabras de la 2.ª copia real marcadas, en los transcripts que escriben las dos copias."""
    d = f1[(f1.condition == cond) & f1.both]
    flagged = []
    for _, g in d.groupby("clip_id"):
        g = g.sort_values("word_idx")
        fl = rep_flags(g, rule, rho)
        flagged += list(fl[(g.role == "copia_2").values])
    return float(np.mean(flagged)) if flagged else float("nan")


def detector_rates(w: pd.DataFrame, flag: np.ndarray) -> dict:
    hall, real = (w.label == "hallucinated").values, (w.label == "real").values
    return dict(recall=float(flag[hall].mean()), real_flagged=float(flag[real].mean()))


def f1_analysis(root: Path) -> dict:
    f1 = pd.read_parquet(root / "f1_words.parquet")
    f1 = f1.merge(both_copies(f1), on=["clip_id", "condition"])
    out = {}
    for cond in ("rep_same", "rep_other"):
        d = f1[f1.condition == cond]
        nt = d.groupby("clip_id").both.first()
        b = d[d.both]
        out[cond] = dict(
            n=int(len(nt)), n_both=int(nt.sum()), dropped_rate=float(1 - nt.mean()),
            share_copia_1=float(b[b.role == "copia_1"].audio_share.median()),
            share_copia_2=float(b[b.role == "copia_2"].audio_share.median()),
            prob_copia_2=float(np.exp(b[b.role == "copia_2"].token_logprob).median()),
            edge_false_deletion=rep_false_deletion(f1, cond, "edge"),
            by_split={s: dict(n=int(len(d[d.split == s].clip_id.unique())),
                              dropped_rate=float(1 - d[d.split == s].groupby("clip_id").both.first().mean()))
                      for s in ("dev", "test")},
        )
    # ρ en dev: máximo recall con ≤ 5 % de reales marcadas y ≤ 5 % de palabras de rep_other marcadas
    wdev, _ = load_words("dev", "_large-v3")
    wtest, _ = load_words("test", "_large-v3")
    fdev, ftest = f1[f1.split == "dev"], f1[f1.split == "test"]
    fit = []
    for rho in RHOS:
        r = detector_rates(wdev, relative_edge_flags(wdev, TH["audio_share"], rho))
        r.update(rho=rho, rep_other=rep_false_deletion(fdev, "rep_other", "rel", rho),
                 rep_same=rep_false_deletion(fdev, "rep_same", "rel", rho))
        fit.append(r)
    fit = pd.DataFrame(fit)
    ok = fit[(fit.real_flagged <= BUDGET) & (fit.rep_other <= BUDGET)]
    feasible = bool(len(ok))
    # Si ningún ρ cumple (no previsto en F1): el de menor borrado de repetición real entre los que respetan el 5 % de reales.
    pick = ok.sort_values(["recall", "rho"], ascending=[False, True]).iloc[0] if feasible else \
        fit[fit.real_flagged <= BUDGET].sort_values(["rep_other", "rho"]).iloc[0]
    rho = float(pick.rho)
    test = detector_rates(wtest, relative_edge_flags(wtest, TH["audio_share"], rho))
    test_c5 = detector_rates(wtest, edge_flags(wtest, TH["audio_share"]))
    test.update(rep_other=rep_false_deletion(ftest, "rep_other", "rel", rho),
                rep_same=rep_false_deletion(ftest, "rep_same", "rel", rho))
    test_c5.update(rep_other=rep_false_deletion(ftest, "rep_other", "edge"), rep_same=rep_false_deletion(ftest, "rep_same", "edge"))
    tr = pd.read_parquet(root / "f1_transcripts.parquet")
    out["rep_other_too_long"] = int((tr.condition == "rep_other_too_long").sum())  # Fi1
    out["rho_fit_dev"] = fit.to_dict("records")
    out["rho"], out["rho_feasible_dev"] = rho, feasible
    out["test_relative"], out["test_c5"] = test, test_c5
    out["success"] = bool(test["rep_other"] <= 0.05 and test["recall"] >= 0.90)
    # ¿separa el audio share la alucinada (test) de la 2.ª copia real (rep_other, test)?
    h = wtest[wtest.label == "hallucinated"][["clip_id", "audio_share"]].assign(pos=True)
    c2 = ftest[(ftest.condition == "rep_other") & ftest.both & (ftest.role == "copia_2")][["clip_id", "audio_share"]].assign(pos=False)
    d = pd.concat([h, c2]).dropna()
    out["auroc_hall_vs_rep_other"] = dict(auroc_or_none(d, d.pos, "audio_share") or {}, n_hall=int(len(h)), n_rep=int(len(c2)))
    return out


# ---------------------------------------------------------------- F2
def f2_analysis(root: Path) -> dict:
    d = pd.read_parquet(root / "f2_decision.parquet")
    pa = 0.5 * ((d.m_xx - d.m_bx) + (d.m_xb - d.m_bb))
    pt = 0.5 * ((d.m_xx - d.m_xb) + (d.m_bx - d.m_bb))
    d = d.assign(phi_audio=pa, phi_text=pt, decision_audio_share=pa.abs() / (pa.abs() + pt.abs() + 1e-12))
    out = {"p_eot_median": d.groupby("condition").p_eot.median().to_dict(),
           "hall_rate": d.groupby("condition").hallucinated.mean().to_dict()}
    clean = d[d.condition == "clean"].set_index(["clip_id"]).p_eot
    for cond in ("floor_post_20", "noise_post_20", "noise_post_10"):
        x = d[d.condition == cond].set_index("clip_id").p_eot
        pair = pd.DataFrame({"clip_id": x.index, "diff": x.values - clean.reindex(x.index).values}).dropna()
        v, lo, hi = clustered_bootstrap(pair, lambda q: float(q["diff"].median()))
        out[f"p_eot_diff_{cond}_vs_clean"] = dict(median=v, ci=[lo, hi])
    ev = d[d.hallucinated]
    out["events"] = dict(n=int(len(ev)), decision_audio_share=float(ev.decision_audio_share.median()),
                         frac_audio_dominant=float((ev.decision_audio_share > 0.5).mean()),
                         phi_audio=float(ev.phi_audio.median()), phi_text=float(ev.phi_text.median()),
                         p_eot=float(ev.p_eot.median()), p_chosen=float(ev.p_chosen.median()))
    ne = d[~d.hallucinated & (d.condition != "clean")]
    out["non_events"] = dict(n=int(len(ne)), decision_audio_share=float(ne.decision_audio_share.median()),
                             phi_audio=float(ne.phi_audio.median()), phi_text=float(ne.phi_text.median()))
    post = d[d.condition.isin(["floor_post_10", "floor_post_20", "noise_post_10", "noise_post_20"])]
    out["auroc_p_eot"] = auroc_or_none(post, post.hallucinated, "p_eot")
    o = pd.read_parquet(root / "f2_occlusion.parquet")
    full = d.set_index(["clip_id", "condition"])[["m_xx", "hallucinated"]]
    o = o.join(full, on=["clip_id", "condition"]).assign(delta=lambda q: q.margin - q.m_xx)
    allocc = o[o.second == -1]
    out["occlude_all_added"] = {
        str(k): dict(n=int(len(g)), flips_to_eot=float((g.margin > 0).mean()), delta=float(g.delta.median()),
                     p_eot=float(g.p_eot.median()))
        for k, g in allocc.groupby("hallucinated")}
    sec = o[(o.second >= 0) & o.hallucinated].groupby("second").delta.median()
    out["occlusion_profile_events"] = sec.to_dict()
    return out


# ---------------------------------------------------------------- F3
def f3_analysis(root: Path) -> dict:
    ab = pd.read_parquet(root / "f3_ablation_dev.parquet")
    base = ab[ab.config == "base"].iloc[0]
    ab = ab.assign(reduction=1 - ab.n_hall / max(1, base.n_hall), d_wer=ab.clean_wer - base.clean_wer,
                   d_rep_cov=ab.rep_cov - base.rep_cov)
    per_k = {}
    for k, g in ab[ab.config != "base"].groupby("k"):
        top, rnd = g[g.config == "top"].iloc[0], g[g.config == "random"]
        per_k[int(k)] = dict(top_reduction=float(top.reduction), random_reduction_mean=float(rnd.reduction.mean()),
                             random_reduction_max=float(rnd.reduction.max()), top_d_wer=float(top.d_wer),
                             top_d_rep_cov=float(top.d_rep_cov))
    sc = pd.read_parquet(root / "f3_head_scores.parquet").sort_values("score", ascending=False)
    out = dict(dev_base=dict(n_hall=int(base.n_hall), clean_wer=float(base.clean_wer), rep_cov=float(base.rep_cov)),
               dev_per_k=per_k, top_heads=sc.head(10)[["layer", "head", "score"]].to_dict("records"),
               score_median=float(sc.score.median()), n_heads=int(len(sc)), n_pairs=int(sc.n_pairs.iloc[0]))
    tp = root / "f3_ablation_test.parquet"
    if tp.exists():
        t = pd.read_parquet(tp).set_index("config")
        # evaluación única en test de la configuración elegida en dev, descriptiva (Fi14)
        out["test"] = dict(k=int(t.loc["top"].k), meets_dev_criteria=bool(t.loc["top"].meets_dev_criteria),
                           reduction=float(1 - t.loc["top"].n_hall / t.loc["base"].n_hall) if t.loc["base"].n_hall else float("nan"),
                           n_hall_base=int(t.loc["base"].n_hall), n_hall_ablated=int(t.loc["top"].n_hall),
                           n_events_base=int(t.loc["base"].n_events), n_events_ablated=int(t.loc["top"].n_events),
                           d_wer=float(t.loc["top"].clean_wer - t.loc["base"].clean_wer),
                           d_rep_cov=float(t.loc["top"].rep_cov - t.loc["base"].rep_cov))
    # Criterio de éxito: «alguna k» top baja ≥ 50 % en dev y cumple las guardas
    out["dev_success"] = any(v["top_reduction"] >= 0.5 and v["top_d_wer"] <= 0.01 and v["top_d_rep_cov"] >= -0.05
                             for v in per_k.values())
    return out


# ---------------------------------------------------------------- F4b
def gap_insertions(refs: list[str], text: str) -> list[int]:
    """Palabras insertadas tras cada clip (en su hueco): se alinea la hipótesis con las referencias concatenadas y
    cada inserción se asigna al último clip con palabra alineada antes de ella (como B7, «lado post»)."""
    from src.labeling import align, normalize
    ref, owner = [], []
    for k, r in enumerate(refs):
        toks = normalize(r)
        ref += toks
        owner += [k] * len(toks)
    hyp = normalize(text)
    counts, last = [0] * len(refs), None
    for op, i, j in align(ref, hyp):
        if i is not None:
            last = owner[i]
        if op == "ins" and last is not None:
            counts[last] += 1
    return counts


def f4b_analysis(root: Path) -> dict:
    d = pd.read_parquet(root / "f4b_longform.parquet")
    rows = []
    for r in d.itertuples():
        for gap, n in zip(r.gaps, gap_insertions(list(r.refs), r.text)):
            rows.append(dict(config=r.config, gap=float(gap), n_ins=n))
    g = pd.DataFrame(rows)
    return {c: {str(gap): dict(rate_any=float((x.n_ins > 0).mean()), words_mean=float(x.n_ins.mean()), n=int(len(x)))
                for gap, x in gc.groupby("gap")} for c, gc in g.groupby("config")}


# ---------------------------------------------------------------- F6
SPLIT_SIM = 0.75  # parecido de caracteres (difflib) entre la palabra pegada y la de la referencia (Fi11)


def split_word_flags(w: pd.DataFrame, refs: pd.Series) -> np.ndarray:
    """Palabras partidas (F6, concretada en Fi11): palabra alucinada que no está en la referencia y que, pegada a su
    vecina anterior o siguiente (que tampoco está), se parece (≥ SPLIT_SIM) a una palabra de ≥ 5 letras de la
    referencia («don»+«lapp» ≈ «dunlap», «verbi»+«gracia» = «verbigracia»)."""
    from difflib import SequenceMatcher

    from src.labeling import normalize
    toks = {cid: set(normalize(r)) for cid, r in refs.items()}
    vocab = {cid: [t for t in ts if len(t) >= 5] for cid, ts in toks.items()}
    g = w.groupby(["clip_id", "condition"]).word
    prev, nxt = g.shift(1), g.shift(-1)

    def close(a, b, cid) -> bool:
        if not isinstance(a, str) or not isinstance(b, str) or a in toks[cid] or b in toks[cid]:
            return False
        return any(SequenceMatcher(None, a + b, t).ratio() >= SPLIT_SIM for t in vocab[cid])

    flags = np.zeros(len(w), bool)
    for i, (cid, lab, word, pw, nw) in enumerate(zip(w.clip_id, w.label, w.word, prev, nxt)):
        if lab == "hallucinated":
            flags[i] = close(pw, word, cid) or close(word, nw, cid)
    return flags


def f6_analysis(root: Path) -> dict:
    from scipy.stats import spearmanr
    w, _ = load_words("test", "_large-v3")
    w = w.reset_index(drop=True)
    out = {}
    mean = pd.read_parquet(root / "f6_shapley_mean_test.parquet").rename(columns={"tok_pos": "tok_start", "audio_share": "share_mean"})
    m = w.merge(mean[["clip_id", "condition", "tok_start", "share_mean"]], on=["clip_id", "condition", "tok_start"])
    m = m[m.label.isin(["real", "hallucinated"])].dropna(subset=["audio_share", "share_mean"])
    rho, _ = spearmanr(m.audio_share, m.share_mean)
    out["mean_absence"] = dict(n=int(len(m)), spearman=float(rho),
                               auroc_zero=auroc_or_none(m, m.label == "hallucinated", "audio_share"),
                               auroc_mean=auroc_or_none(m.assign(audio_share=m.share_mean), m.label == "hallucinated", "audio_share"),
                               share_hall_mean=float(m[m.label == "hallucinated"].share_mean.median()),
                               share_real_mean=float(m[m.label == "real"].share_mean.median()))
    refs = pd.read_parquet(ROOT / "data/processed/clips.parquet").set_index("clip_id").reference
    sw = split_word_flags(w, refs)
    lab = w[w.label.isin(["real", "hallucinated"])].assign(is_hall=lambda d: d.label == "hallucinated")
    keep = lab[~sw[lab.index]]
    out["split_words"] = dict(n_flagged=int(sw.sum()), share_median=float(w[sw].audio_share.median()) if sw.any() else None,
                              H1_all_without=h1(keep.dropna(subset=["audio_share"]), "sin palabras partidas"),
                              H2_without=h2(keep.dropna(subset=["audio_share", "token_logprob"])))
    sub = w[w.label == "substitution"]
    out["substitutions"] = dict(n=int(len(sub)), share_median=float(sub.audio_share.median()),
                                flagged=float((sub.audio_share < TH["audio_share"]).mean()))
    return out


# ---------------------------------------------------------------- F5 / modelos / F4a
def h2(lab: pd.DataFrame) -> dict:
    """H2 con los umbrales congelados del español: recall del audio share frente a la log-prob, IC agrupado por clip."""
    h, r = lab[lab.is_hall], lab[~lab.is_hall]

    def recall_diff(d):
        hh = d[d.is_hall]
        return float((hh.audio_share < TH["audio_share"]).mean() - (hh.token_logprob < TH["token_logprob"]).mean()) if len(hh) else np.nan

    v, lo, hi = clustered_bootstrap(lab, recall_diff)
    return dict(recall_audio_share=float((h.audio_share < TH["audio_share"]).mean()),
                recall_logprob=float((h.token_logprob < TH["token_logprob"]).mean()),
                real_flagged_audio_share=float((r.audio_share < TH["audio_share"]).mean()),
                real_flagged_logprob=float((r.token_logprob < TH["token_logprob"]).mean()),
                recall_diff=v, ci=[lo, hi], accepted=bool(lo > 0))


def evaluate_set(out_dir: Path, rho: float | None) -> dict:
    """Recuentos, H1 (gemela y todas), H2 y reglas de borde de un conjunto de 13 condiciones (umbrales del español)."""
    keep = set(pd.read_parquet(out_dir / "clips.parquet").clip_id)  # Fi13: los clips del conjunto (test en F4a y modelos)
    w = pd.read_parquet(out_dir / "words.parquet").query("clip_id in @keep")
    t = pd.read_parquet(out_dir / "transcripts.parquet").query("clip_id in @keep")
    sh = pd.read_parquet(out_dir / "shapley.parquet").query("clip_id in @keep")
    w = w.merge(sh.rename(columns={"tok_pos": "tok_start"})[["clip_id", "condition", "tok_start", "audio_share"]],
                on=["clip_id", "condition", "tok_start"], how="left")
    w["token_logprob"] = w.first_token_logprob
    hall = w[w.label == "hallucinated"]
    ev = hall.groupby(["clip_id", "condition"]).size()
    res = dict(n_clips=int(t.clip_id.nunique()), clean_wer=float(t[t.condition == "clean"].wer.mean()),
               hall_words=int(len(hall)), events=int(len(ev)), event_clips=int(hall.clip_id.nunique()),
               rate_post20=float(t[t.condition == "noise_post_20"].merge(
                   ev.rename("n").reset_index(), how="left", on=["clip_id", "condition"]).n.notna().mean()),
               loops=int((ev > 100).sum()))
    if len(hall) < 20:
        res["note"] = "< 20 palabras alucinadas: sólo recuentos (F5)"
        return res
    tg = select_targets(w, np.random.default_rng(1234))
    pairs = tg[tg.role.isin(["hallucinated", "twin"])].merge(
        w[["clip_id", "condition", "word_idx", "audio_share", "token_logprob"]].rename(columns={"audio_share": "as2", "token_logprob": "lp2"}),
        on=["clip_id", "condition", "word_idx"], how="left")
    pairs = pairs.assign(audio_share=pairs.as2, token_logprob=pairs.lp2, is_hall=pairs.role == "hallucinated").dropna(subset=["audio_share"])
    twin_ids = set(zip(pairs[~pairs.is_hall].clip_id, pairs[~pairs.is_hall].condition))
    pairs = pairs[[(c, k) in twin_ids for c, k in zip(pairs.clip_id, pairs.condition)]]
    if pairs.is_hall.sum() and (~pairs.is_hall).sum():
        res["H1_twin"] = h1(pairs, "alucinada vs gemela")
    lab = w[w.label.isin(["real", "hallucinated"])].assign(is_hall=lambda d: d.label == "hallucinated").dropna(subset=["audio_share"])
    res["H1_all"] = h1(lab, "alucinada vs todas las reales")
    res["H2"] = h2(lab)
    w = w.reset_index(drop=True)
    res["edge_c5"] = detector_rates(w, edge_flags(w, TH["audio_share"]))
    if rho is not None:
        res["edge_relative"] = detector_rates(w, relative_edge_flags(w, TH["audio_share"], rho))
    return res


def spanish_reference(rho: float | None) -> dict:
    """Fila de referencia (español, large-v3, test congelado) con el mismo formato que evaluate_set."""
    w, t = load_words("test", "_large-v3")
    fin = json.loads((ROOT / "results/final/test_large-v3.json").read_text())
    hall = w[w.label == "hallucinated"]
    ev = hall.groupby(["clip_id", "condition"]).size()
    post20 = t[t.condition == "noise_post_20"]
    res = dict(n_clips=int(t.clip_id.nunique()), clean_wer=float(t[t.condition == "clean"].wer.mean()),
               hall_words=int(len(hall)), events=int(len(ev)), event_clips=int(hall.clip_id.nunique()),
               rate_post20=float(post20.set_index(["clip_id", "condition"]).index.isin(ev.index).mean()),
               loops=int((ev > 100).sum()), H1_twin=fin["H1_twin"], H1_all=fin["H1_all"],
               H2={k: v for k, v in fin["H2"].items() if k != "thresholds"})
    w = w.reset_index(drop=True)
    res["edge_c5"] = detector_rates(w, edge_flags(w, TH["audio_share"]))
    if rho is not None:
        res["edge_relative"] = detector_rates(w, relative_edge_flags(w, TH["audio_share"], rho))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/phase2")
    root = ROOT / ap.parse_args().root
    res: dict = {}
    needs = {"F1": "f1_words.parquet", "F2": "f2_decision.parquet", "F3": "f3_ablation_dev.parquet",
             "F4b": "f4b_longform.parquet", "F6": "f6_shapley_mean_test.parquet"}
    for name, fn in (("F1", f1_analysis), ("F2", f2_analysis), ("F3", f3_analysis), ("F4b", f4b_analysis), ("F6", f6_analysis)):
        if not (root / needs[name]).exists():
            print(f"  {name}: faltan datos")
            continue
        res[name] = fn(root)
    rho = res.get("F1", {}).get("rho")
    res["ES"] = spanish_reference(rho)
    for group, sub in (("F5", "f5"), ("models", "models")):
        for d in sorted((root / sub).glob("*")) if (root / sub).exists() else []:
            if (d / "shapley.parquet").exists():
                res.setdefault(group, {})[d.name] = evaluate_set(d, rho)
    if (root / "f4a_official" / "shapley.parquet").exists():
        res["F4a"] = evaluate_set(root / "f4a_official", rho)
    (root / "analysis.json").write_text(jdump(res))
    print(jdump(res)[:6000])


if __name__ == "__main__":
    main()
