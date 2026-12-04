"""Genera report/numbers.tex (macros) y las tablas del informe a partir de results/. Nada se copia a mano.

Confirmatorio (H1, H2, detector, VAD, recuentos) = split `--confirm` (test al final; dev mientras tanto).
Exploratorio y sanity checks = dev.
Valores ausentes → "?" para que el informe compile en cualquier momento.

Uso:
    python scripts/report_numbers.py --confirm test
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
from src.augment import added_side  # noqa: E402
from src.detection import EDGE_K, ROWS  # noqa: E402
from src.report_text import en  # noqa: E402
from src.splits import require_split  # noqa: E402

R, P, OUT = ROOT / "results", ROOT / "data/processed", ROOT / "report"
TAG = "_large-v3"


def floor2(v):
    """Trunca a 2 decimales: un 0.698 frente al umbral 0.7 no debe leerse como 0.70."""
    return None if v is None or not np.isfinite(v) else np.floor(v * 100) / 100


def fmt(v, nd=2, pct=False, pnd=0):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "?"
    return f"{100 * v:.{pnd}f}\\,\\%" if pct else f"{v:.{nd}f}"


def safe(fn, default=None):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        print(f"  (falta: {type(e).__name__}: {e})")
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", default="dev", choices=["dev", "test"])
    a = ap.parse_args()
    S = require_split(a.confirm)
    m: dict[str, str] = {"confirmSplit": S, "edgeK": str(EDGE_K)}

    clips = pd.read_parquet(P / "clips.parquet")
    m["nClips"], m["nDev"], m["nTest"] = str(len(clips)), str((clips.split == "dev").sum()), str((clips.split == "test").sum())
    pool = pd.read_parquet(P / "pool_clean_whisper-small.parquet")
    m["nPool"], m["nEligible"] = str(len(pool)), str(int((pool.clean_wer <= 0.10).sum()))

    def counts():
        t = pd.read_parquet(P / f"transcripts_{S}{TAG}.parquet")
        ts = pd.read_parquet(P / f"transcripts_{S}.parquet")
        w = pd.read_parquet(P / f"words_{S}{TAG}.parquet")
        ws = pd.read_parquet(P / f"words_{S}.parquet")
        m["cleanWERlarge"] = fmt(t[t.condition == "clean"].wer.mean(), pct=True, pnd=1)
        m["cleanWERsmall"] = fmt(ts[ts.condition == "clean"].wer.mean(), pct=True, pnd=1)
        h = w[w.label == "hallucinated"]
        m["smallHall"] = str(int((ws.label == "hallucinated").sum()))
        hs = ws[ws.label == "hallucinated"]
        m["smallEvents"], m["smallEvClips"] = str(hs.groupby(["clip_id", "condition"]).ngroups), str(hs.clip_id.nunique())
        m["largeHall"] = str(len(h))
        m["largeEvents"] = str(h.groupby(["clip_id", "condition"]).ngroups)
        m["largeEvClips"] = str(h.clip_id.nunique())
        n = w.clip_id.nunique()
        m["postTwentyRate"] = fmt(h[h.condition == "noise_post_20"].clip_id.nunique() / n, pct=True)
        m["floorTwentyRate"] = fmt(h[h.condition == "floor_post_20"].clip_id.nunique() / n, pct=True)
        m["preRate"] = fmt(h[h.condition.map(added_side) == "pre"].clip_id.nunique() / n, pct=True)
    safe(counts)


    def final():
        f = json.loads((R / "final" / f"{S}{TAG}.json").read_text())
        for key, pre in (("H1_twin", "aucTwin"), ("H1_all", "aucAll"), ("H1_twin_sin_pre", "aucTwinPost")):
            if key not in f:
                continue
            h = f[key]
            m[pre], m[pre + "Lo"], m[pre + "Hi"] = fmt(h["auroc"]), fmt(h["ci"][0]), fmt(h["ci"][1])
            m[pre + "LP"] = fmt(h["auroc_logprob"])
            m[pre + "N"] = f"{h['n_hall']}/{h['n_ref']}"
        p = f["H1_all"]["mannwhitney_p"]  # vs reales
        m["mwP"] = "<10^{-300}" if p < 1e-300 else "=" + f"{p:.1e}".replace("e-", "\\times10^{-") + "}"  # lleva su relación
        typ = f.get("typology", {})
        for typ_key, key in (("copia", "Copy"), ("nuevo", "New")):
            if typ_key in typ:
                m[f"n{key}Ev"], m[f"share{key}Ev"] = str(typ[typ_key]["events"]), fmt(typ[typ_key]["audio_share_median"])
        if "closing_events" in typ:
            m["nClosingEv"] = str(typ["closing_events"])
        h2 = f["H2"]
        m["recallAS"], m["recallLP"] = fmt(h2["recall_audio_share"], pct=True), fmt(h2["recall_logprob"], pct=True)
        m["flagAS"], m["flagLP"] = fmt(h2["real_flagged_audio_share"], pct=True), fmt(h2["real_flagged_logprob"], pct=True)
        m["recallDiff"], m["recallDiffLo"], m["recallDiffHi"] = (fmt(h2["recall_diff"], pct=True), fmt(h2["ci"][0], pct=True),
                                                                fmt(h2["ci"][1], pct=True))
    safe(final)

    def post_test():  # exploratorios tras abrir test
        e = json.loads((R / "final" / f"exploratory_{S}{TAG}.json").read_text())
        m["nLoops"], m["loopWords"] = str(e["n_loops"]), str(e["loop_words_total"])
        for key, pre in (("E1_sin_bucles", "aucNoLoop"), ("E2_por_evento", "aucEvent")):
            for col, suf in (("audio_share", ""), ("token_logprob", "LP")):
                r = e[key][col]
                m[pre + suf], m[pre + suf + "Lo"], m[pre + suf + "Hi"] = fmt(r["auroc"]), fmt(r["ci"][0]), fmt(r["ci"][1])
        m["aucEventN"] = f"{e['E2_por_evento']['n_hall']}/{e['E2_por_evento']['n_ref']}"
        m["nSplitEv"], m["vadSplit"] = str(e["E4_palabras_partidas"]["events"]), str(e["E4_palabras_partidas"]["vad_remaining"])
        al = e["E3_alarma"]
        for col, key in (("edge", "Edge"), ("token_logprob", "LP")):
            m["alarmTPR" + key], m["alarmFPR" + key] = fmt(al[col]["tpr"], pct=True), fmt(al[col]["fpr"], pct=True)
    safe(post_test)

    def shares():
        tok = pd.read_parquet(R / "explanations" / f"{S}{TAG}" / "tokens.parquet")
        f = tok[tok.is_first_token]
        for role, key in (("hallucinated", "shareHall"), ("twin", "shareTwin"), ("real_clean", "shareReal")):
            m[key] = fmt(f[f.role == role].audio_share.median())
        for role, key in (("hallucinated", "Hall"), ("twin", "Twin")):
            g = f[f.role == role]
            m["occSpeech" + key] = fmt(g.occ_speech.median(), 1)
            m["occAdded" + key] = fmt(g.occ_added.median(), 2)
            m["compl" + key] = fmt(completeness_rate(g), pct=True)
        m["complReal"] = fmt(completeness_rate(f[f.role == "real_clean"]), pct=True)
        for role, key in (("hallucinated", "Hall"), ("twin", "Twin")):  # posición dentro de la copia (Fig. 2c)
            g = tok[tok.role == role].sort_values(["clip_id", "condition", "tok_pos"])
            pos = g.groupby(["clip_id", "condition"]).cumcount()
            m["shareFirst" + key], m["shareLater" + key] = fmt(g[pos == 0].audio_share.median()), fmt(g[pos >= 1].audio_share.median())
    safe(shares)

    def exploratory():  # dev: copia y re-escucha (C4), con la implementación única de src/analysis.py
        from src.analysis import copy_signature, relisten
        d = R / "explanations" / f"dev{TAG}"
        tok = pd.read_parquet(d / "tokens.parquet")
        maps = np.load(d / "maps.npz")
        frac, ch = copy_signature(tok, maps)
        m["copyFrac"], m["copyChance"] = fmt(np.median(frac), pct=True), fmt(np.median(ch), pct=True)
        hit, hch = relisten(tok, maps)
        m["reHit"], m["reChance"], m["reN"] = fmt(hit.mean(), pct=True), fmt(hch.mean(), pct=True), str(len(hit))
    safe(exploratory)

    def sanity():  # veredictos calculados por scripts/sanity_verdicts.py (scorecard.tex también lo escribe él)
        v = json.loads((R / "sanity" / f"dev{TAG}" / "verdicts.json").read_text())
        a1 = v["A1"]
        m["rhoIGall"], m["rhoEnergy"] = fmt(a1["ig"]["rho_randomized"]), fmt(a1["ig"]["rho_energy"])
        m["aOneDiff"], m["aOneLo"], m["aOneHi"] = fmt(a1["ig"]["diff"]), fmt(a1["ig"]["ci"][0]), fmt(a1["ig"]["ci"][1])
        m["aOneVerdict"] = en(a1["ig"]["verdict"])
        m["rhoAttnAll"] = fmt(a1["attention"]["rho_randomized"]) if "attention" in a1 else "?"
        m["aOneAttn"] = en(a1.get("attention", {}).get("verdict", "?"))
        m["aOneOcc"] = en(a1.get("occlusion", {}).get("verdict", "?"))
        m["verdictIG"], m["verdictOcc"], m["verdictAttn"] = (en(v["A2"][k]["verdict"]) for k in ("ig", "occlusion", "attention"))
        lab = v["A4"]["labels"]
        m["labelIG"], m["labelOcc"], m["labelAttn"] = en(lab["ig"]), en(lab["occlusion"]), en(lab["attention"])
        stb = v["A4"]["stability"]
        for k_, key in (("ig_baseline", "stabIGbase"), ("occlusion_baseline", "stabOccbase"), ("ig_model", "stabIGmodel"),
                        ("occlusion_model", "stabOccmodel")):
            x = stb.get(k_)
            m[key] = "?" if x is None else fmt(floor2(x)) + ("" if x >= 0.7 else "$^\\dagger$")
        m["nStabModel"] = str(stb.get("n_model", "?"))
        m["complDev"] = fmt(v["A3"]["rate_all"], pct=True)
    safe(sanity)

    def detector():
        f = R / "detector" / (f"eval_{S}{TAG}.csv" if S == "test" else f"fit_{S}{TAG}.csv")
        d = pd.read_csv(f, index_col=0)
        lines = ["\\begin{tabular}{lcccc}", "\\toprule",
                 "Method & Recall & Real words flagged & Hallucinated words left & WER \\\\", "\\midrule"]
        for key, r in d.iterrows():
            lines.append(f"{ROWS.get(key, key)} & {r.recall:.0%} & {r.real_flagged:.1%} & {int(r.halluc_remaining)}/{int(r.halluc_before)} & {r.wer:.1%} \\\\".replace("%", "\\%"))
        v = safe(lambda: pd.read_parquet(R / "vad" / f"words_{S}{TAG}.parquet"))
        vt = safe(lambda: pd.read_parquet(R / "vad" / f"transcripts_{S}{TAG}.parquet"))
        if v is not None and vt is not None:
            nh = int((v.label == "hallucinated").sum())
            lines.append(f"Silero VAD, then transcribe again & -- & -- & {nh}/{int(d.loc["sin_filtro"].halluc_before)} & {vt.wer.mean():.1%} \\\\".replace("%", "\\%"))
            m["vadHallAfter"] = str(nh)
            m["vadWER"] = fmt(vt.wer.mean(), pct=True, pnd=1)
        lines += ["\\bottomrule", "\\end{tabular}"]
        (OUT / "detector_table.tex").write_text("\n".join(lines))
        m["whisperRuleRecall"] = fmt(d.loc["whisper_rule"].recall, pct=True)
        m["hallBefore"] = str(int(d.loc["sin_filtro"].halluc_before))
        m["werBefore"] = fmt(d.loc["sin_filtro"].wer, pct=True, pnd=1)
        asr, edge = d.loc["audio_share"], d.loc["edge"]
        m["werAfterAS"], m["precAS"] = fmt(asr.wer, pct=True, pnd=1), fmt(asr.precision, pct=True)
        m["missAS"] = fmt(1 - asr.recall, pct=True)
        m["recallEdge"], m["precEdge"] = fmt(edge.recall, pct=True), fmt(edge.precision, pct=True)
        m["flagEdge"], m["werAfterEdge"] = fmt(edge.real_flagged, pct=True, pnd=1), fmt(edge.wer, pct=True, pnd=1)
    safe(detector)

    def post_test_extra():  # E6–E8: tras abrir test
        e = json.loads((R / "final" / f"exploratory_{S}{TAG}.json").read_text())
        c = e["E6_confianza"]
        m["probFirstHall"], m["probRestHall"], m["probReal"] = fmt(c["first_hall"]), fmt(c["rest_hall"]), fmt(c["real"])
        b = e["E7_baselines"]
        m["recallEdgeLP"] = fmt(b["edge_logprob"]["recall"], pct=True)
        m["crEvents"] = str(b["compression_2.4"]["events"])
        rep = json.loads((R / "final" / f"control_repetition_dev{TAG}.json").read_text())
        m["repShareOne"], m["repShareTwo"] = fmt(rep["share_median_copia_1"]), fmt(rep["share_median_copia_2"])
        m["repEdgeSame"] = fmt(rep["edge_flag_rate_copia_2"], pct=True)
        m["repBoth"], m["repN"] = str(rep["n_both_copies"]), str(rep["n_clips"])
        m["repAUC"], m["repShareHallDev"] = fmt(rep["auroc_hall_vs_copia_2"]), fmt(rep["share_median_hall_dev"])
    safe(post_test_extra)

    # ---- fase 2
    P2 = R / "phase2" / "analysis.json"
    p2 = json.loads(P2.read_text()) if P2.exists() else {}
    P2KEYS: list[str] = []

    def put(k, v):
        m[k] = v
        P2KEYS.append(k)

    def f1():
        f = p2["F1"]
        for tag, c in (("Same", "rep_same"), ("Other", "rep_other")):
            put(f"fOneDrop{tag}", fmt(f[c]["dropped_rate"], pct=True))
            put(f"fOneN{tag}", str(f[c]["n"]))
            put(f"fOneBoth{tag}", str(f[c]["n_both"]))
            put(f"fOneShareOne{tag}", fmt(f[c]["share_copia_1"]))
            put(f"fOneShareTwo{tag}", fmt(f[c]["share_copia_2"]))
            put(f"fOneEdgeDel{tag}", fmt(f[c]["edge_false_deletion"], pct=True))
        put("fOneRho", fmt(f["rho"], 1))
        t, c5 = f["test_relative"], f["test_c5"]
        put("fOneRelRecall", fmt(t["recall"], pct=True))
        put("fOneRelRepOther", fmt(t["rep_other"], pct=True, pnd=1))
        put("fOneRelRepSame", fmt(t["rep_same"], pct=True, pnd=1))
        put("fOneRelReal", fmt(t["real_flagged"], pct=True, pnd=2))
        put("fOneCfiveRecall", fmt(c5["recall"], pct=True))
        put("fOneCfiveRepOther", fmt(c5["rep_other"], pct=True))
        put("fOneSuccess", "sí" if f["success"] else "no")
        a = f["auroc_hall_vs_rep_other"]
        put("fOneAUC", fmt(a["auroc"]))
        put("fOneAUCLo", fmt(a["ci"][0]))
        put("fOneAUCHi", fmt(a["ci"][1]))
    safe(f1)

    def f2():
        f = p2["F2"]
        pe = f["p_eot_median"]
        for tag, c in (("Clean", "clean"), ("NoiseOne", "noise_post_1"), ("NoiseTen", "noise_post_10"),
                       ("NoiseTwenty", "noise_post_20"), ("FloorTwenty", "floor_post_20")):
            put(f"fTwoPeot{tag}", fmt(pe[c]))
        put("fTwoHallNoiseTwenty", fmt(f["hall_rate"]["noise_post_20"], pct=True))
        ev, ne = f["events"], f["non_events"]
        put("fTwoNEv", str(ev["n"]))
        put("fTwoShareEv", fmt(ev["decision_audio_share"]))
        put("fTwoPhiAudioEv", fmt(ev["phi_audio"]))
        put("fTwoPhiTextEv", fmt(ev["phi_text"]))
        put("fTwoPhiTextNonEv", fmt(ne["phi_text"], 1))
        put("fTwoPeotEv", fmt(ev["p_eot"]))
        put("fTwoAUC", fmt(f["auroc_p_eot"]["auroc"]))
        occ = f["occlude_all_added"]["True"]
        put("fTwoOccFlip", fmt(occ["flips_to_eot"], pct=True))
        put("fTwoOccN", str(occ["n"]))
        prof = f["occlusion_profile_events"]
        last = max(prof, key=int)
        put("fTwoOccPerSec", fmt(float(np.median([v for k, v in prof.items() if k != last])), 1))
        put("fTwoOccLastSec", fmt(prof[last], 1))
    safe(f2)

    def f6():
        f = p2["F6"]
        ma, sw, sub = f["mean_absence"], f["split_words"], f["substitutions"]
        put("fSixRho", fmt(ma["spearman"]))
        put("fSixAUCMean", fmt(ma["auroc_mean"]["auroc"]))
        put("fSixAUCMeanLo", fmt(ma["auroc_mean"]["ci"][0]))
        put("fSixAUCZero", fmt(ma["auroc_zero"]["auroc"]))
        put("fSixSplitN", str(sw["n_flagged"]))
        put("fSixAUCNoSplit", fmt(sw["H1_all_without"]["auroc"]))
        put("fSixRecNoSplit", fmt(sw["H2_without"]["recall_audio_share"], pct=True))
        put("fSixRecLPNoSplit", fmt(sw["H2_without"]["recall_logprob"], pct=True))
        put("fSixSubShare", fmt(sub["share_median"]))
        put("fSixSubFlag", fmt(sub["flagged"], pct=True, pnd=1))
    safe(f6)

    def f3():
        f = p2["F3"]
        top = f["top_heads"][0]
        put("fThreeTopHead", f"{top['layer']}.{top['head']}")
        put("fThreeTopScore", fmt(top["score"]))
        put("fThreeScoreMedian", fmt(f["score_median"], 3))
        put("fThreeNHeadsAll", str(f["n_heads"]))
        kmax = max(f["dev_per_k"], key=int)
        put("fThreeKmax", kmax)
        put("fThreeTopKmax", fmt(f["dev_per_k"][kmax]["top_reduction"], pct=True))
        put("fThreeRandKmax", fmt(f["dev_per_k"][kmax]["random_reduction_mean"], pct=True))
        t = f["test"]
        d = f["dev_per_k"][str(t["k"])]  # JSON: claves de k como texto
        put("fThreeK", str(t["k"]))
        put("fThreeDevRed", fmt(d["top_reduction"], pct=True))
        put("fThreeDevRandRed", fmt(d["random_reduction_mean"], pct=True))
        put("fThreeDevDRep", fmt(-d["top_d_rep_cov"] * 100, 1))
        put("fThreeMeets", "sí" if t["meets_dev_criteria"] else "no")
        put("fThreeTestBase", str(t["n_hall_base"]))
        put("fThreeTestAbl", str(t["n_hall_ablated"]))
        put("fThreeTestRed", fmt(t["reduction"], pct=True))
        put("fThreeTestDWER", fmt(t["d_wer"] * 100, 1))
        put("fThreeTestDRep", fmt(-t["d_rep_cov"] * 100, 1))
        put("fThreeTestEvBase", str(t["n_events_base"]))
        put("fThreeTestEvAbl", str(t["n_events_ablated"]))
        put("fThreeSuccess", "sí" if f["dev_success"] else "no")
    safe(f3)

    def f5():
        for tag, lang in (("En", "en_us"), ("Fr", "fr_fr"), ("Gl", "gl_es"), ("Ca", "ca_es")):
            r = p2.get("F5", {}).get(lang)
            if not r:
                continue
            put(f"fFiveRate{tag}", fmt(r["rate_post20"], pct=True, pnd=1 if r["rate_post20"] < 0.01 else 0))
            put(f"fFiveEv{tag}", str(r["events"]))
            put(f"fFiveEvClips{tag}", str(r["event_clips"]))
            put(f"fFiveLoops{tag}", str(r["loops"]))
            put(f"fFiveWER{tag}", fmt(r["clean_wer"], pct=True, pnd=1))
            if "H1_twin" in r:
                put(f"fFiveAUC{tag}", fmt(r["H1_twin"]["auroc"]))
                put(f"fFiveHOne{tag}", "sí" if r["H1_twin"]["accepted"] and r["event_clips"] >= 10 else "no")
            if "H2" in r:
                put(f"fFiveRecAS{tag}", fmt(r["H2"]["recall_audio_share"], pct=True))
                put(f"fFiveRecLP{tag}", fmt(r["H2"]["recall_logprob"], pct=True))
                put(f"fFiveFlag{tag}", fmt(r["H2"]["real_flagged_audio_share"], pct=True, pnd=1))
                put(f"fFiveHTwo{tag}", "sí" if r["H2"]["accepted"] and r["event_clips"] >= 10 else "no")
            if "edge_relative" in r:
                put(f"fFiveRel{tag}", fmt(r["edge_relative"]["recall"], pct=True))
        put("fFiveRateEs", fmt(p2["ES"]["rate_post20"], pct=True))
        put("fFiveN", str(next(iter(p2["F5"].values()))["n_clips"]))
    safe(f5)

    def f4a_models():  # beam 5 + fallback (F4a) y otros tamaños de Whisper: lo que no cabe en la tabla
        for tag, r in (("FourA", p2.get("F4a")), ("Turbo", p2.get("models", {}).get("turbo")),
                       ("Medium", p2.get("models", {}).get("medium"))):
            if not r:
                continue
            put(f"f{tag}Rate", fmt(r["rate_post20"], pct=True))
            put(f"f{tag}Ev", str(r["events"]))
            put(f"f{tag}Loops", str(r["loops"]))
            if "H1_twin" in r:
                put(f"f{tag}AUC", fmt(r["H1_twin"]["auroc"]))
            if "H2" in r:
                put(f"f{tag}RecAS", fmt(r["H2"]["recall_audio_share"], pct=True))
                put(f"f{tag}RecLP", fmt(r["H2"]["recall_logprob"], pct=True))
                put(f"f{tag}HTwo", "sí" if r["H2"]["accepted"] else "no")
                put(f"f{tag}Flag", fmt(r["H2"]["real_flagged_audio_share"], pct=True))
    safe(f4a_models)

    def f4b():  # long-form con huecos: % de huecos con texto insertado, por configuración y duración del hueco
        cfgs = {"greedy_noprev": "NoPrev", "greedy_prev": "Prev", "official_prev": "Official"}
        gaps = {"0.5": "Half", "2.0": "Two", "5.0": "Five", "10.0": "Ten", "20.0": "Twenty"}
        for c, ctag in cfgs.items():
            for g, gtag in gaps.items():
                put(f"fFourB{ctag}{gtag}", fmt(p2["F4b"][c][g]["rate_any"], pct=True))
        put("fFourBN", str(p2["F4b"]["greedy_prev"]["20.0"]["n"]))
    safe(f4b)

    def replication_table():  # F5 (idiomas), modelos y F4a (beam 5): mismos umbrales del español
        rows = [("Spanish (large-v3)", p2.get("ES"))]
        names = {"en_us": "English", "fr_fr": "French", "gl_es": "Galician", "ca_es": "Catalan"}
        rows += [(names[k], v) for k, v in p2.get("F5", {}).items()]
        rows += [({"turbo": "Spanish, large-v3-turbo", "medium": "Spanish, medium"}.get(k, k), v)
                 for k, v in p2.get("models", {}).items()]
        if "F4a" in p2:
            rows.append(("Spanish, beam 5 + fallback", p2["F4a"]))
        lines = ["\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{lrrrccc}", "\\toprule",
                 "Setting & Clips & Events & Rate (20\\,s) & H1: AUROC [CI] & H2: AS / LP (real) & Edge / relative \\\\",
                 "\\midrule"]
        for name, r in rows:
            if not r:
                continue
            h1 = r.get("H1_twin")
            h1s = f"{h1['auroc']:.2f} [{floor2(h1['ci'][0]):.2f}, {h1['ci'][1]:.2f}]" if h1 else "--"
            h2 = r.get("H2")
            h2s = (f"{h2['recall_audio_share']:.0%} / {h2['recall_logprob']:.0%} ({h2['real_flagged_audio_share']:.0%})"
                   + ("" if h2["accepted"] else "$^\\ast$") if h2 else "--")  # ∗: H2 no se cumple (IC incluye 0)
            e5, er = r.get("edge_c5"), r.get("edge_relative")
            es = f"{e5['recall']:.0%} / {er['recall']:.0%}" if e5 and er else "--"
            if r["event_clips"] < 10:  # pocas fuentes independientes: el IC agrupado por clip no es fiable
                name += "$^\\dagger$"
            lines.append(f"{name} & {r['n_clips']} & {r['events']} & {r['rate_post20']:.{1 if 0 < r['rate_post20'] < 0.01 else 0}%} & {h1s} & {h2s} & {es} \\\\".replace("%", "\\%"))
        lines += ["\\bottomrule", "\\end{tabular}"]
        (OUT / "replication_table.tex").write_text("\n".join(lines))
    safe(replication_table)

    OUT.mkdir(exist_ok=True)
    keys = ["probFirstHall", "probRestHall", "probReal", "recallEdgeLP", "crEvents", "repShareOne", "repShareTwo", "repEdgeSame", "repBoth", "repN",
            "repAUC", "repShareHallDev"]
    keys += ["nClips", "nDev", "nTest", "nPool", "nEligible", "cleanWERlarge", "cleanWERsmall", "smallHall", "largeHall", "largeEvents",
            "largeEvClips", "postTwentyRate", "floorTwentyRate", "preRate", "aucTwin", "aucTwinLo", "aucTwinHi", "aucTwinLP",
            "aucTwinN", "aucAll", "aucAllLo", "aucAllHi", "aucAllLP", "aucAllN", "mwP", "recallAS", "recallLP", "flagAS",
            "flagLP", "recallDiff", "recallDiffLo", "recallDiffHi", "shareHall", "shareTwin", "shareReal", "occSpeechHall",
            "occSpeechTwin", "occAddedHall", "occAddedTwin", "complHall", "complTwin", "complReal", "copyFrac", "copyChance",
            "reHit", "reChance", "reN", "rhoIGall", "rhoAttnAll", "rhoEnergy", "aOneDiff", "aOneLo", "aOneHi", "aOneVerdict",
            "verdictIG", "verdictOcc", "verdictAttn", "aOneAttn", "aOneOcc", "labelIG", "labelOcc", "labelAttn",
            "stabIGbase", "stabOccbase", "stabIGmodel", "stabOccmodel", "complDev", "whisperRuleRecall", "hallBefore", "werBefore", "werAfterAS",
            "vadHallAfter", "vadWER", "confirmSplit", "aucTwinPost", "aucTwinPostLo", "aucTwinPostHi", "aucTwinPostLP",
            "aucTwinPostN", "edgeK", "nClosingEv", "missAS", "nStabModel", "smallEvents", "smallEvClips", "nCopyEv", "nNewEv", "shareCopyEv", "shareNewEv",
            "shareFirstHall", "shareLaterHall", "shareFirstTwin", "shareLaterTwin", "recallEdge", "precEdge", "flagEdge", "werAfterEdge", "precAS", "nLoops", "loopWords",
            "aucNoLoop", "aucNoLoopLo", "aucNoLoopHi", "aucNoLoopLP", "aucNoLoopLPLo", "aucNoLoopLPHi", "aucEvent", "aucEventLo",
            "aucEventHi", "aucEventLP", "aucEventLPLo", "aucEventLPHi", "aucEventN", "alarmTPREdge", "alarmFPREdge", "alarmTPRLP",
            "alarmFPRLP", "nSplitEv", "vadSplit"]
    keys += P2KEYS
    lines = [f"\\newcommand{{\\{k}}}{{{m.get(k, '?')}}}" for k in keys]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    for t in ("scorecard.tex", "detector_table.tex", "replication_table.tex"):  # placeholders si aún no existen
        if not (OUT / t).exists():
            (OUT / t).write_text("\\textit{(pendiente)}")
    print(f"numbers.tex: {sum(v != '?' for v in m.values())} valores; faltan: {[k for k in keys if k not in m]}")


if __name__ == "__main__":
    main()
