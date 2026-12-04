"""Builds notebooks/walkthrough.ipynb: data, models, explanations, reliability, action and phase 2, with comments.

The notebook only READS results that the scripts have already computed (no GPU). The small files it needs are in the
repository, so it runs from a fresh clone:
    python scripts/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("""# Whisper says it twice: a walkthrough

**Question:** when Whisper hallucinates, does the hallucinated word rely on the audio or on the decoder's *prior*
(the text it has already written)?
**Stakeholder:** a team that transcribes locally (for example, medical visits) and checks the text.

This notebook only reads results that the scripts in `scripts/` have already computed, so it needs no GPU. The files
it reads are included in the repository (see the README). It shows the **test** split, which was opened once with
every threshold frozen on dev. The sanity checks were run on dev. The per-event, no-loop and per-transcript analyses
were added after opening test and are exploratory."""),
    code("""import json
import numpy as np, pandas as pd
from pathlib import Path
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
P, R = ROOT / "data" / "processed", ROOT / "results"
SPLIT, TAG = "test", "_large-v3"
pd.set_option("display.max_colwidth", 120)

def ci(d):  # "0.99 [0.97, 0.99]"
    return f"{d['auroc']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]\""""),
    md("""## 1. Data
FLEURS `es_419`: Spanish read speech, clips of at most 10 s, one recording per sentence, clean WER ≤ 10 % with
whisper-small. The split is 30/70 by sentence id (dev 165, test 386). Each clip gets silence or noise added before or
after the speech, which gives 13 conditions."""),
    code("""clips = pd.read_parquet(P / "clips.parquet")
display(clips.groupby(["batch", "split"]).size().rename("clips").to_frame())
clips[["sentence_id", "duration", "noise_category", "split", "reference"]].head()"""),
    md("""## 2. Models and their evaluation
Both models are used as released, with no training, so they cannot overfit these data. The table shows the clean WER
and how many words each model hallucinates. A hallucination is a word inserted **over the added audio**; misheard
words over the speech are recognition errors and do not count."""),
    code("""rows = []
for name, tag in (("whisper-small", ""), ("whisper-large-v3", TAG)):
    t = pd.read_parquet(P / f"transcripts_{SPLIT}{tag}.parquet")
    w = pd.read_parquet(P / f"words_{SPLIT}{tag}.parquet")
    h = w[w.label == "hallucinated"]
    rows.append({"model": name, "clean WER": round(t[t.condition == "clean"].wer.mean(), 4),
                 "hallucinated words": len(h), "events": h.groupby(["clip_id", "condition"]).ngroups})
pd.DataFrame(rows).set_index("model")"""),
    md("""Words per label and condition for whisper-large-v3. Hallucinations appear only with long non-speech audio
**after** the sentence (`*_post_10`, `*_post_20`)."""),
    code("""w = pd.read_parquet(P / f"words_{SPLIT}{TAG}.parquet")
w[w.condition != "clean"].pivot_table(index="condition", columns="label", values="word", aggfunc="count", fill_value=0)"""),
    md("""### One hallucination event
In most events whisper-large-v3 writes the sentence a second time over the noise that follows it:"""),
    code("""t = pd.read_parquet(P / f"transcripts_{SPLIT}{TAG}.parquet")
sizes = w[w.label == "hallucinated"].groupby(["clip_id", "condition"]).size()
ev = sizes[sizes < 40].sort_values().index[-1]  # the longest event that is not a loop
print("REFERENCE: ", clips.set_index("clip_id").loc[ev[0], "reference"])
print("WHISPER:   ", t.set_index(["clip_id", "condition"]).loc[ev, "text"])"""),
    md("""## 3. Explanations: audio or text?
The **audio share** is an exact two-player Shapley value (audio vs. previous text) on the token's logit, with teacher
forcing: how much of the word comes from the audio. Each hallucinated word is compared with its **twin**, the same word
in the real copy of the sentence. Below, the first token of each word."""),
    code("""tok = pd.read_parquet(R / "explanations" / f"{SPLIT}{TAG}" / "tokens.parquet")
first = tok[tok.is_first_token]
first.groupby("role").audio_share.describe()[["count", "25%", "50%", "75%"]].round(3)"""),
    md("""**H1:** the audio share separates hallucinated words from their twins better than the model's
own confidence (the token's log-prob). AUROC with a 95 % confidence interval, bootstrapped by clip."""),
    code("""fin = json.loads((R / "final" / f"{SPLIT}{TAG}.json").read_text())
names = {"H1_twin": "hallucinated vs twin", "H1_twin_sin_pre": "hallucinated vs twin, no audio before",
         "H1_all": "hallucinated vs all real words"}
pd.DataFrame({names[k]: {"hallucinated": fin[k]["n_hall"], "reference words": fin[k]["n_ref"],
                         "AUROC audio share": ci(fin[k]),
                         "AUROC log-prob": ci({"auroc": fin[k]["auroc_logprob"], "ci": fin[k]["ci_logprob"]})}
              for k in names}).T"""),
    code("""ty = fin["typology"]
pd.DataFrame({"copy of the sentence": ty["copia"], "new text": ty["nuevo"]}).T.round(3)"""),
    code("""for fig in ["f2_audio_share_test", "f3_caso_local_dev", "f7_casos_locales_dev"]:
    display(Image(filename=str(ROOT / "figures" / f"{fig}.png")))"""),
    md("""**Reading:** the hallucinated copy comes almost entirely from the text (low audio share from the first token on),
with a weak pointer to the audio of the original word (panel c of the local case). Per word, the log-prob barely
separates them: the model is confident. Aggregated per event, however, the log-prob catches up (section 5)."""),
    md("""## 4. Can the explanations be trusted?
Cascading randomisation of the decoder: if a map stays the same when the weights are destroyed, it does not depend on
what the model learned. It passes if the randomised map resembles the original less than the energy map (a control
that just marks where the voice is) does. Below, the median Spearman correlation with the original map at each stage.
Joint IG (audio and text together) does not converge: the path towards null text embeddings is chaotic (last figure below)."""),
    code("""for fig in ["f4_sanity_dev", "f5_ig_camino"]:
    display(Image(filename=str(ROOT / "figures" / f"{fig}.png")))
cr = pd.read_parquet(R / "sanity" / f"dev{TAG}" / "cascading_randomization.parquet")
cr.groupby("stage", sort=False)[["rho_ig", "rho_occ", "rho_attn", "rho_ig_energy", "rho_occ_energy", "rho_attn_energy"]].median().round(2)"""),
    md("""## 5. Action: a hallucination detector (before/after)
The threshold was set on dev: maximum recall while flagging at most 5 % of real words. It is compared with the token's
log-prob at the same budget. The **edge rule** flags only the contiguous stretch with low audio share at the end (or
start) of the transcript, which is where the explanation says the copy sits."""),
    code("""det = pd.read_csv(R / "detector" / f"eval_{SPLIT}{TAG}.csv", index_col=0)
det.index = det.index.map({  # same names as the report's table (src/detection.py, ROWS)
    "sin_filtro": "No filter", "audio_share": "Low audio share (XAI)", "token_logprob": "Low token log-prob",
    "edge": "Low audio share at the edge (XAI)", "whisper_rule": "Whisper's own silence rule",
    "repeat3": "Repeated 3-gram (exploratory)", "audio_share_or_repeat3": "Audio share or 3-gram (exploratory)"})
display(det.round(3))
vt = pd.read_parquet(R / "vad" / f"transcripts_{SPLIT}{TAG}.parquet")
vw = pd.read_parquet(R / "vad" / f"words_{SPLIT}{TAG}.parquet")
print(f"Silero VAD, then transcribe again: {int((vw.label == 'hallucinated').sum())} hallucinated words left, "
      f"WER {vt.wer.mean():.4f}")"""),
    md("""Deleting every flagged word **raises** the WER, because hallucinations are rare. The edge rule keeps almost all
the recall and lowers it. Cutting the non-speech audio with a VAD is better still when the pipeline can be changed.

Exploratory analyses added after opening test: without the two loops, per event, and as a per-transcript alarm."""),
    code("""ex = json.loads((R / "final" / f"exploratory_{SPLIT}{TAG}.json").read_text())
rows = {}
for key, name in (("E1_sin_bucles", "without loops (per word)"), ("E2_por_evento", "per event")):
    rows[name] = {"AUROC audio share": ci(ex[key]["audio_share"]), "AUROC log-prob": ci(ex[key]["token_logprob"])}
display(pd.DataFrame(rows).T)
alarm = ex["E3_alarma"]
pd.DataFrame({"low audio share": alarm["audio_share"], "low log-prob": alarm["token_logprob"],
              "edge rule": alarm["edge"]}).T.rename(columns={"tpr": "events caught", "fpr": "false alarms"}).round(3)"""),
    md("""## 6. Phase 2: does it hold? (after opening test)
The GPU steps are in `scripts/phase2_gpu.py` and the analysis in `scripts/phase2_analysis.py`.

**Real repetition.** If a sentence really is said twice, does the second reading also get a low audio share?"""),
    code("""p2 = json.loads((R / "phase2" / "analysis.json").read_text())
f1 = p2["F1"]
display(pd.DataFrame({name: {"second reading skipped": f1[k]["dropped_rate"],
                             "audio share, 1st reading": f1[k]["share_copia_1"],
                             "audio share, 2nd reading": f1[k]["share_copia_2"],
                             "edge rule would delete it": f1[k]["edge_false_deletion"]}
                      for k, name in (("rep_same", "same speaker"), ("rep_other", "another speaker"))}).T.round(3))
print("AUROC hallucinated vs real 2nd reading:", ci(f1["auroc_hall_vs_rep_other"]))
print("Relative rule on test: recall", round(f1["test_relative"]["recall"], 3))"""),
    md("""**The trigger.** The probability that Whisper ends the transcript after the sentence (median P(end of text)):"""),
    code("""pd.DataFrame({"P(end of text)": p2["F2"]["p_eot_median"], "hallucination rate": p2["F2"]["hall_rate"]}).round(3)"""),
    md("""**Copy heads.** Decoder heads that attend to the twin word, and what happens on test when the best five are
ablated:"""),
    code("""f3 = p2["F3"]
display(pd.DataFrame(f3["top_heads"][:5]).round(3))
print("median score over", f3["n_heads"], "heads:", round(f3["score_median"], 4))
tt = f3["test"]
print(f"test: hallucinated words {tt['n_hall_base']} -> {tt['n_hall_ablated']}, "
      f"events {tt['n_events_base']} -> {tt['n_events_ablated']}")"""),
    md("""**Replication** with the Spanish thresholds frozen: other languages, other model sizes and the official decoding
(beam 5 with temperature fallback)."""),
    code("""names = {"ES": "Spanish (main)", "en_us": "English", "fr_fr": "French", "gl_es": "Galician",
         "medium": "whisper-medium", "turbo": "large-v3-turbo", "F4a": "beam 5 + fallback"}
rows = {"ES": p2["ES"], **p2["F5"], **p2["models"], "F4a": p2["F4a"]}
pd.DataFrame({names[k]: {"clips": v["n_clips"], "events": v["events"], "rate (20 s after)": round(v["rate_post20"], 3),
                         "H1 AUROC": round((v.get("H1_twin") or {}).get("auroc", np.nan), 3)}
              for k, v in rows.items()}).T"""),
    md("""**Long-form audio with gaps:** share of gaps with inserted text, by gap length (seconds) and decoding."""),
    code("""dec = {"greedy_noprev": "greedy, no previous text", "greedy_prev": "greedy, previous text",
       "official_prev": "official decoding, previous text"}
pd.DataFrame({dec.get(c, c): {g: v["rate_any"] for g, v in d.items()} for c, d in p2["F4b"].items()}).round(3)"""),
    md("""## 7. Conclusion
Here, whisper-large-v3 hallucinates over non-speech audio that follows the sentence. Mostly it writes the sentence
again; sometimes it writes generic sentences or loops. The decoder generates them from its own text. Recommendation:
cut the non-speech audio (VAD) before transcribing; if that is not possible, review the stretch at the edge of the
transcript with a low audio share (edge rule). Limitations and risks of misreading: see the report."""),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
out = ROOT / "notebooks" / "walkthrough.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("ok", out)
