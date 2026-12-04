"""Paso 8: figuras del informe (PDF + PNG en figures/). Cada figura se omite si faltan sus datos.

Paleta categórica validada (skill dataviz, orden fijo): gemela/real = azul, alucinada = naranja,
real limpia = aqua. Identidad nunca sólo por color: etiquetas directas en ejes/leyendas.

Uso:
    python scripts/make_figures.py --split dev
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.splits import require_split  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"
INK, INK2 = "#191919", "#666666"
ROLE = {"hallucinated": ("hallucinated", ORANGE), "twin": ("twin (1st copy)", BLUE), "real_clean": ("real (clean clip)", AQUA)}
COND_ORDER = ["silence_pre_1", "silence_pre_10", "silence_pre_20", "noise_pre_1", "noise_pre_10", "noise_pre_20",
              "floor_post_1", "floor_post_10", "floor_post_20", "noise_post_1", "noise_post_10", "noise_post_20"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
    "lines.linewidth": 2,
})
FIG = ROOT / "figures"


def cond_label(c: str) -> str:
    """noise_post_20 → "20 s noise after"; clean → "clean"."""
    parts = c.split("_")
    if len(parts) != 3:
        return c
    kind, side, sec = parts
    kind = {"floor": "noise floor"}.get(kind, kind)
    return f"{sec} s {kind} {'before' if side == 'pre' else 'after'}"


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("figura:", name)


def fig_conditions(split, tag):
    p = ROOT / "data/processed"
    if not (p / f"words_{split}{tag}.parquet").exists():
        return
    w = pd.read_parquet(p / f"words_{split}{tag}.parquet")
    n_clips = w.clip_id.nunique()
    h = w[w.label == "hallucinated"]
    ev = h.groupby("condition").clip_id.nunique().reindex(COND_ORDER).fillna(0)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    y = np.arange(len(COND_ORDER))[::-1]
    ax.barh(y, ev.values / n_clips * 100, color=ORANGE, height=0.62)
    for yi, v, c in zip(y, ev.values, COND_ORDER):
        ax.text(v / n_clips * 100 + 0.3, yi, f"{int(v)}", va="center", color=INK, fontsize=8)
    ax.set_yticks(y, [cond_label(c) for c in COND_ORDER])
    ax.set_xlabel(f"% of clips with a hallucination (whisper-large-v3, {split}, n = {n_clips} clips)")
    ax.grid(axis="y", visible=False)
    save(fig, f"f1_condiciones_{split}")

    pe = p / f"words_{split}_extra{tag}.parquet"
    if pe.exists():
        we = pd.read_parquet(pe)
        he = we[we.label == "hallucinated"].groupby("condition").clip_id.nunique()
        conds = [c for c in we.condition.unique() if c != "clean"]
        vals = he.reindex(conds).fillna(0) / we.clip_id.nunique() * 100
        vals = vals.sort_values()
        fig, ax = plt.subplots(figsize=(5.4, 2.8))
        ax.barh(range(len(vals)), vals.values, color=ORANGE, height=0.62)
        es = {"washing_machine": "washing machine", "vacuum_cleaner": "vacuum cleaner",
              "keyboard_typing": "keyboard typing", "floor50": "noise floor −50 dBFS", "floor40": "noise floor −40 dBFS"}
        names = [es.get(k, k) for k in (c.replace("noisecat-", "").replace("_post_20", "") for c in vals.index)]
        ax.set_yticks(range(len(vals)), names)
        for i, v in enumerate(vals.values):
            ax.text(v + 0.3, i, f"{v:.0f} %", va="center", fontsize=8, color=INK)
        ax.set_xlabel("% of clips with a hallucination (20 s after the speech; dev, exploratory)")
        ax.grid(axis="y", visible=False)
        save(fig, f"f1b_que_ruido_dispara_{split}")


def fig_audio_share(split, tag, run=None):
    d = ROOT / "results/explanations" / (run or f"{split}{tag}")
    if not (d / "tokens.parquet").exists():
        return
    tok = pd.read_parquet(d / "tokens.parquet")
    f = tok[tok.is_first_token]
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.0), gridspec_kw=dict(width_ratios=[1.1, 1, 1.2]))
    ax = axs[0]
    rng = np.random.default_rng(0)
    for i, role in enumerate(["real_clean", "twin", "hallucinated"]):
        v = f[f.role == role].audio_share.values
        name, col = ROLE[role]
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=8, color=col, alpha=0.45, linewidths=0)
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, medianprops=dict(color=INK, linewidth=2),
                   boxprops=dict(color=INK2), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    ax.set_xticks(range(3), ["real\n(clean clip)", "twin\n(1st copy)", "hallucinated"], fontsize=8)
    ax.set_ylabel("audio share (Shapley, 1st token)")
    ax.set_ylim(0, 1)
    ax.set_title("a  Audio or text?", loc="left", fontsize=9)

    ax = axs[1]
    s = f[f.role.isin(["hallucinated", "twin"])]
    y = (s.role == "hallucinated").astype(int)
    for col_, lab, c in (("audio_share", "audio share", ORANGE), ("token_logprob", "token log-prob", GRAY)):
        fpr, tpr, _ = roc_curve(y, -s[col_])
        from sklearn.metrics import auc
        ax.plot(fpr, tpr, color=c, label=f"{lab} (AUROC {auc(fpr, tpr):.2f})")
    ax.plot([0, 1], [0, 1], color="#cccccc", linewidth=1, linestyle="--")
    ax.axvline(0.05, color=INK2, linewidth=0.8, linestyle=":")
    ax.text(0.07, 0.72, "5 % budget", fontsize=7, color=INK2)
    ax.set_xlabel("FPR (twins flagged)")
    ax.set_ylabel("TPR (hallucinations caught)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("b  Hallucinated word vs its twin", loc="left", fontsize=9)

    ax = axs[2]
    h = tok[tok.role == "hallucinated"].sort_values(["clip_id", "condition", "tok_pos"]).copy()
    h["pos"] = h.groupby(["clip_id", "condition"]).cumcount()
    t = tok[tok.role == "twin"].sort_values(["clip_id", "condition", "tok_pos"]).copy()
    t["pos"] = t.groupby(["clip_id", "condition"]).cumcount()
    bins = [0, 1, 3, 6, 10, 20, 40]
    for df_, role in ((t, "twin"), (h, "hallucinated")):
        df_["bin"] = pd.cut(df_.pos, bins=bins + [999], right=False, labels=False)
        g = df_.groupby("bin").audio_share
        x = np.arange(len(g.median()))
        name, c = ROLE[role]
        ax.plot(x, g.median().values, color=c, marker="o", markersize=4, label=name)
        ax.fill_between(x, g.quantile(.25).values, g.quantile(.75).values, color=c, alpha=0.15, linewidth=0)
    ax.set_xticks(range(len(bins)), [f"{b}+" for b in bins], fontsize=7)
    ax.set_xlabel("token position within the copy")
    ax.set_ylabel("audio share (median, IQR)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    ax.set_title("c  The whole copy comes from text", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, f"f2_audio_share_{split}")


def fig_local_case(split, tag, run=None):
    """Caso local por regla fija: la alucinación (1.er token) con mayor log-prob."""
    d = ROOT / "results/explanations" / (run or f"{split}{tag}")
    if not (d / "tokens.parquet").exists():
        return
    import soundfile as sf
    from transformers import WhisperFeatureExtractor, WhisperTokenizer

    from src.augment import NoiseBank, build_waveform

    tok = pd.read_parquet(d / "tokens.parquet")
    maps = np.load(d / "maps.npz")
    hall = tok[(tok.role == "hallucinated") & tok.is_first_token & (tok.twin_word_idx >= 0)]
    r = hall.loc[hall.token_logprob.idxmax()]
    twin = tok[(tok.clip_id == r.clip_id) & (tok.condition == r.condition) & (tok.role == "twin")
               & (tok.word_idx == r.twin_word_idx) & tok.is_first_token].iloc[0]
    clips = pd.read_parquet(ROOT / "data/processed/clips.parquet").set_index("clip_id")
    trs = pd.read_parquet(ROOT / f"data/processed/transcripts_{split}{tag}.parquet").set_index(["clip_id", "condition"])
    tr = trs.loc[(r.clip_id, r.condition)]
    clip = clips.loc[r.clip_id]
    speech, _ = sf.read(ROOT / "data/raw/fleurs" / f"audio_{clip.pool}" / clip.pool / clip.file, dtype="float32")
    bank = NoiseBank(sorted(str(p) for p in (ROOT / "data/raw/esc50/data").glob("*.parquet")))
    wave = build_waveform(speech, r.clip_id, clip.noise_category, r.condition, bank)
    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-large-v3")
    mel = fe([wave], sampling_rate=16_000, return_tensors="np").input_features[0][:, : int(r.n_frames)]
    tk = WhisperTokenizer.from_pretrained("openai/whisper-large-v3")
    ids = [int(t) for t in tr.token_ids]

    fig = plt.figure(figsize=(9.6, 5.6))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.4, 0.7, 0.7, 1.5], hspace=1.1)
    secs = mel.shape[1] / 100
    ax = fig.add_subplot(gs[0])
    ax.imshow(mel, aspect="auto", origin="lower", cmap="Greys", extent=[0, secs, 0, mel.shape[0]])
    ax.axvspan(r.speech_f0 / 100, r.speech_f1 / 100, color=BLUE, alpha=0.08)
    ax.text(r.speech_f0 / 100 + 0.1, mel.shape[0] * 0.85, "speech", color=BLUE, fontsize=8)
    ax.text(r.speech_f1 / 100 + 0.1, mel.shape[0] * 0.85, f"added audio ({cond_label(r.condition)})", color=INK2, fontsize=8)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.grid(False)
    ax.set_title(f"a  «{tr.text[:110]}…»", loc="left", fontsize=8)
    for i, (row, role) in enumerate(((twin, "twin"), (r, "hallucinated"))):
        ax = fig.add_subplot(gs[1 + i])
        occ = maps[f"{row.clip_id}|{row.condition}|{int(row.tok_pos)}|occ"]
        name, c = ROLE[role]
        ax.bar(np.arange(len(occ)) + 0.5, occ, width=0.9, color=c)
        ax.set_xlim(0, secs)
        ax.set_ylabel("Δlogit", fontsize=7)
        ax.set_title(f"{'b' if i == 0 else 'c'}  occlusion per second: “{row.word}”, {name} (audio share {row.audio_share:.2f})",
                     loc="left", fontsize=8)
        ax.axhline(0, color=INK2, linewidth=0.6)
    ax.set_xlabel("time (s)")
    ax = fig.add_subplot(gs[3])
    txt = np.abs(maps[f"{r.clip_id}|{r.condition}|{int(r.tok_pos)}|txt"]).copy()
    txt[:4] = 0
    k = len(txt)
    cols = [GRAY] * k
    p = int(twin.tok_pos)
    for j in (p - 1, p):
        if 0 <= j < k:
            cols[j] = BLUE
    ax.bar(range(k), txt, color=cols, width=0.85)
    bd = tk.byte_decoder
    labels = [bytes(bd[ch] for ch in tk.convert_ids_to_tokens(i)).decode("utf-8", "replace").replace(" ", "▁")
              if not tk.convert_ids_to_tokens(i).startswith("<|") else tk.convert_ids_to_tokens(i) for i in ids[:k]]
    ax.set_xticks(range(k), labels, rotation=90, fontsize=6)
    ax.set_ylabel("|Δlogit|", fontsize=7)
    ax.set_title(f"d  text occlusion for the hallucinated “{r.word}”: its twin and the token before it in blue (copy signature)",
                 loc="left", fontsize=8)
    ax.grid(axis="x", visible=False)
    save(fig, f"f3_caso_local_{split}")


def fig_local_cases(split, tag, run=None):
    """Casos (b)–(d) por regla fija: oclusión por segundo."""
    d = ROOT / "results/explanations" / (run or f"{split}{tag}")
    ev_path = ROOT / "results/final" / f"events_{split}{tag}.csv"
    if not (d / "tokens.parquet").exists() or not ev_path.exists():
        return
    tok = pd.read_parquet(d / "tokens.parquet")
    maps = np.load(d / "maps.npz")
    f = tok[tok.is_first_token]
    hall, real = f[f.role == "hallucinated"], f[f.role == "real_clean"]
    ev = pd.read_csv(ev_path, dtype={"clip_id": str})
    new = ev[ev.type == "nuevo"][["clip_id", "condition"]]
    hall_new = hall.astype({"clip_id": str}).merge(new, on=["clip_id", "condition"])
    cases = []
    if len(hall_new):
        cases.append(("b  most confident new-content word", hall_new.loc[hall_new.token_logprob.idxmax()], ORANGE))
    cases.append(("c  most confident correct word (clean clip)", real.loc[real.token_logprob.idxmax()], AQUA))
    med = real.audio_share.median()
    cases.append(("d  hallucinated word with the audio share closest to the real-word median",
                  hall.loc[(hall.audio_share - med).abs().idxmin()], ORANGE))
    fig, axs = plt.subplots(len(cases), 1, figsize=(9.6, 1.25 * len(cases) + 0.4), sharex=True)
    for ax, (title, r, c) in zip(np.atleast_1d(axs), cases):
        occ = np.asarray(maps[f"{r.clip_id}|{r.condition}|{int(r.tok_pos)}|occ"])
        ax.axvspan(r.speech_f0 / 100, r.speech_f1 / 100, color=BLUE, alpha=0.08, linewidth=0)
        ax.bar(np.arange(len(occ)) + 0.5, occ, width=0.9, color=c)
        ax.axhline(0, color=INK2, linewidth=0.6)
        ax.set_ylabel("Δlogit", fontsize=7)
        ax.set_title(f"{title}: “{r.word}” ({cond_label(r.condition)}, audio share {r.audio_share:.2f})", loc="left", fontsize=8)
    ax.set_xlim(0, 30)
    ax.set_xlabel("time (s); speech shaded blue")
    fig.tight_layout()
    save(fig, f"f7_casos_locales_{split}")


def fig_sanity(split, tag):
    s = ROOT / "results/sanity" / f"{split}{tag}"
    if (s / "cascading_randomization.parquet").exists():
        c = pd.read_parquet(s / "cascading_randomization.parquet")
        stages = list(dict.fromkeys(c.stage))
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
        ax = axs[0]
        for col_, lab, color in (("rho_ig", "IG (audio only)", ORANGE), ("rho_occ", "occlusion", AQUA),
                                 ("rho_attn", "cross-attention", BLUE)):
            if col_ not in c:
                continue
            m = c.groupby("stage", sort=False)[col_].median().reindex(stages)
            ax.plot(range(len(stages)), m.values, color=color, marker="o", markersize=4, label=lab)
            ref = c[c.stage == stages[-1]][f"{col_}_energy"].median()  # umbral A1 propio de cada método
            ax.axhline(ref, color=color, linestyle="--", linewidth=1, alpha=0.8)
        ax.plot([], [], color=GRAY, linestyle="--", linewidth=1, label="pass line: ρ(original, energy map)")
        ax.set_xticks(range(len(stages)), stages, rotation=20, fontsize=7)
        ax.set_ylabel("Spearman with the original map")
        ax.set_title("a  Cascading randomisation of the decoder", loc="left", fontsize=9)
        ax.legend(fontsize=7)
        if (s / "deletion_insertion.parquet").exists():
            di = pd.read_parquet(s / "deletion_insertion.parquet")
            di = di[di.informative]
            di["m"] = di.method.str.replace(r"random\d+", "random", regex=True)
            ax = axs[1]
            order = ["ig", "occlusion", "attention", "energy", "random"]
            for j, mode in enumerate(("deletion", "insertion")):
                v = [di[(di.m == m) & (di["mode"] == mode)].auc.values for m in order]
                pos = np.arange(len(order)) + (j - 0.5) * 0.36
                b = ax.boxplot(v, positions=pos, widths=0.3, showfliers=False, patch_artist=True,
                               medianprops=dict(color=INK))
                for patch in b["boxes"]:
                    patch.set_facecolor(BLUE if mode == "deletion" else AQUA)
                    patch.set_alpha(0.6)
            ax.set_xticks(range(len(order)), ["IG", "occlusion", "attention", "energy", "random"], fontsize=7, rotation=20)
            ax.set_ylabel("normalised AUC")
            ax.plot([], [], color=BLUE, linewidth=6, alpha=0.6, label="deletion (lower is better)")
            ax.plot([], [], color=AQUA, linewidth=6, alpha=0.6, label="insertion (higher is better)")
            ax.legend(fontsize=7)
            ax.set_title("b  Faithfulness: deleting/inserting 1 s chunks", loc="left", fontsize=9)
        fig.tight_layout()
        save(fig, f"f4_sanity_{split}")
    pt = ROOT / "results/sanity/ig_path_trace.parquet"
    if pt.exists():
        t = pd.read_parquet(pt)
        fig, ax = plt.subplots(figsize=(3.8, 3.0))
        for path, lab, color in (("joint", "audio + text (joint IG)", ORANGE), ("audio_only", "audio only", BLUE),
                                 ("text_only", "text only", AQUA)):
            g = t[t.path == path]
            ax.plot(g.alpha, g.logit, color=color, label=lab, linewidth=1.5)
        ax.set_xlabel("α (path from baseline to input)")
        ax.set_ylabel("token logit")
        ax.legend(fontsize=7)
        ax.set_title("c  Joint IG path", loc="left", fontsize=9)
        save(fig, "f5_ig_camino")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="_large-v3")
    a = ap.parse_args()
    require_split(a.split)
    for fn in (fig_conditions, fig_audio_share, fig_local_case, fig_local_cases, fig_sanity):
        try:
            fn(a.split, a.tag)
        except Exception as e:  # una figura rota no tumba las demás
            print(f"[{fn.__name__}] {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
