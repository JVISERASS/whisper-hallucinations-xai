"""Control exploratorio (tras abrir test, sobre dev): repetición CON respaldo acústico.

La frase se repite de verdad en el audio: voz + 0.5 s de silencio + la misma voz. Si la segunda copia (real) tiene
un audio share tan bajo como la copia alucinada, el audio share mide «predecible por el texto», no «sin respaldo
acústico», y el detector (sobre todo la regla de borde) borraría repeticiones reales.

    .venv/bin/python scripts/control_repetition.py   → results/final/control_repetition_dev_large-v3.{parquet,json}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.asr import WhisperASR  # noqa: E402
from src.attribution import Explainer  # noqa: E402
from src.detection import edge_run_flags  # noqa: E402
from src.labeling import group_tokens_into_words, normalize  # noqa: E402
from src.phase2 import repetition_roles  # noqa: E402
from scripts.run_explanations import Ctx, tgt_vals  # noqa: E402

MODEL, SR, GAP = "openai/whisper-large-v3", 16_000, 0.5
OUT = ROOT / "results" / "final"


def main():
    clips = pd.read_parquet(ROOT / "data/processed/clips.parquet")
    clips = clips[clips.split == "dev"].sort_values("clip_id")
    tau = json.load(open(ROOT / "results/detector/thresholds_large-v3.json"))["audio_share"]
    waves = {}
    for c in clips.itertuples():
        y, _ = sf.read(ROOT / "data/raw/fleurs" / f"audio_{c.pool}" / c.pool / c.file, dtype="float32")
        waves[c.clip_id] = np.concatenate([y, np.zeros(int(GAP * SR), np.float32), y])

    asr = WhisperASR(MODEL)
    trs = asr.transcribe([waves[c] for c in clips.clip_id])
    tok = asr.tok
    del asr
    torch.cuda.empty_cache()

    ex = Explainer(MODEL, dtype=torch.float16, attn_implementation="sdpa")
    cx = Ctx(ex)
    rows = []
    for c, tr in tqdm(list(zip(clips.itertuples(), trs)), desc="repetición real"):
        ids, wave = tr.token_ids, waves[c.clip_id]
        pos = list(range(tr.n_prompt, len(ids)))
        mel = ex.mel(wave)
        bmel = torch.full_like(mel, float(mel.min()))
        E = ex.embed(torch.tensor(ids, device=ex.device)[None]).detach()
        Z = torch.zeros_like(E)
        enc_x, enc_b = cx.encode(mel), cx.encode(bmel)
        fxx, fbx, fxb, fbb = (tgt_vals(cx.decode(e, w), ids, pos)[0] for e, w in ((enc_x, E), (enc_b, E), (enc_x, Z), (enc_b, Z)))
        pa, pt = 0.5 * ((fxx - fbx) + (fxb - fbb)), 0.5 * ((fxx - fxb) + (fbx - fbb))
        share = {k: abs(pa[i]) / (abs(pa[i]) + abs(pt[i]) + 1e-12) for i, k in enumerate(pos)}
        lp = dict(zip(pos, tr.token_logprobs))

        raw = [w for w in group_tokens_into_words(ids, tok) if normalize(w.text)]
        hyp = [" ".join(normalize(w.text)) for w in raw]
        role = repetition_roles(normalize(c.reference), hyp)
        g = pd.DataFrame(dict(word=hyp, role=role, tok_start=[w.token_span[0] for w in raw]))
        g["audio_share"] = g.tok_start.map(share)
        g["token_logprob"] = g.tok_start.map(lp)
        g["edge_flag"] = edge_run_flags(g.audio_share.values, tau)
        g["clip_id"], g["text"] = c.clip_id, tr.text
        rows.append(g)

    df = pd.concat(rows, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "control_repetition_dev_large-v3.parquet")
    summarize()


def summarize():
    """Resumen de E8. Re-etiqueta los roles desde las palabras guardadas (corrección: empate → 1.ª copia)."""
    df = pd.read_parquet(OUT / "control_repetition_dev_large-v3.parquet")
    clips = pd.read_parquet(ROOT / "data/processed/clips.parquet").set_index("clip_id")
    tau = json.load(open(ROOT / "results/detector/thresholds_large-v3.json"))["audio_share"]
    parts = []
    for cid, g in df.groupby("clip_id", sort=False):
        g = g.copy()
        g["role"] = repetition_roles(normalize(clips.loc[cid].reference), list(g.word))
        g["edge_flag"] = edge_run_flags(g.audio_share.values, tau)
        parts.append(g)
    df = pd.concat(parts, ignore_index=True)
    n_ref = df.clip_id.map(clips.reference.map(lambda s: len(normalize(s))))
    both = df.groupby("clip_id").apply(lambda g: (g.role == "copia_2").sum() >= 0.8 * n_ref[g.index[0]])
    d2 = df[df.clip_id.isin(both[both].index)]
    from src.detection import load_words
    from src.stats import auroc
    w, _ = load_words("dev", "_large-v3")
    h = w[w.label == "hallucinated"].audio_share.dropna()
    c2 = d2[d2.role == "copia_2"].audio_share.dropna()
    summary = dict(
        n_clips=int(df.clip_id.nunique()), n_both_copies=int(both.sum()), tau=tau,
        **{f"share_median_{r}": float(d2[d2.role == r].audio_share.median()) for r in ("copia_1", "copia_2")},
        **{f"flag_rate_{r}": float((d2[d2.role == r].audio_share < tau).mean()) for r in ("copia_1", "copia_2")},
        **{f"edge_flag_rate_{r}": float(d2[d2.role == r].edge_flag.mean()) for r in ("copia_1", "copia_2")},
        **{f"prob_median_{r}": float(np.exp(d2[d2.role == r].token_logprob).median()) for r in ("copia_1", "copia_2")},
        share_median_hall_dev=float(h.median()),
        auroc_hall_vs_copia_2=auroc(np.r_[np.ones(len(h)), np.zeros(len(c2))], -np.r_[h.values, c2.values]),
    )
    df.to_parquet(OUT / "control_repetition_dev_large-v3.parquet")
    json.dump(summary, open(OUT / "control_repetition_dev_large-v3.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    summarize() if "--summarize" in sys.argv else main()
