"""Figura 5: logit del token a lo largo del camino de IG (conjunto, sólo audio, sólo texto).

Clip y token fijos por regla: primer transcript `clean` de dev (orden del parquet), 4.º token de contenido.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.attribution import Explainer  # noqa: E402

P = ROOT / "data"
tr = pd.read_parquet(P / "processed/transcripts_dev_large-v3.parquet")
clips = pd.read_parquet(P / "processed/clips.parquet").set_index("clip_id")
r = tr[tr.condition == "clean"].iloc[0]
cl = clips.loc[r.clip_id]
audio, _ = sf.read(P / f"raw/fleurs/audio_{cl.pool}/{cl.pool}/{cl.file}", dtype="float32")
ids = [int(t) for t in r.token_ids]
k = int(r.n_prompt) + 3
ex = Explainer("openai/whisper-large-v3", dtype=torch.float16, attn_implementation="sdpa")
m = ex.mel(audio)
bm = ex.baseline_mel("silence", m)
E = ex.embed(torch.tensor(ids, device="cuda")[None])
bE = torch.zeros_like(E)
alphas = torch.linspace(0, 1, 201, device="cuda", dtype=torch.float16)
paths = {
    "joint": (lambda a: bm + a * (m - bm), lambda a: bE + a * (E - bE)),
    "audio_only": (lambda a: bm + a * (m - bm), lambda a: E.expand(len(a), -1, -1)),
    "text_only": (lambda a: m.expand(len(a), -1, -1), lambda a: bE + a * (E - bE)),
}
rows = []
with torch.no_grad():
    for name, (fm, fe) in paths.items():
        for chunk in alphas.split(8):
            a = chunk.view(-1, 1, 1)
            lg = ex.forward_logits(fm(a), fe(a))[:, k - 1, ids[k]].float().cpu().numpy()
            rows += [dict(path=name, alpha=float(x), logit=float(v)) for x, v in zip(chunk.cpu().numpy(), lg)]
out = ROOT / "results/sanity"
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_parquet(out / "ig_path_trace.parquet")
print("ok", r.clip_id, "token", k)
