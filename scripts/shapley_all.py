"""Audio share (Shapley 2 jugadores) para TODOS los tokens de todos los transcripts de un split.

Es la puntuación del detector (paso 7). Coste: 2 encoders + 4 decoders por transcript.

Uso:
    python scripts/shapley_all.py --split dev --tag _large-v3 [--extra]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attribution import Explainer  # noqa: E402
from src.augment import NoiseBank, build_waveform  # noqa: E402
from src.splits import require_split  # noqa: E402
from scripts.run_explanations import Ctx, tgt_vals  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-large-v3")
    ap.add_argument("--tag", default="_large-v3")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--extra", action="store_true")
    a = ap.parse_args()
    require_split(a.split)
    name = f"{a.split}{'_extra' if a.extra else ''}{a.tag}"
    trs = pd.read_parquet(PROC / f"transcripts_{name}.parquet")
    clips = pd.read_parquet(PROC / "clips.parquet").set_index("clip_id")
    ex = Explainer(a.model, dtype=torch.float16, attn_implementation="sdpa")
    cx = Ctx(ex)
    bank = NoiseBank(sorted(str(p) for p in (RAW / "esc50" / "data").glob("*.parquet")))
    rows = []
    speech_cache: dict[str, np.ndarray] = {}
    for tr in tqdm(list(trs.itertuples()), desc=f"shapley {name}"):
        clip = clips.loc[tr.clip_id]
        if tr.clip_id not in speech_cache:
            speech_cache.clear()
            speech_cache[tr.clip_id], _ = sf.read(RAW / "fleurs" / f"audio_{clip.pool}" / clip.pool / clip.file, dtype="float32")
        wave = build_waveform(speech_cache[tr.clip_id], tr.clip_id, clip.noise_category, tr.condition, bank)
        ids = [int(t) for t in tr.token_ids]
        pos = list(range(tr.n_prompt, len(ids)))  # contenido + EOT
        mel = ex.mel(wave)
        bmel = torch.full_like(mel, float(mel.min()))
        E = ex.embed(torch.tensor(ids, device=ex.device)[None]).detach()
        Z = torch.zeros_like(E)
        enc_x, enc_b = cx.encode(mel), cx.encode(bmel)
        fxx, fbx, fxb, fbb = (tgt_vals(cx.decode(e, w), ids, pos)[0] for e, w in ((enc_x, E), (enc_b, E), (enc_x, Z), (enc_b, Z)))
        pa = 0.5 * ((fxx - fbx) + (fxb - fbb))
        pt = 0.5 * ((fxx - fxb) + (fbx - fbb))
        for i, k in enumerate(pos):
            rows.append(dict(clip_id=tr.clip_id, condition=tr.condition, tok_pos=k, phi_audio=pa[i], phi_text=pt[i],
                             audio_share=abs(pa[i]) / (abs(pa[i]) + abs(pt[i]) + 1e-12)))
    out = ROOT / "results" / "shapley"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out / f"{name}.parquet")


if __name__ == "__main__":
    main()
