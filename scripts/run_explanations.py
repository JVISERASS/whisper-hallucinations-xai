"""Paso 5: explicaciones con teacher forcing.

Por cada transcript con objetivos (alucinadas, gemelas, 3 reales por clip en `clean`):
  - Shapley exacto de 2 jugadores (audio, texto) → audio share, para todos los tokens objetivo.
  - Oclusión de audio: ventanas de 1 s, zona de voz y zona añadida (sustituidas por el suelo del clip).
  - Oclusión de texto: embedding de cada token previo a 0 (Δlogit por token).
  - IG sólo de audio (cuadratura adaptativa) en el primer token de cada palabra objetivo.
  - Cross-attention (media de cabezas, mitad superior de capas) — sólo comparación.

Uso:
    python scripts/run_explanations.py --model openai/whisper-large-v3 --tag _large-v3
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attribution import FRAMES_PER_SEC, SR, Explainer  # noqa: E402
from src.augment import SEED, NoiseBank, build_waveform, speech_region  # noqa: E402
from src.splits import require_split  # noqa: E402
from src.targets import select_targets  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
WIN = FRAMES_PER_SEC  # ventana de oclusión: 1 s


class Ctx:
    """Forwards cacheando el encoder para las oclusiones de texto."""

    def __init__(self, ex: Explainer):
        self.ex, self.m = ex, ex.model

    @torch.no_grad()
    def encode(self, mel):
        return self.m.model.encoder(mel).last_hidden_state

    @torch.no_grad()
    def decode(self, enc, emb):
        if enc.shape[0] != emb.shape[0]:
            enc = enc.expand(emb.shape[0], -1, -1) if enc.shape[0] == 1 else enc
            emb = emb.expand(enc.shape[0], -1, -1) if emb.shape[0] == 1 else emb
        return self.m(encoder_outputs=(enc,), decoder_inputs_embeds=emb).logits.float()

    @torch.no_grad()
    def cross_attention(self, mel, ids):
        self.m.set_attn_implementation("eager")
        try:
            out = self.m(input_features=mel, decoder_input_ids=ids, output_attentions=True)
            ca = out.cross_attentions  # tupla por capa: (1, heads, L, 1500)
            top = ca[len(ca) // 2:]
            return torch.stack([a[0].float().mean(0) for a in top]).mean(0)  # (L, 1500)
        finally:
            self.m.set_attn_implementation("sdpa")


def tgt_vals(logits, ids, pos):
    return np.array([[float(l[k - 1, ids[k]]) for k in pos] for l in logits])  # (B, T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-large-v3")
    ap.add_argument("--tag", default="_large-v3")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--no-ig", action="store_true")
    ap.add_argument("--ig-per-role", default="",
                    help='máx. primeros tokens con IG por transcript y rol, p. ej. "hallucinated=4,twin=4,real_clean=1"')
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    require_split(a.split)

    words = pd.read_parquet(PROC / f"words_{a.split}{a.tag}.parquet")
    trs = pd.read_parquet(PROC / f"transcripts_{a.split}{a.tag}.parquet").set_index(["clip_id", "condition"])
    clips = pd.read_parquet(PROC / "clips.parquet").set_index("clip_id")
    targets = select_targets(words, np.random.default_rng(SEED))
    print(targets.role.value_counts().to_string(), flush=True)

    ex = Explainer(a.model, dtype=torch.float16, attn_implementation="sdpa")
    cx = Ctx(ex)
    bank = NoiseBank(sorted(str(p) for p in (RAW / "esc50" / "data").glob("*.parquet")))
    outdir = ROOT / "results" / "explanations" / f"{a.split}{a.tag}"
    outdir.mkdir(parents=True, exist_ok=True)

    cap = {k: int(v) for k, v in (kv.split("=") for kv in a.ig_per_role.split(",") if kv)}
    rows, maps = [], {}
    groups = list(targets.groupby(["clip_id", "condition"]))[: a.limit or None]
    t0 = time.time()
    for (clip_id, cond), tg in tqdm(groups, desc="explicaciones"):
        clip, tr = clips.loc[clip_id], trs.loc[(clip_id, cond)]
        speech, _ = sf.read(RAW / "fleurs" / f"audio_{clip.pool}" / clip.pool / clip.file, dtype="float32")
        wave = build_waveform(speech, clip_id, clip.noise_category, cond, bank)
        s0, s1 = speech_region(len(speech), cond)
        n_frames = min(3000, int(np.ceil(len(wave) / SR * FRAMES_PER_SEC)))
        sp = (s0 * FRAMES_PER_SEC // SR, min(n_frames, int(np.ceil(s1 * FRAMES_PER_SEC / SR))))
        ids = [int(t) for t in tr.token_ids]
        ids_t = torch.tensor(ids, device=ex.device)[None]
        pos = sorted({k for r in tg.itertuples() for k in range(r.tok_start, r.tok_end)})
        firsts = sorted(set(tg.tok_start.astype(int)))
        if cap:
            ig_rng = np.random.default_rng(SEED + len(rows))
            firsts = sorted({int(x) for role, g in tg.groupby("role")
                             for x in ig_rng.permutation(g.tok_start.astype(int).values)[: cap.get(role, 0)]})

        mel = ex.mel(wave)
        floor = float(mel.min())
        bmel = torch.full_like(mel, floor)
        E = ex.embed(ids_t).detach()
        Z = torch.zeros_like(E)
        enc_x, enc_b = cx.encode(mel), cx.encode(bmel)

        # --- Shapley 2 jugadores ---
        fxx, fbx, fxb, fbb = (tgt_vals(cx.decode(e, w), ids, pos)[0] for e, w in ((enc_x, E), (enc_b, E), (enc_x, Z), (enc_b, Z)))
        phi_a = 0.5 * ((fxx - fbx) + (fxb - fbb))
        phi_t = 0.5 * ((fxx - fxb) + (fbx - fbb))

        # --- oclusión de audio: ventanas de 1 s + zonas ---
        n_win = int(np.ceil(n_frames / WIN))
        masks = [(w * WIN, min(n_frames, (w + 1) * WIN)) for w in range(n_win)]
        zones = {"speech": [sp]}
        if cond != "clean":
            zones["added"] = [(0, sp[0])] if sp[0] > 0 else [(sp[1], n_frames)]
        occ_sets = [[m_] for m_ in masks] + list(zones.values())
        occ_vals = []
        for b in range(0, len(occ_sets), 4):
            batch = []
            for spans in occ_sets[b : b + 4]:
                mm = mel.clone()
                for f0, f1 in spans:
                    mm[..., f0:f1] = floor
                batch.append(mm)
            occ_vals.append(tgt_vals(cx.decode(cx.encode(torch.cat(batch)), E), ids, pos))
        occ_vals = np.concatenate(occ_vals)  # (n_win + n_zonas, T)
        occ_win = fxx[None] - occ_vals[:n_win]  # caída del logit al tapar cada ventana
        zone_drop = {z: fxx - occ_vals[n_win + i] for i, z in enumerate(zones)}

        # --- oclusión de texto por token previo ---
        # El prompt (SOT, idioma, tarea, notimestamps) se mantiene (B6): sus filas quedan a 0.
        L, n_p = len(ids), int(tr.n_prompt)
        txt_drop = np.zeros((L - 1, len(pos)))
        for b in range(n_p, L - 1, 16):
            js = list(range(b, min(L - 1, b + 16)))
            Eb = E.repeat(len(js), 1, 1)
            for i, j in enumerate(js):
                Eb[i, j] = 0
            txt_drop[js] = fxx[None] - tgt_vals(cx.decode(enc_x, Eb), ids, pos)  # sólo j < k es causal

        # --- cross-attention ---
        attn = cx.cross_attention(mel, ids_t).cpu().numpy()  # (L, 1500)

        # --- IG sólo audio (primer token) ---
        ig = {}
        if not a.no_ig and firsts:
            for r in ex.integrated_gradients(mel, ids, firsts, bmel, steps=a.ig_steps, chunk=2,
                                             schedule="adaptive", vary_text=False):
                ig[r.target_pos] = r

        energy = (mel[0].float() - floor).mean(0).cpu().numpy()[:n_frames]
        gkey = f"{clip_id}|{cond}"
        maps[gkey + "|energy"] = energy.astype(np.float32)
        for r in tg.itertuples():
            for k in range(r.tok_start, r.tok_end):
                t = pos.index(k)
                key = f"{gkey}|{k}"
                maps[key + "|occ"] = occ_win[:, t].astype(np.float32)
                maps[key + "|txt"] = txt_drop[:k, t].astype(np.float32)
                maps[key + "|attn"] = np.repeat(attn[k - 1], 2)[:n_frames].astype(np.float32)
                row = dict(
                    clip_id=clip_id, condition=cond, word_idx=r.word_idx, word=r.word, label=r.label, role=r.role,
                    twin_word_idx=r.twin_word_idx, tok_pos=k, tok_offset=k - r.tok_start, is_first_token=k == r.tok_start,
                    token_logprob=float(tr.token_logprobs[k - tr.n_prompt]), no_speech_prob=float(tr.no_speech_prob),
                    avg_logprob=float(tr.avg_logprob),
                    f_xx=fxx[t], f_bx=fbx[t], f_xb=fxb[t], f_bb=fbb[t], phi_audio=phi_a[t], phi_text=phi_t[t],
                    audio_share=abs(phi_a[t]) / (abs(phi_a[t]) + abs(phi_t[t]) + 1e-12),
                    occ_speech=zone_drop["speech"][t], occ_added=zone_drop.get("added", np.full(len(pos), np.nan))[t],
                    n_frames=n_frames, speech_f0=sp[0], speech_f1=sp[1],
                )
                if k in ig:
                    g = ig[k]
                    fa = g.audio_frame_abs[:n_frames]
                    maps[key + "|ig"] = fa.astype(np.float32)
                    maps[key + "|ig_signed"] = g.audio_frame_signed[:n_frames].astype(np.float32)
                    row.update(
                        ig_completeness_err=g.completeness_err, ig_sum=g.sum_audio, ig_delta=g.f_x - g.f_base,
                        ig_in_speech=float(fa[sp[0]:sp[1]].sum() / (fa.sum() + 1e-12)),
                    )
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_parquet(outdir / "tokens.parquet")
    np.savez_compressed(outdir / "maps.npz", **maps)
    msg = f"{len(df)} tokens, {len(groups)} transcripts en {(time.time() - t0) / 60:.1f} min"
    if "ig_completeness_err" in df:
        msg += f" | IG completitud <5%: {(df.ig_completeness_err.dropna() < 0.05).mean():.1%}"
    print(msg)


if __name__ == "__main__":
    main()
