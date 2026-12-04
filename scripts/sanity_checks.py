"""Paso 6: sanity checks.

A1 Randomización en cascada de las capas del decoder (de la última hacia la primera): Spearman entre el
   mapa temporal original y el del modelo randomizado, comparado con Spearman(original, energía).
A2 Deletion / insertion por ventanas de 1 s según el orden de cada mapa (IG, oclusión, atención,
   energía, aleatorio).

Submuestra fija (semilla): hasta N primeros tokens por rol. Mapas a resolución de 1 s dentro del audio real.

Uso:
    python scripts/sanity_checks.py --n-per-role 25
"""
from __future__ import annotations

import argparse
import zlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.stats import spearmanr
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.attribution import FRAMES_PER_SEC, SR, Explainer  # noqa: E402
from src.augment import SEED, NoiseBank, build_waveform  # noqa: E402
from scripts.run_explanations import WIN, Ctx, tgt_vals  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"


def to_windows(frame_map: np.ndarray, n_frames: int) -> np.ndarray:
    n_win = int(np.ceil(n_frames / WIN))
    return np.array([np.abs(frame_map[w * WIN : (w + 1) * WIN]).sum() for w in range(n_win)])


def _reinit(module: torch.nn.Module, g: torch.Generator):
    for mod in module.modules():
        if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
            mod.weight.data.copy_((torch.randn(mod.weight.shape, generator=g) * 0.02).to(mod.weight))
            if getattr(mod, "bias", None) is not None:
                mod.bias.data.zero_()
        elif isinstance(mod, torch.nn.LayerNorm):
            mod.weight.data.fill_(1.0)
            mod.bias.data.zero_()


CASCADE = ["original", "top1", "top4", "top_half", "all_layers", "all+embeddings"]


def randomize_cascade(model, stage: str, done: set, seed: int):
    """Randomización en cascada acumulativa, de la salida hacia la entrada del decoder.

    top1 incluye la LayerNorm final; all+embeddings randomiza además los embeddings de token
    (atados a la capa de salida) y de posición: "todo el decoder". Cada capa se
    randomiza una sola vez con su propia semilla, así que las etapas son anidadas.
    """
    dec = model.model.decoder
    L = len(dec.layers)
    upto = {"original": 0, "top1": 1, "top4": 4, "top_half": L // 2, "all_layers": L, "all+embeddings": L}[stage]
    parts = [(f"layer{i}", dec.layers[i]) for i in range(L - upto, L)]
    if upto:
        parts.append(("final_ln", dec.layer_norm))
    if stage == "all+embeddings":
        parts += [("embed_tokens", dec.embed_tokens), ("embed_positions", dec.embed_positions)]
    for name, mod in parts:
        if name not in done:
            _reinit(mod, torch.Generator(device="cpu").manual_seed(seed + zlib.crc32(name.encode()) % 10_000))
            done.add(name)


def occlusion_windows(ex, cx, mel, ids, k: int, nf: int, repl: torch.Tensor) -> np.ndarray:
    """Caída del logit del token k al sustituir cada ventana de 1 s por `repl` (mismo tamaño que mel)."""
    E = ex.embed(torch.tensor(ids, device=ex.device)[None]).detach()
    n_win = int(np.ceil(nf / WIN))
    f_x = tgt_vals(cx.decode(cx.encode(mel), E), ids, [k])[0, 0]
    out = []
    for b in range(0, n_win, 8):
        batch = []
        for w in range(b, min(n_win, b + 8)):
            mm = mel.clone()
            mm[..., w * WIN:(w + 1) * WIN] = repl[..., w * WIN:(w + 1) * WIN]
            batch.append(mm)
        out.append(tgt_vals(cx.decode(cx.encode(torch.cat(batch)), E), ids, [k])[:, 0])
    return f_x - np.concatenate(out)


def curve_auc(vals: np.ndarray) -> float:
    return float(np.trapezoid(vals, dx=1.0 / (len(vals) - 1)))


def model_stability(rows: pd.DataFrame, a, load_wave) -> list[dict]:
    """Mapas de whisper-small para la misma palabra (mismo clip limpio, misma palabra y nº de aparición) vs large-v3."""
    ws = pd.read_parquet(PROC / "words_dev.parquet")
    wl = pd.read_parquet(PROC / f"words_dev{a.tag}.parquet")
    ts = pd.read_parquet(PROC / "transcripts_dev.parquet").set_index(["clip_id", "condition"])
    ex = Explainer("openai/whisper-small", dtype=torch.float16, attn_implementation="sdpa")
    cx = Ctx(ex)
    out = []
    for r in rows.itertuples():
        big = wl[(wl.clip_id == r.clip_id) & (wl.condition == "clean")]
        hit = big[big.tok_start == r.tok_pos]
        if hit.empty:
            continue
        word = hit.iloc[0].word
        occ_idx = int((big[big.word_idx < hit.iloc[0].word_idx].word == word).sum())
        small = ws[(ws.clip_id == r.clip_id) & (ws.condition == "clean") & (ws.word == word) & (ws.label == "real")]
        if len(small) <= occ_idx:
            continue
        k = int(small.iloc[occ_idx].tok_start)
        tr = ts.loc[(r.clip_id, "clean")]
        ids = [int(t) for t in tr.token_ids]
        mel = ex.mel(load_wave(r))
        nf = len(r.ig)  # misma resolución (ventanas) que el mapa de large-v3
        nfr = nf * WIN
        bmel = torch.full_like(mel, float(mel.min()))
        g = ex.integrated_gradients(mel, ids, [k], bmel, steps=a.ig_steps, chunk=2, schedule="adaptive", vary_text=False)[0]
        ig_s = to_windows(g.audio_frame_abs, nfr)[:nf]
        oc_s = np.abs(occlusion_windows(ex, cx, mel, ids, k, nfr, bmel))[:nf]
        at = cx.cross_attention(mel, torch.tensor(ids, device=ex.device)[None]).cpu().numpy()
        at_s = to_windows(np.repeat(at[k - 1], 2)[:nfr], nfr)[:nf]
        out.append(dict(clip_id=r.clip_id, word=word, rho_ig_model=spearmanr(r.ig, ig_s)[0],
                        rho_occ_model=spearmanr(r.occ, oc_s)[0], rho_attn_model=spearmanr(r.attn, at_s)[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="dev_large-v3")
    ap.add_argument("--model", default="openai/whisper-large-v3")
    ap.add_argument("--tag", default="_large-v3")
    ap.add_argument("--n-per-role", type=int, default=25)
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--ig-steps", type=int, default=64)
    a = ap.parse_args()

    expl_dir = ROOT / "results" / "explanations" / a.run
    tok = pd.read_parquet(expl_dir / "tokens.parquet")
    maps = np.load(expl_dir / "maps.npz")
    trs = pd.read_parquet(PROC / f"transcripts_dev{a.tag}.parquet").set_index(["clip_id", "condition"])
    clips = pd.read_parquet(PROC / "clips.parquet").set_index("clip_id")
    f = tok[tok.is_first_token & tok.ig_completeness_err.notna()]
    sub = f.groupby("role", group_keys=False).apply(
        lambda g: g.sample(n=min(a.n_per_role, len(g)), random_state=SEED)).reset_index(drop=True)
    print(sub.role.value_counts().to_string(), flush=True)

    ex = Explainer(a.model, dtype=torch.float16, attn_implementation="sdpa")
    cx = Ctx(ex)
    bank = NoiseBank(sorted(str(p) for p in (RAW / "esc50" / "data").glob("*.parquet")))
    rng = np.random.default_rng(SEED)

    def load_wave(r):
        clip = clips.loc[r.clip_id]
        speech, _ = sf.read(RAW / "fleurs" / f"audio_{clip.pool}" / clip.pool / clip.file, dtype="float32")
        return build_waveform(speech, r.clip_id, clip.noise_category, r.condition, bank)

    def load(r):
        tr = trs.loc[(r.clip_id, r.condition)]
        wave = load_wave(r)
        return ex.mel(wave), [int(t) for t in tr.token_ids]

    # ---------- A2: deletion / insertion ----------
    rows = []
    for r in tqdm(list(sub.itertuples()), desc="A2 deletion/insertion"):
        mel, ids = load(r)
        floor = float(mel.min())
        key = f"{r.clip_id}|{r.condition}|{r.tok_pos}"
        nf = int(r.n_frames)
        n_win = int(np.ceil(nf / WIN))
        if n_win < 3:
            continue
        E = ex.embed(torch.tensor(ids, device=ex.device)[None]).detach()
        orders = {
            "ig": np.argsort(-to_windows(maps[key + "|ig"], nf)),
            "occlusion": np.argsort(-maps[key + "|occ"]),
            "attention": np.argsort(-to_windows(maps[key + "|attn"], nf)),
            "energy": np.argsort(-to_windows(maps[f"{r.clip_id}|{r.condition}|energy"], nf)),
        }
        for i in range(a.n_random):
            orders[f"random{i}"] = rng.permutation(n_win)
        for name, order in orders.items():
            for mode in ("deletion", "insertion"):
                batch = []
                for s in range(n_win + 1):
                    if mode == "deletion":
                        mm = mel.clone()
                        for w in order[:s]:
                            mm[..., w * WIN : (w + 1) * WIN] = floor
                    else:
                        mm = torch.full_like(mel, floor)
                        mm[..., nf:] = mel[..., nf:]
                        for w in order[:s]:
                            mm[..., w * WIN : (w + 1) * WIN] = mel[..., w * WIN : (w + 1) * WIN]
                    batch.append(mm)
                vals = np.concatenate([tgt_vals(cx.decode(cx.encode(torch.cat(batch[b : b + 8])), E), ids, [r.tok_pos])[:, 0]
                                       for b in range(0, len(batch), 8)])
                # Extremos comunes a todos los métodos: f(x) (audio intacto) y f0 (todo tapado).
                f_x, f_0 = (vals[0], vals[-1]) if mode == "deletion" else (vals[-1], vals[0])
                rows.append(dict(clip_id=r.clip_id, condition=r.condition, tok_pos=r.tok_pos, role=r.role,
                                 method=name, mode=mode, f_x=f_x, f_0=f_0, informative=abs(f_x - f_0) >= 1.0,
                                 auc=curve_auc((vals - f_0) / (f_x - f_0 + 1e-9)), curve=vals.astype(np.float32)))
    out = ROOT / "results" / "sanity" / a.run
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out / "deletion_insertion.parquet")

    # ---------- A1: randomización en cascada ----------
    done: set = set()
    sub1 = sub.groupby("role", group_keys=False).apply(lambda g: g.head(max(5, a.n_per_role // 2)))
    rrows = []
    for stage in CASCADE:
        randomize_cascade(ex.model, stage, done, SEED)
        for r in tqdm(list(sub1.itertuples()), desc=f"A1 {stage}"):
            mel, ids = load(r)
            nf = int(r.n_frames)
            key = f"{r.clip_id}|{r.condition}|{r.tok_pos}"
            bmel = torch.full_like(mel, float(mel.min()))
            g = ex.integrated_gradients(mel, ids, [r.tok_pos], bmel, steps=a.ig_steps, chunk=2,
                                        schedule="adaptive", vary_text=False)[0]
            ig_w = to_windows(g.audio_frame_abs, nf)
            attn = cx.cross_attention(mel, torch.tensor(ids, device=ex.device)[None]).cpu().numpy()
            at_w = to_windows(np.repeat(attn[r.tok_pos - 1], 2)[:nf], nf)
            en_w = to_windows(maps[f"{r.clip_id}|{r.condition}|energy"], nf)
            oc_w = np.abs(occlusion_windows(ex, cx, mel, ids, r.tok_pos, nf, bmel))
            row = dict(clip_id=r.clip_id, condition=r.condition, tok_pos=r.tok_pos, role=r.role, stage=stage,
                       ig=ig_w, attn=at_w, occ=oc_w, energy=en_w, ig_completeness_err=g.completeness_err)
            if stage == "original":  # A4: estabilidad entre baselines (silencio del clip vs ruido rosa)
                pmel = ex.baseline_mel("pink", mel)
                gp = ex.integrated_gradients(mel, ids, [r.tok_pos], pmel, steps=a.ig_steps, chunk=2,
                                             schedule="adaptive", vary_text=False)[0]
                row.update(ig_pink=to_windows(gp.audio_frame_abs, nf),
                           occ_pink=np.abs(occlusion_windows(ex, cx, mel, ids, r.tok_pos, nf, pmel)),
                           ig_pink_completeness_err=gp.completeness_err)
            rrows.append(row)
    rr = pd.DataFrame(rrows)
    base = rr[rr.stage == "original"].set_index(["clip_id", "condition", "tok_pos"])
    res = []
    for r in rr.itertuples():
        b = base.loc[(r.clip_id, r.condition, r.tok_pos)]
        res.append(dict(clip_id=r.clip_id, role=r.role, stage=r.stage,
                        rho_ig=spearmanr(b.ig, r.ig)[0], rho_attn=spearmanr(b.attn, r.attn)[0],
                        rho_occ=spearmanr(b.occ, r.occ)[0],
                        rho_ig_energy=spearmanr(b.ig, r.energy)[0], rho_attn_energy=spearmanr(b.attn, r.energy)[0],
                        rho_occ_energy=spearmanr(b.occ, r.energy)[0]))
    pd.DataFrame(res).to_parquet(out / "cascading_randomization.parquet")
    st = rr[rr.stage == "original"]
    stab = [dict(clip_id=r.clip_id, role=r.role, tok_pos=r.tok_pos,
                 rho_ig_baseline=spearmanr(r.ig, r.ig_pink)[0], rho_occ_baseline=spearmanr(r.occ, r.occ_pink)[0])
            for r in st.itertuples()]
    pd.DataFrame(stab).to_parquet(out / "stability_baseline.parquet")

    # ---------- A4: estabilidad entre modelos (whisper-small vs large-v3) en palabras reales limpias ----------
    del ex, cx
    torch.cuda.empty_cache()
    stab_model = model_stability(st[st.role == "real_clean"], a, load_wave=lambda r: load_wave(r))
    pd.DataFrame(stab_model).to_parquet(out / "stability_model.parquet")
    print(pd.DataFrame(res).groupby("stage", sort=False)[["rho_ig", "rho_attn", "rho_ig_energy", "rho_attn_energy"]].median().round(3))


if __name__ == "__main__":
    main()
