"""Fase 2: todo el cómputo en GPU. Sólo produce datos crudos en results/phase2/;
el análisis va en scripts/phase2_analysis.py (CPU). Cada paso se salta si su salida ya existe, y los largos guardan
parciales cada 20 clips para reanudar si Colab se corta (src/phase2.Partial).

Usa clips de test de español (abierto una sola vez el 2026-12-02): hay que pasar OPEN_TEST=1.

    OPEN_TEST=1 python scripts/phase2_gpu.py verify   # Scorer.shapley == results/shapley congelado (3 transcripts)
    OPEN_TEST=1 python scripts/phase2_gpu.py f1       # repetición real (rep_same, rep_other), dev + test
    OPEN_TEST=1 python scripts/phase2_gpu.py f2       # disparo: P(EOT) y margen en el punto de decisión + oclusión
    OPEN_TEST=1 python scripts/phase2_gpu.py f6       # audio share con otra ausencia de texto (embedding medio), test
    OPEN_TEST=1 python scripts/phase2_gpu.py f5       # otros idiomas: selección + 13 condiciones + Shapley
    OPEN_TEST=1 python scripts/phase2_gpu.py f3       # cabezas de copia: puntuación, ablación en dev, elegida en test
    OPEN_TEST=1 python scripts/phase2_gpu.py f4a      # beam 5 + fallback, 13 condiciones
    OPEN_TEST=1 python scripts/phase2_gpu.py models   # large-v3-turbo y medium en español
    OPEN_TEST=1 python scripts/phase2_gpu.py f4b      # long-form sintético

`--model openai/whisper-small --limit 2` es una prueba rápida (escribe en results/phase2_smoke).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.phase2 as p2  # noqa: E402
from src.augment import CONDITIONS, NOISE_CATEGORIES, SEED, SR, build_waveform, rms  # noqa: E402
from src.labeling import normalize  # noqa: E402
from src.phase2 import (PROC, RAW, Partial, Scorer, condition_waves, label_clip, label_repetition, load_wave,  # noqa: E402
                        noise_bank, other_recordings, read_fleurs, repetition_waves, wer)
from src.splits import require_split  # noqa: E402
from src.targets import select_targets  # noqa: E402

TAG = "_large-v3"
POST_CONDS = ["clean", "floor_post_1", "floor_post_10", "floor_post_20", "noise_post_1", "noise_post_10", "noise_post_20"]
OFFICIAL = dict(num_beams=5, temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), compression_ratio_threshold=1.35,
                logprob_threshold=-1.0, no_speech_threshold=0.6)  # compresión 1.35 en HF ≈ 2.4 (gzip) en openai/whisper
LANGS = {"en_us": "en", "fr_fr": "fr", "gl_es": "gl", "ca_es": "ca"}
MODELS = {"turbo": "openai/whisper-large-v3-turbo", "medium": "openai/whisper-medium"}
ABLATION_CONDS = ["clean", "noise_post_10", "noise_post_20", "floor_post_10", "floor_post_20"]


def out_dir() -> Path:
    return p2.OUT


def done(path: Path) -> bool:
    if path.exists():
        print(f"  ya existe: {path.relative_to(ROOT)}")
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    return False


def clips_es(limit: int | None, splits: tuple[str, ...] = ("dev", "test")) -> pd.DataFrame:
    c = pd.read_parquet(PROC / "clips.parquet").sort_values("clip_id")
    c = c[c.split.isin(splits)]
    if limit:
        c = pd.concat([c[c.split == s].head(limit) for s in splits])
    return c


def spanish_wave_of(clips: pd.DataFrame):
    """`tr -> forma de onda` para transcripts de español (cachea la voz del último clip)."""
    bank, cache = noise_bank(), {}

    def wave_of(tr):
        c = clips.loc[tr.clip_id]
        if tr.clip_id not in cache:
            cache.clear()
            cache[tr.clip_id] = load_wave(c)
        return build_waveform(cache[tr.clip_id], tr.clip_id, c.noise_category, tr.condition, bank)
    return wave_of


# ---------------------------------------------------------------- verificación
def verify(sc: Scorer, limit):
    """Scorer.shapley debe reproducir el audio share congelado de scripts/shapley_all.py (misma fórmula, R10)."""
    if limit:
        print("  (prueba rápida con otro modelo: no aplica)")
        return
    clips = clips_es(None).set_index("clip_id")
    trs = pd.read_parquet(PROC / f"transcripts_test{TAG}.parquet")
    ref = pd.read_parquet(ROOT / "results" / "shapley" / f"test{TAG}.parquet")
    words = pd.read_parquet(PROC / f"words_test{TAG}.parquet")
    keys = words[words.label == "hallucinated"][["clip_id", "condition"]].drop_duplicates().head(3)
    wave_of = spanish_wave_of(clips)
    errs = []
    for k in keys.itertuples():
        tr = trs[(trs.clip_id == k.clip_id) & (trs.condition == k.condition)].iloc[0]
        new = sc.shapley(wave_of(tr), [int(t) for t in tr.token_ids], int(tr.n_prompt)).set_index("tok_pos").audio_share
        old = ref[(ref.clip_id == k.clip_id) & (ref.condition == k.condition)].set_index("tok_pos").audio_share
        errs.append(float((new - old.reindex(new.index)).abs().median()))
    print(f"  |Δ audio share| mediana por transcript: {[round(e, 4) for e in errs]}")
    assert max(errs) < 0.02, "Scorer.shapley no reproduce el audio share congelado"


# ---------------------------------------------------------------- F1
def f1(sc: Scorer, limit):
    path = out_dir() / "f1_words.parquet"
    if done(path):
        return
    clips = clips_es(limit)
    others = other_recordings(clips)
    part = Partial(out_dir() / "f1", ["words", "transcripts"], key_stream="transcripts")
    for c in tqdm([c for c in clips.itertuples() if c.clip_id not in part.done], desc="F1 repetición real"):
        waves = repetition_waves(c, others)
        trs = sc.asr.transcribe(list(waves.values()), batch_size=len(waves))
        words, trows = [], []
        for (cond, wave), tr in zip(waves.items(), trs):
            g = label_repetition(c.reference, tr.token_ids, sc.tok)
            sh = sc.shapley(wave, tr.token_ids, tr.n_prompt).set_index("tok_pos")
            lp = dict(zip(range(tr.n_prompt, len(tr.token_ids)), tr.token_logprobs))
            g["audio_share"] = g.tok_start.map(sh.audio_share)
            g["token_logprob"] = g.tok_start.map(lp)
            words += g.assign(clip_id=c.clip_id, split=c.split, condition=cond, n_ref=len(normalize(c.reference))).to_dict("records")
            second = others[c.clip_id].file if cond == "rep_other" else c.file
            trows.append(dict(clip_id=c.clip_id, split=c.split, condition=cond, text=tr.text, second_file=second))
        if c.clip_id in others and "rep_other" not in waves:  # hay otra grabación pero no cabe en 30 s: se cuenta
            trows.append(dict(clip_id=c.clip_id, split=c.split, condition="rep_other_too_long", text="", second_file=""))
        part.add(c.clip_id, words=words, transcripts=trows)
    part.finish({"words": path, "transcripts": out_dir() / "f1_transcripts.parquet"},
                {"words": ["clip_id", "condition", "word_idx"], "transcripts": ["clip_id", "condition"]})


# ---------------------------------------------------------------- F2
def decision_position(tr, words: pd.DataFrame) -> int:
    """Posición donde el modelo elige entre cerrar y seguir: 1.ª palabra alucinada o, si no hay, el EOT."""
    h = words[words.label == "hallucinated"]
    return int(h.tok_start.min()) if len(h) else len(tr.token_ids) - 1


def f2(sc: Scorer, limit):
    path = out_dir() / "f2_decision.parquet"
    if done(path):
        return
    clips = clips_es(limit).set_index("clip_id")
    trs = pd.concat([pd.read_parquet(PROC / f"transcripts_{s}{TAG}.parquet") for s in ("dev", "test")])
    words = pd.concat([pd.read_parquet(PROC / f"words_{s}{TAG}.parquet") for s in ("dev", "test")])
    trs = trs[trs.condition.isin(POST_CONDS) & trs.clip_id.isin(clips.index)]
    wg = dict(tuple(words.groupby(["clip_id", "condition"])))
    wave_of = spanish_wave_of(clips)
    part = Partial(out_dir() / "f2", ["occlusion", "decision"], key_stream="decision")
    for clip_id, g in tqdm([x for x in trs.groupby("clip_id") if x[0] not in part.done], desc="F2 disparo"):
        dec, occ = [], []
        n_speech = len(load_wave(clips.loc[clip_id]))
        for tr in g.itertuples():
            wave = wave_of(tr)
            ids = [int(t) for t in tr.token_ids]
            w = wg.get((tr.clip_id, tr.condition), pd.DataFrame(columns=["label", "tok_start"]))
            p = decision_position(tr, w)
            lg = sc.four_logits(wave, ids[: p + 1])  # causal: basta el prefijo
            row = {k: v[p - 1] for k, v in lg.items()}
            alt = int(torch.argmax(row["xx"][: sc.eot]))  # a*: mejor token de contenido (ids < EOT) con todo presente
            text_eot = torch.softmax(row["xx"][: sc.eot + 1], -1)  # P entre texto y EOT (sin especiales ni timestamps)
            rec = dict(clip_id=tr.clip_id, condition=tr.condition, split=tr.split, pos=p,
                       hallucinated=bool((w.label == "hallucinated").any()), chosen=ids[p], alt=alt,
                       p_eot=float(text_eot[sc.eot]), p_chosen=float(text_eot[ids[p]]) if ids[p] <= sc.eot else np.nan,
                       p_eot_full=float(torch.softmax(row["xx"], -1)[sc.eot]))
            for k, v in row.items():
                rec[f"m_{k}"] = float(v[sc.eot] - v[alt])
            dec.append(rec)
            if tr.condition in ("noise_post_20", "floor_post_20"):
                occ += occlusion_margin(sc, wave, ids[: p + 1], p, alt, n_speech, rec)
        part.add(clip_id, occlusion=occ, decision=dec)
    part.finish({"occlusion": out_dir() / "f2_occlusion.parquet", "decision": path},
                {"occlusion": ["clip_id", "condition", "second"], "decision": ["clip_id", "condition"]})


@torch.no_grad()
def occlusion_margin(sc: Scorer, wave, ids, p, alt, n_speech, rec) -> list[dict]:
    """Margen EOT − a* al tapar (suelo del log-mel) cada segundo del audio añadido, y todo él (second = −1)."""
    mel = sc.ex.mel(wave)
    floor = float(mel.min())
    f0, f1_ = n_speech // 160, len(wave) // 160
    spans = [(s, min(s + 100, f1_)) for s in range(f0, f1_, 100)] + [(f0, f1_)]
    mels = mel.repeat(len(spans), 1, 1)
    for i, (a, b) in enumerate(spans):
        mels[i, :, a:b] = floor
    E = sc.ex.embed(torch.tensor(ids, device=sc.ex.device)[None])
    out = []
    for b0 in range(0, len(spans), 8):
        lg = sc.decode(sc.encode(mels[b0 : b0 + 8]), E)[:, p - 1]
        for j, v in enumerate(lg):
            k = b0 + j
            out.append(dict(clip_id=rec["clip_id"], condition=rec["condition"], split=rec["split"],
                            second=-1 if k == len(spans) - 1 else k, margin=float(v[sc.eot] - v[alt]),
                            p_eot=float(torch.softmax(v[: sc.eot + 1], -1)[sc.eot])))
    return out


# ---------------------------------------------------------------- F6
def f6(sc: Scorer, limit):
    path = out_dir() / "f6_shapley_mean_test.parquet"
    if done(path):
        return
    clips = clips_es(limit).set_index("clip_id")
    trs = pd.read_parquet(PROC / f"transcripts_test{TAG}.parquet")
    words = pd.read_parquet(PROC / f"words_test{TAG}.parquet")
    keys = set(map(tuple, words[words.label == "hallucinated"][["clip_id", "condition"]].values))
    wanted = np.array([(c, k) in keys or k == "clean" for c, k in zip(trs.clip_id, trs.condition)], dtype=bool)
    trs = trs[trs.clip_id.isin(clips.index).values & wanted]
    wave_of = spanish_wave_of(clips)
    rows = [sc.shapley(wave_of(tr), [int(t) for t in tr.token_ids], int(tr.n_prompt), text_absent="mean")
            .assign(clip_id=tr.clip_id, condition=tr.condition) for tr in tqdm(list(trs.itertuples()), desc="F6")]
    pd.concat(rows, ignore_index=True).to_parquet(path)


# ---------------------------------------------------------------- F5 / modelos / F4a: 13 condiciones + Shapley
def run_conditions(sc: Scorer, clips: pd.DataFrame, out: Path, shapley: str = "all"):
    """Etiqueta las 13 condiciones y calcula Shapley (`all`: todos los transcripts; `hall`: con alucinación + clean)."""
    if done(out / "shapley.parquet"):
        return
    if clips.empty:
        print(f"  sin clips para {out.relative_to(ROOT)}")
        return
    bank = noise_bank()
    part = Partial(out, ["shapley", "words", "transcripts"], key_stream="transcripts")
    for c in tqdm([c for c in clips.itertuples() if c.clip_id not in part.done], desc=f"13 condiciones → {out.name}"):
        waves = condition_waves(c, CONDITIONS, bank)
        t, w = label_clip(sc, c, waves, c.split)
        hall = {r["condition"] for r in w if r["label"] == "hallucinated"}
        sh = []
        for tr in t:
            if shapley == "all" or tr["condition"] in hall or tr["condition"] == "clean":
                sh += sc.shapley(waves[tr["condition"]], tr["token_ids"], tr["n_prompt"]).assign(
                    clip_id=c.clip_id, condition=tr["condition"]).to_dict("records")
        part.add(c.clip_id, shapley=sh, words=w, transcripts=t)
    clips.to_parquet(out / "clips.parquet")
    part.finish({"transcripts": out / "transcripts.parquet", "words": out / "words.parquet", "shapley": out / "shapley.parquet"},
                {"transcripts": ["clip_id", "condition"], "words": ["clip_id", "condition", "word_idx"],
                 "shapley": ["clip_id", "condition", "tok_pos"]})


def select_language(sc: Scorer, lang: str, limit) -> pd.DataFrame:
    """Selección F5: clips ≤ 10 s, uno por frase (semilla), WER limpio ≤ 10 % con el modelo auditado, hasta 300.
    El pool son train + dev + test de FLEURS, como en español (build_dataset.cmd_select)."""
    path = out_dir() / "f5" / lang / "pool.parquet"
    d = RAW / f"fleurs_{lang}"
    if not path.exists():
        pool = read_fleurs(d, lang)
        pool = pool[pool.num_samples <= 10 * SR]
        pool = pool.sample(frac=1, random_state=SEED).drop_duplicates("id").sort_values("id").reset_index(drop=True)
        if limit:
            pool = pool.head(limit * 4)
        pool["wav"] = [str((d / f"audio_{p}" / p / f).relative_to(ROOT)) for p, f in zip(pool.pool, pool.file)]
        hyps = []
        for b in tqdm(range(0, len(pool), 16), desc=f"F5 pool {lang}"):
            rows = pool.iloc[b : b + 16]
            hyps += [t.text for t in sc.asr.transcribe([load_wave(r) for r in rows.itertuples()])]
        pool["clean_hyp"] = hyps
        pool["clean_wer"] = [wer(r, h) for r, h in zip(pool.raw, pool.clean_hyp)]
        path.parent.mkdir(parents=True, exist_ok=True)
        pool.to_parquet(path)
    pool = pd.read_parquet(path)
    elig = pool[pool.clean_wer <= 0.10]
    sel = elig.sample(n=min(300, len(elig)), random_state=SEED).sort_values("id").reset_index(drop=True)
    rng = np.random.default_rng(SEED)  # categoría de ruido por clip, como en español (build_dataset.cmd_select)
    return sel.assign(clip_id=sel.file.str.replace(".wav", "", regex=False), sentence_id=sel.id, reference=sel.raw,
                      noise_category=rng.choice(NOISE_CATEGORIES, size=len(sel)), split="test")


def f5(limit, model_name):
    for lang in ("en_us", "fr_fr", "gl_es", "ca_es"):
        out = out_dir() / "f5" / lang
        if (out / "shapley.parquet").exists():
            print(f"  ya existe: {lang}")
            continue
        if lang == "ca_es":  # regla F5: el primero de (gl_es, ca_es) con ≥ 150 clips elegibles
            gl = out_dir() / "f5" / "gl_es" / "pool.parquet"
            if gl.exists() and (pd.read_parquet(gl).clean_wer <= 0.10).sum() >= 150:
                print("  gl_es tiene ≥ 150 elegibles: ca_es no se usa")
                continue
        sc = Scorer(model_name, language=LANGS[lang])
        try:
            sel = select_language(sc, lang, limit)
            if lang == "gl_es" and len(sel) < 150 and not limit:
                print(f"  gl_es: sólo {len(sel)} elegibles (< 150): se pasa a ca_es")
                continue
            run_conditions(sc, sel.head(limit) if limit else sel, out)
        finally:
            del sc
            torch.cuda.empty_cache()


def models(limit, names: dict[str, str] = MODELS):
    for tag, name in names.items():
        sc = Scorer(name)
        try:
            run_conditions(sc, clips_es(limit, ("test",)), out_dir() / "models" / tag)  # Fi13: sólo test
        finally:
            del sc
            torch.cuda.empty_cache()


def f4a(limit, model_name):
    sc = Scorer(model_name, generate_kwargs=OFFICIAL)
    run_conditions(sc, clips_es(limit, ("test",)), out_dir() / "f4a_official", shapley="hall")  # Fi13: sólo test


# ---------------------------------------------------------------- F4b
GAPS = [0.5, 2, 5, 10, 20]


def build_sequences(clips: pd.DataFrame, bank, n_seq: int) -> list[dict]:
    """Secuencias de 5 clips de test, cada uno seguido de un hueco de ruido ESC-50 (10 dB por debajo de la voz);
    los 5 huecos son GAPS en orden aleatorio, así cada hueco aparece una vez por secuencia (F4b)."""
    rng = np.random.default_rng(SEED)
    seqs = []
    test = clips[clips.split == "test"].reset_index(drop=True)
    for s in range(n_seq):
        idx = rng.choice(len(test), size=len(GAPS), replace=False)
        gaps = [float(g) for g in rng.permutation(GAPS)]
        cat = NOISE_CATEGORIES[rng.integers(len(NOISE_CATEGORIES))]
        speech = [load_wave(test.iloc[i]) for i in idx]
        level = rms(np.concatenate(speech)) * 10 ** (-10 / 20)
        parts = []
        for y, gap in zip(speech, gaps):
            seg = bank.segment(cat, gap, rng)
            parts += [y, (seg * level / rms(seg)).astype(np.float32)]
        wave = np.concatenate(parts)
        wave = wave / max(1.0, np.abs(wave).max() / 0.99)
        seqs.append(dict(seq=s, clip_ids=[test.clip_id[i] for i in idx], refs=[test.reference[i] for i in idx],
                         gaps=gaps, noise_category=cat, wave=wave.astype(np.float32)))
    return seqs


@torch.no_grad()
def longform(sc: Scorer, wave: np.ndarray, condition_on_prev: bool, decoding: dict) -> tuple[str, str]:
    """Transcripción long-form secuencial de HF; devuelve el texto y el texto con timestamps."""
    feats = sc.ex.processor(wave, sampling_rate=SR, return_tensors="pt", truncation=False, padding="longest",
                            return_attention_mask=True)
    out = sc.ex.model.generate(feats.input_features.to(sc.ex.device, sc.ex.dtype),
                               attention_mask=feats.attention_mask.to(sc.ex.device), language="es", task="transcribe",
                               return_timestamps=True, condition_on_prev_tokens=condition_on_prev, **decoding)
    seq = out.sequences if hasattr(out, "sequences") else out
    text = sc.tok.batch_decode(seq, skip_special_tokens=True)[0].strip()
    with_ts = sc.tok.batch_decode(seq, skip_special_tokens=False, decode_with_timestamps=True)[0]
    return text, with_ts


def f4b(limit, model_name):
    path = out_dir() / "f4b_longform.parquet"
    if done(path):
        return
    sc = Scorer(model_name)
    seqs = build_sequences(clips_es(None), noise_bank(), n_seq=limit or 100)
    configs = {"greedy_noprev": (False, dict(num_beams=1, do_sample=False)),
               "greedy_prev": (True, dict(num_beams=1, do_sample=False)),
               "official_prev": (True, OFFICIAL)}
    rows = []
    for s in tqdm(seqs, desc="F4b long-form"):
        for name, (prev, dec) in configs.items():
            text, with_ts = longform(sc, s["wave"], prev, dec)
            rows.append(dict(seq=s["seq"], config=name, clip_ids=s["clip_ids"], refs=s["refs"], gaps=s["gaps"],
                             noise_category=s["noise_category"], duration=len(s["wave"]) / SR, text=text, text_ts=with_ts))
    pd.DataFrame(rows).to_parquet(path)


# ---------------------------------------------------------------- F3
def head_hooks(model, heads: list[tuple[int, int]]):
    """Ablación a cero de cabezas de auto-atención del decoder: anula su tramo antes de out_proj."""
    layers = model.model.decoder.layers
    hd = layers[0].self_attn.head_dim
    by_layer: dict[int, list[int]] = {}
    for l, h in heads:
        by_layer.setdefault(l, []).append(h)
    handles = []
    for l, hs in by_layer.items():
        def pre(mod, args, hs=hs):
            x = args[0].clone()
            for h in hs:
                x[..., h * hd : (h + 1) * hd] = 0
            return (x,) + tuple(args[1:])
        handles.append(layers[l].self_attn.out_proj.register_forward_pre_hook(pre))
    return handles


@torch.no_grad()
def copy_head_scores(sc: Scorer, limit) -> pd.DataFrame:
    """Atención media desde la posición previa a la palabra alucinada hacia su gemela, por cabeza (dev)."""
    words = pd.read_parquet(PROC / f"words_dev{TAG}.parquet")
    trs = pd.read_parquet(PROC / f"transcripts_dev{TAG}.parquet").set_index(["clip_id", "condition"])
    tg = select_targets(words, np.random.default_rng(SEED))
    hall = tg[(tg.role == "hallucinated") & (tg.twin_word_idx >= 0)]
    if limit:
        hall = hall[hall.clip_id.isin(hall.clip_id.unique()[:limit])]
    widx = words.set_index(["clip_id", "condition", "word_idx"]).tok_start
    wave_of = spanish_wave_of(clips_es(None).set_index("clip_id"))
    model = sc.ex.model
    model.set_attn_implementation("eager")
    L, H = model.config.decoder_layers, model.config.decoder_attention_heads
    acc, n = np.zeros((L, H)), 0
    try:
        for (clip, cond), g in tqdm(list(hall.groupby(["clip_id", "condition"])), desc="F3 puntuación"):
            tr = trs.loc[(clip, cond)]
            wave = wave_of(pd.Series(dict(clip_id=clip, condition=cond)))
            ids = torch.tensor([[int(t) for t in tr.token_ids]], device=sc.ex.device)
            out = model(input_features=sc.ex.mel(wave), decoder_input_ids=ids, output_attentions=True)
            att = torch.stack([a[0].float() for a in out.decoder_attentions])  # (L, H, T, T)
            for r in g.itertuples():
                q, t = int(r.tok_start), int(widx.loc[(clip, cond, r.twin_word_idx)])
                acc += att[:, :, q - 1, t].cpu().numpy()
                n += 1
    finally:
        model.set_attn_implementation("sdpa")
    s = acc / max(1, n)
    return pd.DataFrame([dict(layer=l, head=h, score=s[l, h], n_pairs=n) for l in range(L) for h in range(H)])


def ablation_eval(sc: Scorer, clips: pd.DataFrame, heads, others, bank) -> dict:
    """Con `heads` anuladas: palabras/eventos alucinados (condiciones post), WER limpio y cobertura de la 2.ª copia
    real (`rep_other`: fracción de palabras de la referencia escritas como copia_2)."""
    handles = head_hooks(sc.ex.model, heads)
    try:
        n_hall = n_events = errs = n_ref = n_rep = 0
        cov = 0.0
        for c in clips.itertuples():
            t, w = label_clip(sc, c, condition_waves(c, ABLATION_CONDS, bank), c.split)
            wd = pd.DataFrame(w)
            n_hall += int((wd.label == "hallucinated").sum())
            n_events += int(wd[wd.label == "hallucinated"].condition.nunique())
            ref = normalize(c.reference)
            errs += round(t[0]["wer"] * len(ref))  # t[0] = clean
            n_ref += len(ref)
            rep = repetition_waves(c, others).get("rep_other")
            if rep is not None:
                tr = sc.asr.transcribe([rep])[0]
                cov += (label_repetition(c.reference, tr.token_ids, sc.tok).role == "copia_2").sum() / max(1, len(ref))
                n_rep += 1
    finally:
        for h in handles:
            h.remove()
    return dict(n_hall=n_hall, n_events=n_events, clean_wer=errs / max(1, n_ref), rep_cov=cov / max(1, n_rep), n_rep=n_rep)


def f3(sc: Scorer, limit):
    o = out_dir()
    sp, ap, tp = o / "f3_head_scores.parquet", o / "f3_ablation_dev.parquet", o / "f3_ablation_test.parquet"
    if not sp.exists():
        sp.parent.mkdir(parents=True, exist_ok=True)
        copy_head_scores(sc, limit).to_parquet(sp)
    scores = pd.read_parquet(sp).sort_values("score", ascending=False)
    ranked = list(zip(scores["layer"], scores["head"]))
    clips = clips_es(limit)
    others = other_recordings(clips)
    bank = noise_bank()
    dev, test = clips[clips.split == "dev"], clips[clips.split == "test"]
    configs = [("base", 0, -1)] + [(kind, k, s) for k in (1, 2, 5, 10, 20)
                                   for kind, s in [("top", -1)] + [("random", i) for i in range(3)]]
    if not ap.exists():
        partial = ap.with_suffix(".partial.parquet")
        rows = pd.read_parquet(partial).to_dict("records") if partial.exists() else []
        seen = {(r["config"], r["k"], r["seed"]) for r in rows}
        for kind, k, seed in tqdm([c for c in configs if c not in seen], desc="F3 ablación dev"):
            heads = ranked[:k] if kind == "top" else (
                [ranked[i] for i in np.random.default_rng(SEED + seed).permutation(len(ranked))[:k]] if kind == "random" else [])
            rows.append(dict(config=kind, k=k, seed=seed, **ablation_eval(sc, dev, heads, others, bank)))
            pd.DataFrame(rows).to_parquet(partial)
        pd.DataFrame(rows).to_parquet(ap)
        partial.unlink(missing_ok=True)
    # Selección: entre las top-k con WER limpio +≤ 1 punto y cobertura de la 2.ª copia de
    # rep_other −≤ 5 puntos, la de mayor reducción de palabras alucinadas; si ninguna cumple, la de mayor reducción
    # igualmente, marcada `meets_dev_criteria=False` (se evalúa en test y se reporta como «no cumple»).
    ab = pd.read_parquet(ap)
    base = ab[ab.config == "base"].iloc[0]
    top = ab[ab.config == "top"].assign(reduction=lambda d: 1 - d.n_hall / max(1, base.n_hall))
    ok = top[(top.clean_wer - base.clean_wer <= 0.01) & (base.rep_cov - top.rep_cov <= 0.05)]
    chosen = (ok if len(ok) else top).sort_values(["reduction", "k"], ascending=[False, True]).iloc[0]
    if not tp.exists():
        k = int(chosen.k)
        rows = [dict(config="base", k=0, meets_dev_criteria=bool(len(ok)), **ablation_eval(sc, test, [], others, bank)),
                dict(config="top", k=k, meets_dev_criteria=bool(len(ok)), **ablation_eval(sc, test, ranked[:k], others, bank))]
        pd.DataFrame(rows).to_parquet(tp)


# ---------------------------------------------------------------- main
GPU_STEPS = ["verify", "f1", "f2", "f6", "f5", "f3", "f4a", "models", "f4b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=GPU_STEPS + ["all"])
    ap.add_argument("--model", default="openai/whisper-large-v3")
    ap.add_argument("--limit", type=int, default=None, help="prueba rápida: nº de clips por split")
    ap.add_argument("--models", default=None, help="tag=modelo,… para el paso models (por defecto turbo y medium)")
    a = ap.parse_args()
    require_split("test")  # F usa clips de test de español; exige OPEN_TEST=1
    if a.limit:  # las pruebas no pisan los resultados reales
        p2.OUT = ROOT / "results" / "phase2_smoke"
    out_dir().mkdir(parents=True, exist_ok=True)
    steps = GPU_STEPS if a.step == "all" else [a.step]
    sc = None
    for step in steps:
        t0 = time.time()
        print(f"=== {step}")
        if step in ("verify", "f1", "f2", "f6", "f3"):
            sc = sc or Scorer(a.model)
            {"verify": verify, "f1": f1, "f2": f2, "f6": f6, "f3": f3}[step](sc, a.limit)
        else:
            if sc is not None:
                del sc
                sc = None
                torch.cuda.empty_cache()
            names = dict(x.split("=") for x in a.models.split(",")) if a.models else MODELS
            {"f5": lambda: f5(a.limit, a.model), "f4a": lambda: f4a(a.limit, a.model),
             "models": lambda: models(a.limit, names), "f4b": lambda: f4b(a.limit, a.model)}[step]()
        prog = out_dir() / "progress.json"
        state = json.loads(prog.read_text()) if prog.exists() else {}
        prog.write_text(json.dumps({**state, step: round(time.time() - t0)}))
        print(f"=== {step}: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
