"""Paso 3 del plan: selección de clips, aumentación, transcripción y etiquetado.

Uso:
    python scripts/build_dataset.py select          # pool → 200 clips (WER limpio ≤ 10 %) + split
    python scripts/build_dataset.py label --split dev
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.asr import WhisperASR  # noqa: E402
from src.augment import CONDITIONS, EXTRA_CONDITIONS, NOISE_CATEGORIES, SEED, NoiseBank, build_waveform, added_side  # noqa: E402
from src.labeling import align, group_tokens_into_words, label_words, normalize  # noqa: E402
from src.splits import require_split  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
MAX_DUR = 10.0
N_CLIPS = 200
DEV_FRAC = 0.30
MAX_WER = 0.10


def load_speech(row) -> np.ndarray:
    y, sr = sf.read(RAW / "fleurs" / f"audio_{row.pool}" / row.pool / row.file, dtype="float32")
    assert sr == 16_000
    return y


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref), normalize(hyp)
    errs = sum(op != "match" for op, _, _ in align(r, h))
    return errs / max(1, len(r))


def cmd_select(model_name: str):
    rng = np.random.default_rng(SEED)
    frames = []
    for pool in ("train", "dev", "test"):
        d = pd.read_csv(RAW / "fleurs" / "data" / "es_419" / f"{pool}.tsv", sep="\t", header=None, quoting=3)
        d.columns = ["sentence_id", "file", "reference", "ref_norm_fleurs", "chars", "num_samples", "gender"]
        d["pool"] = pool
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["duration"] = df.num_samples / 16_000
    df = df[df.duration <= MAX_DUR]
    # una grabación por id de frase (semilla)
    df = df.sample(frac=1.0, random_state=SEED).drop_duplicates("sentence_id").sort_values("sentence_id")
    df = df.reset_index(drop=True)
    print(f"pool: {len(df)} ids de frase con clip ≤ {MAX_DUR} s")

    asr = WhisperASR(model_name)
    texts = []
    for b in tqdm(range(0, len(df), 32), desc="clean pool"):
        rows = df.iloc[b : b + 32]
        texts += [t.text for t in asr.transcribe([load_speech(r) for r in rows.itertuples()])]
    df["clean_hyp"] = texts
    df["clean_wer"] = [wer(r, h) for r, h in zip(df.reference, df.clean_hyp)]
    df["clip_id"] = df.file.str.replace(".wav", "", regex=False)
    df.to_parquet(OUT / f"pool_clean_{model_name.split('/')[-1]}.parquet")
    print(f"WER medio del pool limpio: {df.clean_wer.mean():.3f}; elegibles (≤{MAX_WER}): {(df.clean_wer <= MAX_WER).sum()}")

    elig = df[df.clean_wer <= MAX_WER]
    sel = elig.sample(n=min(N_CLIPS, len(elig)), random_state=SEED).sort_values("sentence_id").reset_index(drop=True)
    sel["noise_category"] = rng.choice(NOISE_CATEGORIES, size=len(sel))
    ids = rng.permutation(sel.sentence_id.unique())
    dev_ids = set(ids[: int(round(DEV_FRAC * len(ids)))])
    sel["split"] = np.where(sel.sentence_id.isin(dev_ids), "dev", "test")
    sel.to_parquet(OUT / "clips.parquet")
    print(sel.split.value_counts().to_string())


def cmd_expand():
    """Amplía a todos los clips elegibles. Los 200 originales conservan su split."""
    rng = np.random.default_rng(SEED + 1)
    pool = pd.read_parquet(OUT / "pool_clean_whisper-small.parquet")
    old = pd.read_parquet(OUT / "clips.parquet")
    new = pool[(pool.clean_wer <= MAX_WER) & ~pool.clip_id.isin(old.clip_id)].sort_values("sentence_id").reset_index(drop=True)
    new["noise_category"] = rng.choice(NOISE_CATEGORIES, size=len(new))
    ids = rng.permutation(new.sentence_id.unique())
    dev_ids = set(ids[: int(round(DEV_FRAC * len(ids)))])
    new["split"] = np.where(new.sentence_id.isin(dev_ids), "dev", "test")
    new["batch"], old["batch"] = "expansion", "original"
    allc = pd.concat([old, new], ignore_index=True)
    assert allc.sentence_id.is_unique
    allc.to_parquet(OUT / "clips.parquet")
    print(allc.groupby(["batch", "split"]).size().to_string())


def cmd_label(split: str, model_name: str, tag: str, extra: bool = False):
    require_split(split)
    conditions = EXTRA_CONDITIONS if extra else CONDITIONS
    if extra:
        tag = "_extra" + tag
    clips = pd.read_parquet(OUT / "clips.parquet")
    clips = clips[clips.split == split]
    bank = NoiseBank(sorted(str(p) for p in (RAW / "esc50" / "data").glob("*.parquet")))
    asr = WhisperASR(model_name)
    t_rows, w_rows = [], []
    for clip in tqdm(list(clips.itertuples()), desc=f"label {split}"):
        speech = load_speech(clip)
        waves = [build_waveform(speech, clip.clip_id, clip.noise_category, c, bank) for c in conditions]
        trs = asr.transcribe(waves, batch_size=len(conditions))
        clean_ins: Counter = Counter()
        for cond, tr in zip(conditions, trs):  # conditions[0] == "clean"
            words = group_tokens_into_words(tr.token_ids, asr.tok)
            side = added_side(cond)
            labels = label_words(clip.reference, words, clean_ins if cond != "clean" else Counter(), added_side=side)
            if cond == "clean":
                clean_ins = Counter(w.word for w in labels if w.label == "insertion_error")
            t_rows.append(
                dict(
                    clip_id=clip.clip_id, sentence_id=clip.sentence_id, condition=cond, split=split,
                    text=tr.text, token_ids=tr.token_ids, n_prompt=tr.n_prompt,
                    token_logprobs=tr.token_logprobs, no_speech_prob=tr.no_speech_prob,
                    avg_logprob=tr.avg_logprob, wer=wer(clip.reference, tr.text), n_samples=len(waves[conditions.index(cond)]),
                )
            )
            for k, w in enumerate(labels):
                s, e = w.token_span
                lp = tr.token_logprobs[s - tr.n_prompt : e - tr.n_prompt]
                w_rows.append(
                    dict(
                        clip_id=clip.clip_id, condition=cond, split=split, word_idx=k, word=w.word,
                        tok_start=s, tok_end=e, label=w.label,
                        first_token_logprob=lp[0], mean_token_logprob=float(np.mean(lp)),
                    )
                )
    pd.DataFrame(t_rows).to_parquet(OUT / f"transcripts_{split}{tag}.parquet")
    pd.DataFrame(w_rows).to_parquet(OUT / f"words_{split}{tag}.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "expand", "label"])
    ap.add_argument("--extra", action="store_true", help="condiciones exploratorias")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--tag", default="", help="sufijo de los ficheros (p. ej. _base)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "select":
        cmd_select(a.model)
    elif a.cmd == "expand":
        cmd_expand()
    else:
        cmd_label(a.split, a.model, a.tag, a.extra)
