"""Baseline (c): Silero VAD → recortar no-voz → re-transcribir (before/after).

Uso:
    python scripts/vad_baseline.py --split dev
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.asr import WhisperASR  # noqa: E402
from src.augment import CONDITIONS, NoiseBank, build_waveform, added_side  # noqa: E402
from src.labeling import group_tokens_into_words, label_words  # noqa: E402
from src.splits import require_split  # noqa: E402
from scripts.build_dataset import wer  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--model", default="openai/whisper-large-v3")
    ap.add_argument("--tag", default="_large-v3")
    a = ap.parse_args()
    require_split(a.split)
    clips = pd.read_parquet(PROC / "clips.parquet")
    clips = clips[clips.split == a.split]
    vad = load_silero_vad()
    asr = WhisperASR(a.model)
    bank = NoiseBank(sorted(str(p) for p in (RAW / "esc50" / "data").glob("*.parquet")))
    t_rows, w_rows = [], []
    for clip in tqdm(list(clips.itertuples()), desc="VAD"):
        speech, _ = sf.read(RAW / "fleurs" / f"audio_{clip.pool}" / clip.pool / clip.file, dtype="float32")
        waves, kept = [], []
        for c in CONDITIONS:
            w = build_waveform(speech, clip.clip_id, clip.noise_category, c, bank)
            ts = get_speech_timestamps(torch.from_numpy(w), vad, sampling_rate=16_000)
            seg = np.concatenate([w[t["start"] : t["end"]] for t in ts]) if ts else np.zeros(1600, np.float32)
            waves.append(seg)
            kept.append(len(seg) / len(w))
        trs = asr.transcribe(waves, batch_size=len(CONDITIONS))
        clean_ins: Counter = Counter()
        for cond, tr, k in zip(CONDITIONS, trs, kept):
            side = added_side(cond)
            labels = label_words(clip.reference, group_tokens_into_words(tr.token_ids, asr.tok),
                                 clean_ins if cond != "clean" else Counter(), added_side=side)
            if cond == "clean":
                clean_ins = Counter(x.word for x in labels if x.label == "insertion_error")
            t_rows.append(dict(clip_id=clip.clip_id, condition=cond, text=tr.text, wer=wer(clip.reference, tr.text),
                               frac_kept=k))
            w_rows += [dict(clip_id=clip.clip_id, condition=cond, word=x.word, label=x.label) for x in labels]
    out = ROOT / "results" / "vad"
    out.mkdir(parents=True, exist_ok=True)
    t, w = pd.DataFrame(t_rows), pd.DataFrame(w_rows)
    t.to_parquet(out / f"transcripts_{a.split}{a.tag}.parquet")
    w.to_parquet(out / f"words_{a.split}{a.tag}.parquet")
    print("alucinadas con VAD:", (w.label == "hallucinated").sum(), "| WER medio:", round(t.wer.mean(), 4))


if __name__ == "__main__":
    main()
