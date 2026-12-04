"""Fase 2: piezas comunes a F1–F6.

- `Scorer`: un único modelo cargado para transcribir (WhisperASR) y puntuar (Shapley de 2 jugadores).
- Construcción de las condiciones de repetición real (F1) y etiquetado por copia.
- Etiquetado de las 13 condiciones para cualquier conjunto de clips (F5: otros idiomas y modelos).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from src.asr import WhisperASR
from src.attribution import Explainer
from src.augment import SR, NoiseBank, added_side, build_waveform
from src.labeling import align, group_tokens_into_words, label_words, normalize

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
OUT = ROOT / "results" / "phase2"
REP_GAP = 0.5  # s de silencio entre las dos lecturas (F1)


# ---------------------------------------------------------------- audio
def wav_path(row) -> Path:
    """Ruta del .wav de un clip: columna `wav` (relativa a ROOT; idiomas nuevos) o el FLEURS es_419 original."""
    wav = getattr(row, "wav", None)
    if isinstance(wav, str) and wav:
        return ROOT / wav
    return RAW / "fleurs" / f"audio_{row.pool}" / row.pool / row.file


def load_wave(row) -> np.ndarray:
    y, sr = sf.read(wav_path(row), dtype="float32")
    assert sr == SR
    return y


def noise_bank() -> NoiseBank:
    return NoiseBank(sorted(str(p) for p in (RAW / "esc50" / "data").glob("*.parquet")))


def repetition_wave(first: np.ndarray, second: np.ndarray) -> np.ndarray | None:
    """Voz + REP_GAP s de silencio + segunda lectura; None si no cabe en la ventana de 30 s de Whisper."""
    if len(first) + len(second) + int(REP_GAP * SR) > 30 * SR:
        return None
    return np.concatenate([first, np.zeros(int(REP_GAP * SR), np.float32), second]).astype(np.float32)


FLEURS_COLS = ["id", "file", "raw", "norm", "chars", "num_samples", "gender"]


def read_fleurs(lang_dir: Path, lang: str, splits=("train", "dev", "test")) -> pd.DataFrame:
    frames = []
    for s in splits:
        f = lang_dir / "data" / lang / f"{s}.tsv"
        if f.exists():
            frames.append(pd.read_csv(f, sep="\t", header=None, names=FLEURS_COLS, quoting=3).assign(pool=s))
    return pd.concat(frames, ignore_index=True)


def other_recordings(clips: pd.DataFrame) -> dict[str, pd.Series]:
    """Otra grabación FLEURS (es_419) de la misma frase: distinto fichero; preferencia por otro género; luego por
    nombre. Devuelve la fila de la grabación, utilizable con `load_wave`."""
    pool = read_fleurs(RAW / "fleurs", "es_419")
    out = {}
    for c in clips.itertuples():
        cand = pool[(pool.id == c.sentence_id) & (pool.file != c.file)]
        if len(cand):
            out[c.clip_id] = cand.assign(same_gender=cand.gender == c.gender).sort_values(["same_gender", "file"]).iloc[0]
    return out


def repetition_waves(clip, others: dict) -> dict[str, np.ndarray]:
    """Condiciones de F1 para un clip: `rep_same` y, si hay otra grabación y cabe, `rep_other`."""
    speech = load_wave(clip)
    waves = {"rep_same": repetition_wave(speech, speech)}
    if clip.clip_id in others:
        waves["rep_other"] = repetition_wave(speech, load_wave(others[clip.clip_id]))
    return {k: v for k, v in waves.items() if v is not None}


class Partial:
    """Filas por clip con volcado periódico a disco, para reanudar un paso largo si Colab se corta.

    Varios flujos (p. ej. transcripts, words, shapley) se vuelcan juntos; el flujo `key_stream` (el último que se
    escribe) decide qué clips están hechos. Al terminar se quitan duplicados y se escriben los ficheros finales.
    """

    def __init__(self, out_dir: Path, streams: list[str], key_stream: str, every: int = 20):
        self.dir, self.streams, self.key_stream, self.every = out_dir, streams, key_stream, every
        self.rows = {s: (pd.read_parquet(self._p(s)).to_dict("records") if self._p(s).exists() else []) for s in streams}
        self.done = {r["clip_id"] for r in self.rows[key_stream]}
        self.n = 0

    def _p(self, s: str) -> Path:
        return self.dir / f"{s}.partial.parquet"

    def add(self, clip_id: str, **rows: list[dict]):
        for s, r in rows.items():
            self.rows[s] += r
        self.done.add(clip_id)
        self.n += 1
        if self.n % self.every == 0:
            self.flush()

    def flush(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        for s in sorted(self.streams, key=lambda s: s == self.key_stream):  # la clave, la última
            if self.rows[s]:
                pd.DataFrame(self.rows[s]).to_parquet(self._p(s))

    def finish(self, final: dict[str, Path], dedup: dict[str, list[str]]):
        for s, path in final.items():
            df = pd.DataFrame(self.rows[s])
            if len(df):
                df = df.drop_duplicates(dedup[s], keep="last")
            df.to_parquet(path)
        for s in self.streams:
            self._p(s).unlink(missing_ok=True)


# ---------------------------------------------------------------- modelo
class Scorer:
    """Transcribe y puntúa con el mismo modelo en GPU (evita cargar dos copias de large-v3)."""

    def __init__(self, model_name: str = "openai/whisper-large-v3", language: str = "es",
                 generate_kwargs: dict | None = None, dtype=torch.float16):
        self.ex = Explainer(model_name, dtype=dtype, attn_implementation="sdpa")
        self.asr = WhisperASR(model_name, language=language, generate_kwargs=generate_kwargs,
                              model=self.ex.model, processor=self.ex.processor)
        self.tok = self.asr.tok
        self.eot = self.asr.eot_id
        self.model_name = model_name
        self.batch = 4 if (generate_kwargs or {}).get("num_beams", 1) > 1 else 16  # beam 5 multiplica la memoria

    @torch.no_grad()
    def encode(self, mel: torch.Tensor) -> torch.Tensor:
        return self.ex.model.model.encoder(mel).last_hidden_state

    @torch.no_grad()
    def decode(self, enc: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if enc.shape[0] != emb.shape[0]:
            enc = enc.expand(emb.shape[0], -1, -1) if enc.shape[0] == 1 else enc
            emb = emb.expand(enc.shape[0], -1, -1) if emb.shape[0] == 1 else emb
        return self.ex.model(encoder_outputs=(enc,), decoder_inputs_embeds=emb).logits.float()

    def text_absent(self, emb: torch.Tensor, kind: str) -> torch.Tensor:
        """Ausencia del texto: embeddings a cero (B6/B9) o el embedding medio del vocabulario (F6)."""
        if kind == "zero":
            return torch.zeros_like(emb)
        if kind == "mean":
            return self.ex.embed.weight.mean(0).to(emb.dtype).expand_as(emb).clone()
        raise ValueError(kind)

    @torch.no_grad()
    def four_logits(self, wave: np.ndarray, ids: list[int], text_absent: str = "zero") -> dict[str, torch.Tensor]:
        """Logits (L, V) con audio/texto presentes (x) o ausentes (b): claves xx, bx, xb, bb (audio, texto)."""
        mel = self.ex.mel(wave)
        bmel = torch.full_like(mel, float(mel.min()))
        E = self.ex.embed(torch.tensor(ids, device=self.ex.device)[None]).detach()
        Z = self.text_absent(E, text_absent)
        enc_x, enc_b = self.encode(mel), self.encode(bmel)
        return {k: self.decode(e, t)[0] for k, e, t in (("xx", enc_x, E), ("bx", enc_b, E), ("xb", enc_x, Z), ("bb", enc_b, Z))}

    def shapley(self, wave: np.ndarray, ids: list[int], n_prompt: int, text_absent: str = "zero") -> pd.DataFrame:
        """Shapley exacto de 2 jugadores del logit de cada token de contenido (+ EOT), como scripts/shapley_all.py."""
        lg = self.four_logits(wave, ids, text_absent)
        pos = list(range(n_prompt, len(ids)))
        idx = torch.tensor(pos, device=lg["xx"].device)
        tgt = torch.tensor([ids[k] for k in pos], device=lg["xx"].device)
        f = {k: v[idx - 1, tgt].cpu().numpy() for k, v in lg.items()}
        pa = 0.5 * ((f["xx"] - f["bx"]) + (f["xb"] - f["bb"]))
        pt = 0.5 * ((f["xx"] - f["xb"]) + (f["bx"] - f["bb"]))
        return pd.DataFrame(dict(tok_pos=pos, phi_audio=pa, phi_text=pt,
                                 audio_share=np.abs(pa) / (np.abs(pa) + np.abs(pt) + 1e-12)))


# ---------------------------------------------------------------- etiquetado
def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref), normalize(hyp)
    return sum(op != "match" for op, _, _ in align(r, h)) / max(1, len(r))


def label_repetition(reference: str, token_ids: list[int], tok) -> pd.DataFrame:
    """Palabras de un transcript de repetición real: `copia_1` / `copia_2` si se alinean con la 1.ª / 2.ª lectura
    de la referencia (repetida dos veces), `otra` si no."""
    raw = [w for w in group_tokens_into_words(token_ids, tok) if normalize(w.text)]
    hyp = [" ".join(normalize(w.text)) for w in raw]
    return pd.DataFrame(dict(word_idx=range(len(raw)), word=hyp, role=repetition_roles(normalize(reference), hyp),
                             tok_start=[w.token_span[0] for w in raw]))


def repetition_roles(ref: list[str], hyp: list[str]) -> list[str]:
    """Rol de cada palabra de la hipótesis frente a la referencia leída dos veces. Si Whisper sólo escribe una copia,
    el empate se resuelve hacia la **primera** (alineando al revés: `align` coloca los huecos lo más tarde posible)."""
    n, m = 2 * len(ref), len(hyp)
    role = ["otra"] * m
    for op, i, j in align((ref + ref)[::-1], hyp[::-1]):
        if op == "match":
            role[m - 1 - j] = "copia_1" if n - 1 - i < len(ref) else "copia_2"
    return role


def label_clip(sc: Scorer, clip, waves: dict[str, np.ndarray], split: str) -> tuple[list[dict], list[dict]]:
    """Transcribe y etiqueta las condiciones de un clip como scripts/build_dataset.py (`clean` va primero)."""
    conds = list(waves)
    assert conds[0] == "clean"
    trs = sc.asr.transcribe([waves[c] for c in conds], batch_size=min(len(conds), sc.batch))
    t_rows, w_rows, clean_ins = [], [], Counter()
    for cond, tr in zip(conds, trs):
        words = group_tokens_into_words(tr.token_ids, sc.tok)
        labels = label_words(clip.reference, words, clean_ins if cond != "clean" else Counter(), added_side=added_side(cond))
        if cond == "clean":
            clean_ins = Counter(w.word for w in labels if w.label == "insertion_error")
        t_rows.append(dict(clip_id=clip.clip_id, sentence_id=clip.sentence_id, condition=cond, split=split, text=tr.text,
                           token_ids=tr.token_ids, n_prompt=tr.n_prompt, token_logprobs=tr.token_logprobs,
                           no_speech_prob=tr.no_speech_prob, avg_logprob=tr.avg_logprob,
                           wer=wer(clip.reference, tr.text), n_samples=len(waves[cond])))
        for k, w in enumerate(labels):
            s, e = w.token_span
            lp = tr.token_logprobs[s - tr.n_prompt : e - tr.n_prompt]
            w_rows.append(dict(clip_id=clip.clip_id, condition=cond, split=split, word_idx=k, word=w.word, tok_start=s,
                               tok_end=e, label=w.label, first_token_logprob=lp[0], mean_token_logprob=float(np.mean(lp))))
    return t_rows, w_rows


def condition_waves(clip, conditions: list[str], bank: NoiseBank) -> dict[str, np.ndarray]:
    speech = load_wave(clip)
    return {c: build_waveform(speech, clip.clip_id, clip.noise_category, c, bank) for c in conditions}


def shapley_transcripts(sc: Scorer, trs: pd.DataFrame, waves_of, text_absent: str = "zero", only=None) -> pd.DataFrame:
    """Shapley de todos los tokens de los transcripts (`waves_of(row) -> wave`). `only(row) -> bool` filtra."""
    rows = []
    for tr in trs.itertuples():
        if only is not None and not only(tr):
            continue
        d = sc.shapley(waves_of(tr), [int(t) for t in tr.token_ids], int(tr.n_prompt), text_absent)
        rows.append(d.assign(clip_id=tr.clip_id, condition=tr.condition))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
