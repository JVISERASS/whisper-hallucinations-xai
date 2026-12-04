"""Whisper: transcripción greedy + puntuación teacher-forced."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

SR = 16_000
MAX_SAMPLES = 30 * SR
LANGUAGE = "es"


@dataclass
class Transcript:
    token_ids: list[int]  # secuencia completa: prompt + contenido + EOT
    n_prompt: int  # nº de tokens del prompt (SOT, es, transcribe, notimestamps)
    text: str
    token_logprobs: list[float]  # log-prob de cada token de contenido + EOT
    no_speech_prob: float
    avg_logprob: float


class WhisperASR:
    def __init__(self, model_name: str = "openai/whisper-small", device: str = "cuda", dtype=torch.float16,
                 language: str = LANGUAGE, generate_kwargs: dict | None = None, model=None, processor=None):
        """`model`/`processor` permiten reutilizar un modelo ya cargado (p. ej. el del Explainer) sin duplicarlo."""
        self.processor = processor or WhisperProcessor.from_pretrained(model_name)
        self.tok = self.processor.tokenizer
        self.model = model if model is not None else (
            WhisperForConditionalGeneration.from_pretrained(model_name, dtype=dtype).to(device).eval())
        device, dtype = self.model.device, self.model.dtype
        self.device, self.dtype = device, dtype
        self.language = language
        # Decodificación por defecto: greedy. F4a pasa beam 5 + fallback.
        self.generate_kwargs = generate_kwargs or dict(num_beams=1, do_sample=False)
        t = self.tok.convert_tokens_to_ids
        self.prompt_ids = [t("<|startoftranscript|>"), t(f"<|{language}|>"), t("<|transcribe|>"), t("<|notimestamps|>")]
        self.eot_id = self.tok.eos_token_id
        # En whisper-small/base el token es <|nocaptions|>; <|nospeech|> sólo existe en large-v3.
        # Si no existe, convert_tokens_to_ids devuelve unk (= EOT), que daría un no_speech_prob falso.
        ns = t("<|nospeech|>")
        self.nospeech_id = ns if ns != self.tok.unk_token_id else t("<|nocaptions|>")
        assert self.nospeech_id != self.tok.unk_token_id
        self.special_ids = set(self.tok.all_special_ids)

    # ---------- entrada ----------
    def features(self, audios: list[np.ndarray]) -> torch.Tensor:
        for a in audios:
            assert len(a) <= MAX_SAMPLES, "el clip excede la ventana de 30 s"
        feats = self.processor.feature_extractor(audios, sampling_rate=SR, return_tensors="pt").input_features
        return feats.to(self.device, self.dtype)

    # ---------- salida ----------
    @torch.no_grad()
    def generate_content_ids(self, feats: torch.Tensor) -> list[list[int]]:
        out = self.model.generate(
            feats,
            language=self.language,
            task="transcribe",
            return_timestamps=False,
            max_new_tokens=440,
            **self.generate_kwargs,
        )
        seqs = out.sequences if hasattr(out, "sequences") else out
        return [[int(t) for t in s.tolist() if int(t) not in self.special_ids and int(t) < self.eot_id] for s in seqs]

    @torch.no_grad()
    def score(self, feats: torch.Tensor, content_ids: list[list[int]]) -> list[Transcript]:
        """Forward teacher-forced sobre prompt + contenido + EOT."""
        seqs = [self.prompt_ids + c + [self.eot_id] for c in content_ids]
        L = max(len(s) for s in seqs)
        dec = torch.full((len(seqs), L), self.eot_id, dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            dec[i, : len(s)] = torch.tensor(s, device=self.device)
        logits = self.model(input_features=feats, decoder_input_ids=dec).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        out = []
        n_p = len(self.prompt_ids)
        for i, s in enumerate(seqs):
            # logp[i, k] predice el token k+1
            lps = [float(logp[i, k - 1, s[k]]) for k in range(n_p, len(s))]
            nsp = float(torch.softmax(logits[i, 0], -1)[self.nospeech_id])  # posición de SOT
            out.append(
                Transcript(
                    token_ids=s,
                    n_prompt=n_p,
                    text=self.tok.decode(s[n_p:-1]).strip(),
                    token_logprobs=lps,
                    no_speech_prob=nsp,
                    avg_logprob=float(np.mean(lps)),
                )
            )
        return out

    def transcribe(self, audios: list[np.ndarray], batch_size: int = 16) -> list[Transcript]:
        res: list[Transcript] = []
        for b in range(0, len(audios), batch_size):
            feats = self.features(audios[b : b + batch_size])
            res.extend(self.score(feats, self.generate_content_ids(feats)))
        return res
