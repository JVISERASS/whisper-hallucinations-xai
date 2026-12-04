"""Explicaciones con teacher forcing sobre la transcripción fijada.

Notación: la secuencia del decoder es s = prompt + contenido + EOT. El token en la posición k
(k ≥ n_prompt) se explica a través del logit en la posición k-1 para s[k].

IG conjunto: un único camino x′ + α(x − x′) donde x = (log-mel, token embeddings de s[:k]) y
x′ = (log-mel baseline, embeddings a cero). Los posicionales no se escalan. Por completitud,
Σ A_audio + Σ A_texto ≈ f(x) − f(x′).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

SR = 16_000
FRAMES_PER_SEC = 100  # hop de 160 muestras
N_FRAMES = 3000


@dataclass
class IGResult:
    target_pos: int
    f_x: float
    f_base: float
    sum_audio: float  # Σ A_audio (con signo)
    sum_text: float
    abs_audio: float  # Σ |A_audio| (elemento a elemento)
    abs_text: float
    audio_frame_abs: np.ndarray  # (3000,) Σ_mel |A|
    audio_frame_signed: np.ndarray  # (3000,) Σ_mel A
    text_token_abs: np.ndarray  # (k,) Σ_d |A| por token previo
    text_token_signed: np.ndarray

    @property
    def audio_share(self) -> float:
        return self.abs_audio / (self.abs_audio + self.abs_text + 1e-12)

    @property
    def completeness_err(self) -> float:
        delta = self.f_x - self.f_base
        return abs(self.sum_audio + self.sum_text - delta) / (abs(delta) + 1e-12)


class Explainer:
    def __init__(self, model_name: str = "openai/whisper-small", device: str = "cuda", dtype=torch.float32,
                 attn_implementation: str = "eager"):
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_name, dtype=dtype, attn_implementation=attn_implementation
        ).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device, self.dtype = device, dtype
        self.embed = self.model.model.decoder.embed_tokens

    # ---------- entradas ----------
    def mel(self, audio: np.ndarray) -> torch.Tensor:
        f = self.processor.feature_extractor([audio], sampling_rate=SR, return_tensors="pt").input_features
        return f.to(self.device, self.dtype)  # (1, n_mels, 3000)

    def baseline_mel(self, kind: str, mel: torch.Tensor, seed: int = 1234) -> torch.Tensor:
        """Ausencia de audio. "silence" = suelo de log-mel del propio clip."""
        if kind == "silence":
            return torch.full_like(mel, float(mel.min()))
        if kind == "pink":
            return self.mel(pink_noise(30 * SR, dbfs=-60.0, seed=seed))
        raise ValueError(kind)

    def forward_logits(self, mel: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        return self.model(input_features=mel, decoder_inputs_embeds=emb).logits

    # ---------- IG ----------
    @torch.no_grad()
    def _path_values(self, base_mel, d_mel, emb_b, d_emb, token_ids, target_pos, alphas, chunk):
        vals = []
        for a in alphas.split(max(chunk, 8)):
            a_m = a.view(-1, 1, 1)
            lg = self.forward_logits(base_mel + a_m * d_mel, emb_b + a_m * d_emb)
            vals.append(torch.stack([lg[:, k - 1, token_ids[k]].float() for k in target_pos], 1))
        return torch.cat(vals)  # (n_alpha, T)

    def _adaptive_partition(self, f_grid: torch.Tensor, grid: torch.Tensor, steps: int):
        """Partición de [0,1] con igual variación de f por intervalo (media sobre objetivos).

        Es la misma integral de IG; sólo cambia la cuadratura (regla del punto medio no uniforme).
        """
        var = (f_grid[1:] - f_grid[:-1]).abs()
        var = var / (var.sum(0, keepdim=True) + 1e-12)
        w = var.mean(1).double() + 0.05 / len(var)  # suelo uniforme: ningún tramo queda vacío
        cdf = torch.cat([torch.zeros(1, device=w.device, dtype=w.dtype), w.cumsum(0)]) / w.sum()
        q = torch.linspace(0, 1, steps + 1, device=w.device, dtype=w.dtype)
        edges = np.interp(q.cpu().numpy(), cdf.cpu().numpy(), grid.double().cpu().numpy())
        edges = torch.tensor(edges, device=self.device)
        return ((edges[1:] + edges[:-1]) / 2).to(self.dtype), (edges[1:] - edges[:-1]).float()

    def integrated_gradients(self, audio_mel: torch.Tensor, token_ids: list[int], target_pos: list[int],
                             base_mel: torch.Tensor, steps: int = 32, chunk: int = 4,
                             schedule: str = "adaptive", n_probe: int = 128, vary_text: bool = True) -> list[IGResult]:
        """IG para varios tokens objetivo de la misma secuencia: el camino es común, sólo cambia la salida.

        schedule="uniform": punto medio con pasos iguales. "adaptive": se evalúa f en n_probe+1 puntos
        (sólo forward) y se colocan los `steps` gradientes donde f varía.
        """
        ids = torch.tensor(token_ids, device=self.device)[None]
        emb_x = self.embed(ids).detach()  # (1, L, d)
        emb_b = torch.zeros_like(emb_x) if vary_text else emb_x.clone()  # vary_text=False: IG sólo de audio
        d_mel, d_emb = audio_mel - base_mel, emb_x - emb_b
        if schedule == "uniform":
            alphas = (torch.arange(steps, device=self.device, dtype=self.dtype) + 0.5) / steps
            widths = torch.full((steps,), 1.0 / steps, device=self.device)
        else:
            grid = torch.linspace(0, 1, n_probe + 1, device=self.device, dtype=self.dtype)
            f_grid = self._path_values(base_mel, d_mel, emb_b, d_emb, token_ids, target_pos, grid, chunk)
            alphas, widths = self._adaptive_partition(f_grid, grid, steps)
        # `widths` ya incluye el ancho de cada intervalo: el gradiente acumulado es la integral
        T = len(target_pos)
        g_mel = torch.zeros((T,) + tuple(audio_mel.shape[1:]), device=self.device, dtype=torch.float32)
        g_emb = torch.zeros((T,) + tuple(emb_x.shape[1:]), device=self.device, dtype=torch.float32)
        for a, w in zip(alphas.split(chunk), widths.split(chunk)):
            a_m = a.view(-1, 1, 1)
            w_m = w.view(-1, 1, 1)
            mel_a = (base_mel + a_m * d_mel).requires_grad_(True)
            emb_a = (emb_b + a_m * d_emb).requires_grad_(True)
            logits = self.forward_logits(mel_a, emb_a)
            for t, k in enumerate(target_pos):
                out = logits[:, k - 1, token_ids[k]].sum()
                gm, ge = torch.autograd.grad(out, (mel_a, emb_a), retain_graph=t < T - 1)
                g_mel[t] += (gm.float() * w_m).sum(0)
                g_emb[t] += (ge.float() * w_m).sum(0)
            del logits, mel_a, emb_a
        with torch.no_grad():
            lx = self.forward_logits(audio_mel, emb_x).float()
            lb = self.forward_logits(base_mel, emb_b).float()
        res = []
        for t, k in enumerate(target_pos):
            A_mel = g_mel[t] * d_mel[0].float()  # (n_mels, 3000)
            A_emb = (g_emb[t] * d_emb[0].float())[:k]  # sólo tokens previos (causal)
            res.append(
                IGResult(
                    target_pos=k,
                    f_x=float(lx[0, k - 1, token_ids[k]]),
                    f_base=float(lb[0, k - 1, token_ids[k]]),
                    sum_audio=float(A_mel.sum()),
                    sum_text=float(A_emb.sum()),
                    abs_audio=float(A_mel.abs().sum()),
                    abs_text=float(A_emb.abs().sum()),
                    audio_frame_abs=A_mel.abs().sum(0).cpu().numpy(),
                    audio_frame_signed=A_mel.sum(0).cpu().numpy(),
                    text_token_abs=A_emb.abs().sum(-1).cpu().numpy(),
                    text_token_signed=A_emb.sum(-1).cpu().numpy(),
                )
            )
        return res


def pink_noise(n: int, dbfs: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    y = np.fft.irfft(spec / np.sqrt(f), n)
    y = y / np.sqrt(np.mean(y**2)) * 10 ** (dbfs / 20)
    return y.astype(np.float32)
