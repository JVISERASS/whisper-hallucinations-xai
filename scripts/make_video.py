"""Vídeo divulgativo: alucinaciones de whisper-large-v3 en clips de test (audio + log-mel + texto).

No es parte del análisis: sólo muestra datos ya calculados (transcripts, etiquetas, Shapley de test).
Las palabras reales aparecen en el instante que estima `openai/whisper` (DTW sobre la atención cruzada de las
cabezas de alineamiento, con teacher forcing sobre los tokens guardados). Las alucinadas no tienen dónde anclarse
(DTW las amontona al final), así que se muestran a ritmo constante sobre el audio añadido: Whisper no transcribe
en directo, lee la ventana entera y luego escribe; el ritmo es sólo para leerlo.

    .venv/bin/python scripts/make_video.py            # prepara (GPU) y renderiza
    .venv/bin/python scripts/make_video.py --render   # sólo renderiza desde la caché
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.augment import SR, NoiseBank, build_waveform, speech_region  # noqa: E402

OUT = ROOT / "results" / "video"
CACHE = OUT / "cases.pkl"
MODEL = "openai/whisper-large-v3"

NOISE_ES = {"rain": "lluvia", "wind": "viento", "engine": "motor", "keyboard_typing": "tecleo",
            "vacuum_cleaner": "aspiradora", "washing_machine": "lavadora"}

# Ejemplos elegidos a mano entre los 87 eventos de test (uno por tipo de fallo).
CASES = [
    dict(clip_id="3266207371333290156", condition="noise_post_20",
         verdict="Repite la frase entera sobre la lluvia"),
    dict(clip_id="5573289715531667690", condition="floor_post_20",
         verdict="No hay nada que oír… y vuelve a escribir la frase"),
    dict(clip_id="9447070391229937571", condition="noise_post_20",
         verdict="Se inventa una pregunta que nadie ha dicho"),
    dict(clip_id="7412047350145559242", condition="noise_post_20",
         verdict="Se inventa un dato falso (Camboya no está en la UE)"),
    dict(clip_id="7103962852712612189", condition="noise_post_20",
         verdict="Entra en bucle hasta agotar los tokens"),
]


def added_label(condition: str, noise: str) -> str:
    kind, dur = condition.rsplit("_", 1)
    if kind == "floor_post":
        return f"{dur} s de casi-silencio (−60 dBFS)"
    return f"{dur} s de {NOISE_ES[noise]}"


# ---------------------------------------------------------------- preparación (GPU)
def word_times(model, feats, token_ids: list[int], n_prompt: int, n_samples: int) -> np.ndarray:
    """Instante (s) en que DTW asigna cada token de contenido (+ EOT), como openai/whisper/timing.py."""
    import torch
    from transformers.models.whisper.generation_whisper import _dynamic_time_warping, _median_filter

    ids = torch.tensor([token_ids], device=feats.device)
    with torch.no_grad():
        out = model(input_features=feats, decoder_input_ids=ids, output_attentions=True)
    heads = model.generation_config.alignment_heads
    w = torch.stack([out.cross_attentions[l][0, h] for l, h in heads]).float()  # (heads, L, 1500)
    w = w[:, :, : n_samples // 320]  # 2 frames mel por posición del encoder
    std, mean = torch.std_mean(w, dim=-2, keepdim=True)
    w = _median_filter((w - mean) / std, 7)
    matrix = w.mean(0)[n_prompt - 1 : -1].cpu().numpy()  # filas que predicen contenido + EOT
    text_idx, time_idx = _dynamic_time_warping(-matrix)
    jumps = np.pad(np.diff(text_idx), (1, 0), constant_values=1).astype(bool)
    return time_idx[jumps] / 50.0


def prepare():
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from scripts.build_dataset import load_speech

    clips = pd.read_parquet(ROOT / "data/processed/clips.parquet").set_index("clip_id")
    trs = pd.read_parquet(ROOT / "data/processed/transcripts_test_large-v3.parquet")
    words = pd.read_parquet(ROOT / "data/processed/words_test_large-v3.parquet")
    shap = pd.read_parquet(ROOT / "results/shapley/test_large-v3.parquet")
    bank = NoiseBank(sorted(str(p) for p in (ROOT / "data/raw/esc50/data").glob("*.parquet")))
    proc = WhisperProcessor.from_pretrained(MODEL)
    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.float16, attn_implementation="eager").to("cuda").eval()

    out = []
    for case in CASES:
        cid, cond = case["clip_id"], case["condition"]
        clip = clips.loc[cid]
        speech = load_speech(clip)
        wave = build_waveform(speech, cid, clip.noise_category, cond, bank)
        tr = trs[(trs.clip_id == cid) & (trs.condition == cond)].iloc[0]
        ids = [int(t) for t in tr.token_ids]
        assert len(wave) == tr.n_samples
        feats = proc.feature_extractor(wave, sampling_rate=SR, return_tensors="pt").input_features
        mel = feats[0, :, : len(wave) // 160].numpy()
        times = word_times(model, feats.to("cuda", torch.float16), ids, int(tr.n_prompt), len(wave))

        w = words[(words.clip_id == cid) & (words.condition == cond)].sort_values("word_idx")
        sh = shap[(shap.clip_id == cid) & (shap.condition == cond)].set_index("tok_pos").audio_share
        starts = list(w.tok_start) + [len(ids) - 1]
        items = []
        for k, r in enumerate(w.itertuples()):
            surface = proc.tokenizer.decode(ids[r.tok_start : starts[k + 1]]).strip()
            items.append(dict(text=surface, hall=r.label == "hallucinated",
                              t0=float(times[r.tok_start - tr.n_prompt]),
                              share=float(sh.get(r.tok_start, np.nan))))
        # «¿» / «¡» que el tokenizador pega al final de la palabra anterior pasan a la siguiente
        for a, b in zip(items, items[1:]):
            while a["text"] and a["text"][-1] in "¿¡":
                b["text"], a["text"] = a["text"][-1] + b["text"], a["text"][:-1].rstrip()
        s0, s1 = speech_region(len(speech), cond)
        out.append(dict(**case, wave=wave, mel=mel, words=items, reference=clip.reference,
                        speech=(s0 / SR, s1 / SR), added=added_label(cond, clip.noise_category)))
        print(cid, cond, f"{len(items)} palabras, {sum(i['hall'] for i in items)} alucinadas")

    # Cifras del cierre: sacadas de los resultados congelados de test, no escritas a mano.
    final = json.load(open(ROOT / "results/final/test_large-v3.json"))
    ev = pd.read_csv(ROOT / "results/final/events_test_large-v3.csv")
    wm = words.merge(shap.rename(columns={"tok_pos": "tok_start"}), on=["clip_id", "condition", "tok_start"])
    stats = dict(
        n_clips=final["H1_all"]["n_clips"],
        n_events=len(ev),
        n_events_10s_post=int(ev.condition.str.match(r".*_post_(10|20)$").sum()),
        share_hall=float(wm[wm.label == "hallucinated"].audio_share.median()),
        share_real=float(wm[wm.label == "real"].audio_share.median()),
        auroc_twin=final["H1_twin"]["auroc"],
        auroc_logprob=final["H1_twin"]["auroc_logprob"],
    )
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(cases=out, stats=stats), open(CACHE, "wb"))


# ---------------------------------------------------------------- render
W, H, FPS = 1920, 1080, 25
SPF = SR // FPS  # 640 muestras por fotograma: audio y vídeo cuadran exactos
X0, X1 = 100, 1820
MEL_Y0, MEL_Y1 = 230, 560
NOTE_Y = 600
TX_Y0, LINE_H, MAX_LINES = 660, 66, 4
BG = (13, 15, 21)
FG = (236, 238, 242)
MUTED = (132, 139, 155)
HALL = (255, 96, 84)
SPEECH = (88, 196, 178)
ADDED = (240, 176, 72)

FONT_DIR = Path("/usr/share/fonts/opentype/inter")


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / f"Inter-{weight}.otf"), size)


F_KICK, F_TITLE, F_WORD = font("SemiBold", 24), font("Bold", 46), font("Medium", 40)
F_SMALL, F_REF = font("Regular", 21), font("Regular", 22)


def mel_image(mel: np.ndarray, w: int, h: int, dim: float) -> np.ndarray:
    import matplotlib

    m = (mel - mel.min()) / (mel.max() - mel.min() + 1e-9)
    rgb = (matplotlib.colormaps["magma"](m[::-1])[..., :3] * 255).astype(np.uint8)
    img = np.asarray(Image.fromarray(rgb).resize((w, h), Image.BICUBIC)).astype(np.float32)
    return (img * dim).astype(np.uint8)


def legend(d: ImageDraw.ImageDraw, y: int):
    x = X1
    for label, col in (("alucinada: no está en el audio", HALL), ("palabra real", FG)):
        tw = d.textlength(label, font=F_SMALL)
        x -= tw
        d.text((x, y), label, font=F_SMALL, fill=col)
        x -= 26
        d.ellipse((x, y + 6, x + 14, y + 20), fill=col)
        x -= 34
    note = "barra bajo cada palabra = cuánto pesa el audio en ella (Shapley audio/texto)"
    d.text((X1 - d.textlength(note, font=F_SMALL), y + 32), note, font=F_SMALL, fill=MUTED)


def layout_words(words: list[dict]) -> list[tuple[int, int, int]]:
    """(x, línea, ancho) de cada palabra, con salto de línea."""
    tmp = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    space = tmp.textlength(" ", font=F_WORD)
    pos, x, line = [], X0, 0
    for w in words:
        tw = int(tmp.textlength(w["text"], font=F_WORD))
        if x + tw > X1 and x > X0:
            x, line = X0, line + 1
        pos.append((int(x), line, tw))
        x += tw + space
    return pos


def render_transcript(case: dict, pos, n: int) -> Image.Image:
    img = Image.new("RGB", (W, MAX_LINES * LINE_H + 10), BG)
    d = ImageDraw.Draw(img)
    if n == 0:
        return img
    first = max(0, pos[n - 1][1] - MAX_LINES + 1)  # desplaza para que se vea la última línea
    for w, (x, line, tw) in list(zip(case["words"], pos))[:n]:
        if line < first:
            continue
        y = (line - first) * LINE_H
        col = HALL if w["hall"] else FG
        d.text((x, y), w["text"], font=F_WORD, fill=col)
        if not np.isnan(w["share"]):
            bw = max(2, int(tw * min(1.0, w["share"] / 0.5)))
            d.rectangle((x, y + 52, x + bw, y + 57), fill=tuple(int(c * 0.75) for c in col))
    return img


class Clip:
    """Fotogramas de un ejemplo: 1 s quieto, el audio, y 3.5 s con el veredicto."""

    PRE, POST = 1.0, 3.5

    def __init__(self, case: dict, idx: int, n: int):
        self.case, self.dur = case, len(case["wave"]) / SR
        self.total = self.PRE + self.dur + self.POST
        self.pos = layout_words(case["words"])
        self.cache: dict[int, np.ndarray] = {}
        base = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(base)
        d.text((X0, 56), f"EJEMPLO {idx}/{n} · WHISPER-LARGE-V3 · CLIP DE TEST", font=F_KICK, fill=MUTED)
        legend(d, 22)
        title = f"Frase de {case['speech'][1] - case['speech'][0]:.1f} s + {case['added']} detrás"
        self.headers = []
        for text, col in ((title, FG), ("→ " + case["verdict"], HALL)):
            hd = Image.new("RGB", (X1 - X0, 64), BG)
            ImageDraw.Draw(hd).text((0, 0), text, font=F_TITLE, fill=col)
            self.headers.append(np.asarray(hd))
        # bandas de voz / audio añadido sobre el mel
        sx = lambda t: X0 + (X1 - X0) * t / self.dur  # noqa: E731
        self.sx = sx
        a, b = case["speech"]
        for (t0, t1), col, lab in (((a, b), SPEECH, "voz"), ((b, self.dur), ADDED, f"{case['added']} · aquí no hay voz")):
            d.rectangle((sx(t0), MEL_Y0 - 14, sx(t1) - 2, MEL_Y0 - 6), fill=col)
            d.text((sx(t0), MEL_Y0 - 46), lab, font=F_SMALL, fill=col)
        for t in range(0, int(self.dur) + 1, 5):
            d.line((sx(t), MEL_Y1 + 2, sx(t), MEL_Y1 + 10), fill=MUTED)
            d.text((sx(t) + 4, MEL_Y1 + 4), f"{t} s", font=F_SMALL, fill=MUTED)
        ref = f"Lo que de verdad se dice: «{case['reference']}»"
        while d.textlength(ref, font=F_REF) > X1 - X0:
            ref = ref[:-2] + "…"
        d.text((X0, 1012), ref, font=F_REF, fill=MUTED)
        self.base = np.asarray(base).copy()
        h, w = MEL_Y1 - MEL_Y0, X1 - X0
        self.mel_dim = mel_image(case["mel"], w, h, 0.38)
        self.mel_lit = mel_image(case["mel"], w, h, 1.0)
        self.base[MEL_Y0:MEL_Y1, X0:X1] = self.mel_dim
        self.t0 = self.reveal_times()
        note = Image.new("RGB", (W, 40), BG)
        ImageDraw.Draw(note).text((sx(b), 4), "Whisper lee los 30 s de golpe y luego escribe: aquí no hay voz que "
                                  "respalde lo que añade", font=F_SMALL, fill=ADDED)
        self.note = np.asarray(note)

    def reveal_times(self) -> np.ndarray:
        """Reales: instante DTW. Alucinadas: repartidas a ritmo constante sobre el audio añadido."""
        words, (_, b) = self.case["words"], self.case["speech"]
        hall = [i for i, w in enumerate(words) if w["hall"]]
        t = np.array([w["t0"] for w in words])
        span = self.dur - b - 0.5
        for k, i in enumerate(hall):
            t[i] = b + 0.3 + span * k / max(1, len(hall))
        return np.maximum.accumulate(t)  # el texto nunca retrocede

    def frame(self, t: float) -> np.ndarray:
        ta = min(max(t - self.PRE, 0.0), self.dur)
        n = int((self.t0 <= ta).sum()) if t >= self.PRE else 0
        if t >= self.PRE + self.dur:
            n = len(self.t0)
        if n not in self.cache:
            f = self.base.copy()
            tx = np.asarray(render_transcript(self.case, self.pos, n))
            f[TX_Y0 : TX_Y0 + tx.shape[0]] = tx
            self.cache[n] = f
        f = self.cache[n].copy()
        xp = int(self.sx(ta))
        f[MEL_Y0:MEL_Y1, X0:xp] = self.mel_lit[:, : xp - X0]
        if ta > self.case["speech"][1]:
            f[NOTE_Y : NOTE_Y + 40] = self.note
        hd = self.headers[t >= self.PRE + self.dur]
        f[92 : 92 + hd.shape[0], X0 : X0 + hd.shape[1]] = hd
        if t < self.PRE + self.dur:
            f[MEL_Y0 - 4 : MEL_Y1 + 2, max(X0, xp - 1) : xp + 2] = 255
        return f

    def audio(self) -> np.ndarray:
        z = lambda s: np.zeros(int(s * SR), np.float32)  # noqa: E731
        return np.concatenate([z(self.PRE), self.case["wave"], z(self.POST)])


def card(lines: list[tuple[str, ImageFont.FreeTypeFont, tuple]], y0: int = 300, gap: int = 26) -> np.ndarray:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    y = y0
    for text, f, col in lines:
        if text:
            d.text((X0 + 60, y), text, font=f, fill=col)
        y += f.size + gap
    return np.asarray(img)


def fade(f: np.ndarray, t: float, total: float, k: float = 0.4) -> np.ndarray:
    a = min(1.0, t / k, (total - t) / k)
    return f if a >= 1 else (f.astype(np.float32) * max(a, 0) + np.array(BG) * (1 - max(a, 0))).astype(np.uint8)


def render():
    data = pickle.load(open(CACHE, "rb"))
    cases, st = data["cases"], data["stats"]
    big, mid = font("Bold", 56), font("Regular", 34)
    segments: list[tuple[np.ndarray, callable]] = []  # (audio del segmento, t -> fotograma)

    def still(f: np.ndarray, dur: float):
        segments.append((np.zeros(int(dur * SR), np.float32), lambda t: fade(f, t, dur)))

    still(card([("Whisper lo dice dos veces", big, FG), ("", font("Regular", 4), FG),
                ("Qué escribe whisper-large-v3 cuando, tras la frase, sólo queda ruido o silencio.", mid, FG),
                ("", mid, FG),
                ("En rojo, las palabras alucinadas: texto que no está en el audio.", mid, HALL),
                ("Las palabras mal oídas son errores, no alucinaciones.", mid, MUTED),
                ("La barra bajo cada palabra es cuánto pesa el audio en ella (Shapley con 2 jugadores, audio y texto).",
                 font("Regular", 28), MUTED)]), 7.0)

    for i, c in enumerate(cases, 1):
        clip = Clip(c, i, len(cases))
        still(card([(f"Ejemplo {i}", font("SemiBold", 30), MUTED),
                    (f"Frase de {c['speech'][1] - c['speech'][0]:.1f} s + {c['added']} detrás", big, FG),
                    ("¿Qué transcribe Whisper?", mid, MUTED)], y0=380), 2.6)
        segments.append((clip.audio(), lambda t, cl=clip: fade(cl.frame(t), t, cl.total, 0.25)))

    pct = lambda x: f"{100 * x:.0f} %"  # noqa: E731
    still(card([("Lo que dicen los datos de test", big, FG), ("", font("Regular", 4), FG),
                (f"{st['n_events']} alucinaciones en {st['n_clips']} clips; {st['n_events_10s_post']} con 10–20 s de ruido o silencio detrás.", mid, FG),
                (f"Las palabras alucinadas casi no miran el audio: pesa un {pct(st['share_hall'])} frente a un {pct(st['share_real'])}", mid, FG),
                ("en las palabras reales (mediana). El resto lo pone el texto que Whisper ya ha escrito.", mid, FG),
                (f"Ese peso separa la alucinación de su copia real con AUROC {st['auroc_twin']:.2f} (la confianza del token: {st['auroc_logprob']:.2f}).", mid, HALL),
                ("", mid, FG),
                ("Más detalles en el informe: report/report.pdf", font("Regular", 28), MUTED)], y0=280), 10.0)

    # cada segmento ocupa un nº entero de fotogramas; su audio se rellena hasta cuadrar
    segments = [(np.pad(a, (0, -len(a) % SPF)), fn) for a, fn in segments]
    wav = OUT / "audio.wav"
    sf.write(wav, np.concatenate([a for a, _ in segments]), SR)

    mp4 = OUT / "whisper_alucinaciones.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", str(wav), "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n_frames = 0
    for a, fn in segments:
        for k in range(len(a) // SPF):
            proc.stdin.write(np.ascontiguousarray(fn(k / FPS)).tobytes())
        n_frames += len(a) // SPF
    proc.stdin.close()
    proc.wait()
    print(f"{mp4}  ({n_frames / FPS:.1f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true", help="sólo renderizar desde la caché")
    if not ap.parse_args().render or not CACHE.exists():
        prepare()
    render()
