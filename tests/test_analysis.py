"""Seam: relisten(tokens, maps) — la ventana de voz es [speech_f0, speech_f1), también con audio delante."""
import numpy as np
import pandas as pd

from src.analysis import relisten


def test_reescucha_usa_la_ventana_de_voz_aunque_haya_silencio_delante():
    # 20 s de silencio delante: la voz ocupa los segundos 20–24. El pico de la alucinada y de su gemela
    # está en el segundo 22 → coincide; azar = 1/4 (4 segundos de voz), no 1/24.
    rows = [
        dict(clip_id="c", condition="silence_pre_20", role="hallucinated", word_idx=9, twin_word_idx=1, tok_offset=0,
             tok_pos=30, speech_f0=2000, speech_f1=2400),
        dict(clip_id="c", condition="silence_pre_20", role="twin", word_idx=1, twin_word_idx=9, tok_offset=0,
             tok_pos=10, speech_f0=2000, speech_f1=2400),
    ]
    occ_h, occ_t = np.zeros(25), np.zeros(25)
    occ_h[22], occ_t[22] = 1.0, 5.0
    occ_h[3] = 3.0  # pico mayor en el silencio: debe ignorarse
    maps = {"c|silence_pre_20|30|occ": occ_h, "c|silence_pre_20|10|occ": occ_t}

    hit, chance = relisten(pd.DataFrame(rows), maps)

    assert list(hit) == [True]
    assert list(chance) == [0.25]


def test_tipologia_distingue_copia_de_contenido_nuevo():
    from src.analysis import event_typology

    w = pd.DataFrame(
        [dict(clip_id="a", condition="noise_post_20", word_idx=i, word=x, label=l, audio_share=s)
         for i, (x, l, s) in enumerate([("la", "real", .4), ("guerra", "real", .4), ("fría", "real", .4),
                                         ("la", "hallucinated", .1), ("guerra", "hallucinated", .1),
                                         ("fría", "hallucinated", .1)])]
        + [dict(clip_id="b", condition="noise_post_20", word_idx=i, word=x, label=l, audio_share=s)
           for i, (x, l, s) in enumerate([("el", "real", .4), ("corazón", "real", .4),
                                           ("qué", "hallucinated", .2), ("es", "hallucinated", .2),
                                           ("la", "hallucinated", .2), ("ciencia", "hallucinated", .2)])]
    )

    ev = event_typology(w).set_index("clip_id")

    assert ev.loc["a", "type"] == "copia" and ev.loc["b", "type"] == "nuevo"
    assert ev.loc["a", "n_words"] == 3 and ev.loc["b", "audio_share"] == 0.2
