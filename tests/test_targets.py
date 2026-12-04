"""Seam: select_targets(words) — emparejamiento alucinada ↔ gemela real."""
import numpy as np
import pandas as pd

from src.targets import select_targets


def transcript(clip, cond, words_labels):
    return [
        dict(clip_id=clip, condition=cond, word_idx=i, word=w, label=l, tok_start=10 + i, tok_end=11 + i)
        for i, (w, l) in enumerate(words_labels)
    ]


def test_gemela_es_la_palabra_alineada_de_la_primera_copia_aunque_la_palabra_se_repita_en_la_frase():
    # "de" aparece dos veces en la frase: la 2.ª "de" alucinada debe emparejarse con la 2.ª "de" real.
    frase = ["vidal", "de", "28", "años", "de", "edad"]
    rows = transcript("c1", "noise_post_20", [(w, "real") for w in frase] + [(w, "hallucinated") for w in frase])
    rows += transcript("c1", "clean", [(w, "real") for w in frase])
    t = select_targets(pd.DataFrame(rows), np.random.default_rng(0))

    h = t[t.role == "hallucinated"].set_index("word_idx").twin_word_idx.to_dict()
    assert h == {6: 0, 7: 1, 8: 2, 9: 3, 10: 4, 11: 5}


def test_copia_parcial_empareja_en_orden_y_lo_que_no_esta_en_la_frase_queda_sin_gemela():
    frase = ["la", "prisión", "de", "abu", "ghraib"]
    halluc = ["prisión", "de", "abu", "irak"]
    rows = transcript("c2", "floor_post_20", [(w, "real") for w in frase] + [(w, "hallucinated") for w in halluc])
    t = select_targets(pd.DataFrame(rows), np.random.default_rng(0))

    h = t[t.role == "hallucinated"].set_index("word").twin_word_idx.to_dict()
    assert h == {"prisión": 1, "de": 2, "abu": 3, "irak": -1}
    assert sorted(t[t.role == "twin"].word_idx) == [1, 2, 3]
