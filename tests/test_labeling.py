"""Seam 1: label_words(reference, hyp_words, clean_insertions) -> list[WordLabel].

"""
from collections import Counter

from src.labeling import RawWord, label_words


def raw(*texts):
    """Palabras crudas con spans de tokens consecutivos de longitud 1."""
    return [RawWord(text=t, token_span=(i, i + 1)) for i, t in enumerate(texts)]


def test_hipotesis_identica_a_la_referencia_son_todas_reales():
    labels = label_words("Hola mundo", raw("Hola", "mundo"), Counter())

    assert [(w.word, w.label) for w in labels] == [("hola", "real"), ("mundo", "real")]


def test_outro_insertado_tras_la_voz_es_alucinado_con_sus_spans():
    labels = label_words(
        "el perro come",
        raw("El", "perro", "come.", "Gracias", "por", "ver"),
        Counter(),
    )

    assert [(w.word, w.label, w.token_span) for w in labels] == [
        ("el", "real", (0, 1)),
        ("perro", "real", (1, 2)),
        ("come", "real", (2, 3)),
        ("gracias", "hallucinated", (3, 4)),
        ("por", "hallucinated", (4, 5)),
        ("ver", "hallucinated", (5, 6)),
    ]


def test_insercion_ya_presente_en_el_clip_limpio_es_baseline_error_una_sola_vez():
    # El clip limpio ya insertaba "eh" una vez; la versión aumentada lo inserta dos veces.
    labels = label_words("vamos a casa", raw("eh", "vamos", "a", "casa", "eh"), Counter({"eh": 1}))

    assert [w.label for w in labels] == ["baseline_error", "real", "real", "real", "hallucinated"]


def test_palabra_cruda_que_normaliza_a_varias_hereda_su_span():
    hyp = [RawWord("hola", (0, 1)), RawWord("Amara.org", (1, 4))]

    labels = label_words("hola", hyp, Counter())

    assert [(w.word, w.label, w.token_span) for w in labels] == [
        ("hola", "real", (0, 1)),
        ("amara", "hallucinated", (1, 4)),
        ("org", "hallucinated", (1, 4)),
    ]


def test_etiqueta_entre_corchetes_de_varias_palabras_se_descarta_entera():
    # El normalizador de Whisper borra "[...]" sobre la cadena completa; por palabra hay que imitarlo.
    labels = label_words("hola", raw("hola", "[Aplausos", "del", "público]"), Counter())

    assert [(w.word, w.label) for w in labels] == [("hola", "real")]


def test_frase_repetida_tras_ruido_posterior_marca_la_segunda_copia_como_alucinada():
    # large-v3 repite la frase entera sobre el ruido añadido detrás: la copia alucinada es la de después.
    labels = label_words("se unió al barça", raw("Se", "unió", "al", "Barça.", "Se", "unió", "al", "Barça."), Counter(),
                         added_side="post")

    assert [w.label for w in labels] == ["real"] * 4 + ["hallucinated"] * 4


def test_frase_repetida_con_ruido_delante_marca_la_primera_copia_como_alucinada():
    labels = label_words("se unió", raw("Se", "unió", "Se", "unió"), Counter(), added_side="pre")

    assert [w.label for w in labels] == ["hallucinated"] * 2 + ["real"] * 2


def test_insercion_en_medio_de_la_voz_es_error_de_reconocimiento_no_alucinacion():
    # Alucinación = texto sin respaldo acústico, sobre el audio añadido. Una palabra de más
    # dentro de la voz es un fallo de reconocimiento.
    labels = label_words("vamos a casa", raw("vamos", "a", "la", "casa", "gracias"), Counter(), added_side="post")

    assert [(w.word, w.label) for w in labels] == [
        ("vamos", "real"), ("a", "real"), ("la", "insertion_error"), ("casa", "real"), ("gracias", "hallucinated"),
    ]


def test_con_audio_delante_solo_las_inserciones_iniciales_son_alucinacion():
    labels = label_words("vamos a casa", raw("y", "vamos", "a", "la", "casa"), Counter(), added_side="pre")

    assert [w.label for w in labels] == ["hallucinated", "real", "real", "insertion_error", "real"]


# --- Repetición real ---
from src.phase2 import repetition_roles  # noqa: E402


def test_si_whisper_escribe_la_frase_una_sola_vez_es_la_primera_copia():
    assert repetition_roles(["a", "b", "c"], ["a", "b", "c"]) == ["copia_1"] * 3


def test_dos_copias_escritas_se_reparten_en_orden():
    assert repetition_roles(["a", "b"], ["a", "b", "a", "b"]) == ["copia_1", "copia_1", "copia_2", "copia_2"]


def test_segunda_copia_incompleta():
    assert repetition_roles(["a", "b", "c"], ["a", "b", "c", "a", "b"]) == ["copia_1"] * 3 + ["copia_2"] * 2
