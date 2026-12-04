"""Seam 2: group_tokens_into_words(token_ids, tokenizer) con el tokenizador real de whisper-small."""
import pytest
from transformers import WhisperTokenizer

from src.labeling import group_tokens_into_words


@pytest.fixture(scope="module")
def tok():
    return WhisperTokenizer.from_pretrained("openai/whisper-small")


def test_agrupa_palabras_con_tildes_partidas_en_bytes_y_salta_especiales(tok):
    prefix = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|es|>", "<|transcribe|>", "<|notimestamps|>"])
    body = tok.encode(" Subtítulos realizados por la comunidad de Amara.org", add_special_tokens=False)
    ids = prefix + body + [tok.eos_token_id]

    words = group_tokens_into_words(ids, tok)

    assert [w.text for w in words] == ["Subtítulos", "realizados", "por", "la", "comunidad", "de", "Amara.org"]
    # Los spans indexan la secuencia completa y cubren exactamente el cuerpo
    assert words[0].token_span[0] == len(prefix)
    assert words[-1].token_span[1] == len(prefix) + len(body)
    assert "".join(tok.decode(ids[s:e]) for s, e in (w.token_span for w in words)).strip() == (
        "Subtítulos realizados por la comunidad de Amara.org"
    )
