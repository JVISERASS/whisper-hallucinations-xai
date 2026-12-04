"""Etiquetado de palabras de la hipótesis de Whisper."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from transformers.models.whisper.english_normalizer import BasicTextNormalizer

_normalizer = BasicTextNormalizer()


@dataclass(frozen=True)
class RawWord:
    """Palabra tal como la emite Whisper, con el span [start, end) de sus tokens."""

    text: str
    token_span: tuple[int, int]


@dataclass(frozen=True)
class WordLabel:
    word: str
    token_span: tuple[int, int]
    label: str  # real | hallucinated | baseline_error | substitution


def group_tokens_into_words(token_ids: list[int], tokenizer) -> list[RawWord]:
    """Agrupa tokens BPE (nivel byte) en palabras crudas.

    Un token cuyo texto BPE empieza por 'Ġ' (espacio) abre palabra; los especiales se saltan
    (y cortan la palabra en curso). Cada palabra se decodifica en bloque para no romper los
    caracteres UTF-8 multibyte (tildes, ñ, ¿) que el BPE reparte entre varios tokens.
    """
    special = set(tokenizer.all_special_ids)
    pieces = tokenizer.convert_ids_to_tokens(token_ids)
    spans: list[tuple[int, int]] = []
    start = None
    for i, (tid, piece) in enumerate(zip(token_ids, pieces)):
        is_special = tid in special or (piece.startswith("<|") and piece.endswith("|>"))
        if is_special or piece.startswith("Ġ") or start is None:
            if start is not None:
                spans.append((start, i))
            start = None if is_special else i
    if start is not None:
        spans.append((start, len(token_ids)))
    words = [RawWord(tokenizer.decode(token_ids[s:e]).strip(), (s, e)) for s, e in spans]
    return [w for w in words if w.text]


def normalize(text: str) -> list[str]:
    return _normalizer(text).split()


def align(ref: list[str], hyp: list[str]) -> list[tuple[str, int | None, int | None]]:
    """Alineación Levenshtein por palabra (coste 1 en S/I/D).

    Devuelve operaciones (op, i_ref, j_hyp) con op en {match, sub, ins, del}.
    Desempate en el backtrace (desde el final): inserción > diagonal > borrado, de modo que, entre
    alineaciones de igual coste, las inserciones quedan lo más tarde posible (p. ej. la *segunda*
    copia de una frase repetida es la insertada).
    """
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j - 1] + cost, d[i][j - 1] + 1, d[i - 1][j] + 1)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if j > 0 and d[i][j] == d[i][j - 1] + 1:
            ops.append(("ins", None, j - 1))
            j -= 1
        elif i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("match" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        else:
            ops.append(("del", i - 1, None))
            i -= 1
    return ops[::-1]


_OP_LABEL = {"match": "real", "sub": "substitution", "ins": "hallucinated"}


def _outside_brackets(hyp_words: list[RawWord]) -> list[RawWord]:
    """Quita las palabras dentro de [...] o (...), como hace BasicTextNormalizer sobre la cadena entera."""
    kept, depth = [], 0
    for rw in hyp_words:
        opens = rw.text.count("[") + rw.text.count("(")
        closes = rw.text.count("]") + rw.text.count(")")
        if depth == 0 and opens == 0:
            kept.append(rw)
        depth = max(0, depth + opens - closes)
    return kept


def _align_toward(ref: list[str], hyp: list[str], added_side: str):
    """Coloca las inserciones empatadas del lado donde está el audio añadido ("post" = al final)."""
    if added_side == "post":
        return align(ref, hyp)
    n, m = len(ref), len(hyp)
    rev = align(ref[::-1], hyp[::-1])[::-1]
    return [(op, None if i is None else n - 1 - i, None if j is None else m - 1 - j) for op, i, j in rev]


def label_words(reference: str, hyp_words: list[RawWord], clean_insertions: Counter,
                added_side: str | None = "post") -> list[WordLabel]:
    """Etiqueta cada palabra de la hipótesis.

    added_side: dónde se añadió audio no-voz ("pre", "post" o None para el clip limpio).
    Una inserción es **alucinación** sólo si cae sobre el audio añadido: como Whisper transcribe en
    orden temporal, eso son las inserciones tras la última palabra anclada a la referencia ("post")
    o antes de la primera ("pre"). El resto de inserciones son errores de reconocimiento
    (`insertion_error`), igual que las sustituciones.
    """
    hyp = [(w, rw.token_span) for rw in _outside_brackets(hyp_words) for w in normalize(rw.text)]
    ref = normalize(reference)
    ops = [(op, j) for op, _, j in _align_toward(ref, [w for w, _ in hyp], added_side or "post") if j is not None]
    anchored = [j for op, j in ops if op != "ins"]
    if added_side == "post":
        in_added = (lambda j: j > anchored[-1]) if anchored else (lambda j: True)
    elif added_side == "pre":
        in_added = (lambda j: j < anchored[0]) if anchored else (lambda j: True)
    else:
        in_added = lambda j: False  # noqa: E731
    remaining_clean = Counter(clean_insertions)
    labels = []
    for op, j in ops:
        word, span = hyp[j]
        label = _OP_LABEL[op]
        if op == "ins":
            if remaining_clean[word] > 0:
                remaining_clean[word] -= 1
                label = "baseline_error"
            elif not in_added(j):
                label = "insertion_error"
        labels.append(WordLabel(word=word, token_span=span, label=label))
    return labels
