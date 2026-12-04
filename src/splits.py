"""Guarda de acceso al split de test: sólo se abre con OPEN_TEST=1."""
import os


class TestSplitLocked(RuntimeError):
    pass


def require_split(split: str) -> str:
    if split not in ("dev", "test"):
        raise ValueError(split)
    if split == "test" and os.environ.get("OPEN_TEST") != "1":
        raise TestSplitLocked("El split de test está cerrado. Se abre una sola vez al final con OPEN_TEST=1.")
    return split
