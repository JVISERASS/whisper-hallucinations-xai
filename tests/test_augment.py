"""Seam: added_side(condición) — de qué lado de la voz está el audio añadido."""
from src.augment import added_side


def test_lado_del_audio_anadido():
    assert added_side("clean") is None
    assert added_side("silence_pre_20") == "pre"
    assert added_side("noise_pre_1") == "pre"
    assert added_side("floor_post_10") == "post"
    assert added_side("noisecat-wind_post_20") == "post"
    assert added_side("floor40_post_20") == "post"
