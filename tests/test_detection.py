"""Seam: edge_run_flags(audio_share de un transcript, τ, k) — marca sólo tramos de audio share bajo en los bordes."""
import numpy as np

from src.detection import edge_run_flags


def test_marca_la_cola_de_audio_share_bajo_pero_no_una_palabra_baja_en_medio():
    share = np.array([0.4, 0.1, 0.4, 0.4, 0.05, 0.08, 0.06])
    assert edge_run_flags(share, tau=0.25, k=1).tolist() == [False, False, False, False, True, True, True]


def test_marca_la_cabeza_cuando_la_alucinacion_va_delante():
    share = np.array([0.05, 0.1, 0.4, 0.4, 0.4])
    assert edge_run_flags(share, tau=0.25, k=1).tolist() == [True, True, False, False, False]


def test_la_mediana_movil_absorbe_una_palabra_alta_dentro_de_la_cola():
    share = np.array([0.4, 0.4, 0.4, 0.4, 0.1, 0.1, 0.1, 0.5, 0.1, 0.1, 0.1])
    assert edge_run_flags(share, tau=0.25, k=5).tolist() == [False] * 4 + [True] * 7


def test_transcript_sin_cola_baja_no_marca_nada():
    assert not edge_run_flags(np.array([0.4, 0.3, 0.5]), tau=0.25, k=5).any()


# --- Regla de borde relativa ---
from src.detection import relative_share_ratio  # noqa: E402


def test_repeticion_real_se_compara_con_su_primera_aparicion_y_no_se_marca():
    words = ["la", "ley", "es", "dura", "la", "ley", "es", "dura"]
    share = np.array([0.5, 0.4, 0.4, 0.4, 0.35, 0.3, 0.3, 0.3])  # 2.ª copia oída: ~80 % de la 1.ª
    r = relative_share_ratio(words, share, tau=0.25, rho=0.5)
    assert not edge_run_flags(r, tau=1.0, k=1).any()


def test_copia_alucinada_cae_muy_por_debajo_de_su_primera_aparicion_y_se_marca():
    words = ["la", "ley", "es", "dura", "la", "ley", "es", "dura"]
    share = np.array([0.5, 0.4, 0.4, 0.4, 0.06, 0.05, 0.05, 0.05])
    r = relative_share_ratio(words, share, tau=0.25, rho=0.5)
    assert edge_run_flags(r, tau=1.0, k=1).tolist() == [False] * 4 + [True] * 4


def test_palabra_sin_aparicion_previa_respaldada_usa_el_umbral_absoluto():
    # bucle: «la ley de la ley…» nunca tuvo una aparición con audio share ≥ τ
    words = ["fin", "la", "ley", "de", "la", "ley", "de"]
    share = np.array([0.5, 0.06, 0.05, 0.05, 0.05, 0.05, 0.05])
    r = relative_share_ratio(words, share, tau=0.25, rho=0.5)
    assert edge_run_flags(r, tau=1.0, k=1).tolist() == [False] + [True] * 6


def test_sin_audio_share_cuenta_como_respaldada():
    r = relative_share_ratio(["a", "b"], np.array([np.nan, 0.4]), tau=0.25, rho=0.5)
    assert np.isnan(r[0]) and not edge_run_flags(r, tau=1.0, k=1).any()
