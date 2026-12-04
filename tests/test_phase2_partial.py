"""Partial (src/phase2.py): los pasos largos de la fase 2 se reanudan sin repetir ni duplicar clips."""
import pandas as pd

from src.phase2 import Partial


def test_partial_resumes_and_dedups(tmp_path):
    p = Partial(tmp_path, ["words", "transcripts"], key_stream="transcripts", every=2)
    p.add("a", words=[dict(clip_id="a", w=1)], transcripts=[dict(clip_id="a", condition="x")])
    p.add("b", words=[dict(clip_id="b", w=2)], transcripts=[dict(clip_id="b", condition="x")])  # vuelca aquí
    p.add("c", words=[dict(clip_id="c", w=3)], transcripts=[dict(clip_id="c", condition="x")])  # se pierde (corte)

    q = Partial(tmp_path, ["words", "transcripts"], key_stream="transcripts", every=2)
    assert q.done == {"a", "b"}
    q.add("c", words=[dict(clip_id="c", w=3)], transcripts=[dict(clip_id="c", condition="x")])
    q.finish({"words": tmp_path / "w.parquet", "transcripts": tmp_path / "t.parquet"},
             {"words": ["clip_id"], "transcripts": ["clip_id", "condition"]})
    assert sorted(pd.read_parquet(tmp_path / "w.parquet").clip_id) == ["a", "b", "c"]
    assert not list(tmp_path.glob("*.partial.parquet"))


def test_partial_key_stream_written_last(tmp_path):
    """Si el corte llega entre ficheros, la clave (escrita la última) no marca como hecho un clip incompleto."""
    p = Partial(tmp_path, ["transcripts", "words"], key_stream="transcripts", every=1)
    p.add("a", words=[dict(clip_id="a")], transcripts=[dict(clip_id="a", condition="x")])
    mtime = {s: (tmp_path / f"{s}.partial.parquet").stat().st_mtime_ns for s in ("words", "transcripts")}
    assert mtime["transcripts"] >= mtime["words"]
