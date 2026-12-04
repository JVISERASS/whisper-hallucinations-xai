"""English wording for verdicts that the analysis stores in Spanish (results/*.json keep the original values)."""

VERDICT_EN = {
    "pasa": "pass", "falla": "fail", "inconcluso": "inconclusive",
    "fiel": "faithful", "parcial": "partial", "no fiel": "not faithful",
    "fiable": "reliable", "usar con cautela": "use with caution", "no fiable": "not reliable",
}


def en(verdict: str) -> str:
    """Spanish verdict → English; anything unknown (e.g. "?") passes through."""
    return VERDICT_EN.get(verdict, verdict)
