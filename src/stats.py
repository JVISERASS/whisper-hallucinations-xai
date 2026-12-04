"""Estadística agrupada por clip."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else np.nan


def clustered_bootstrap(df: pd.DataFrame, stat, cluster: str = "clip_id", n: int = 1000, seed: int = 1234):
    """IC 95 % remuestreando clips completos. `stat(df) -> float`."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = np.array(list(groups))
    vals = []
    for _ in range(n):
        pick = rng.choice(keys, size=len(keys), replace=True)
        v = stat(pd.concat([groups[k] for k in pick], ignore_index=True))
        if np.isfinite(v):
            vals.append(v)
    return stat(df), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def auroc_ci(df: pd.DataFrame, positive: pd.Series, score: str, higher_is_positive: bool = False, **kw):
    """AUROC de `score` para separar positive=True; por defecto, puntuación baja ⇒ positivo."""
    d = df.assign(_y=positive.astype(int).values)
    sign = 1 if higher_is_positive else -1
    return clustered_bootstrap(d, lambda x: auroc(x._y.values, sign * x[score].values), **kw)
