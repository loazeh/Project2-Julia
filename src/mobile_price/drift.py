"""Live data drift: compare recent /predict inputs with the training data using PSI.

PSI (population stability index) = sum((current% - reference%) * ln(current% / reference%)) over the bins of one
feature. Rule of thumb: below 0.1 stable, 0.1 to 0.25 worth a look, above 0.25 drifted.
"""

import json
import threading
from collections import deque
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

EPS = 1e-4


def _edges(values: np.ndarray, bins: int = 10) -> list:
    """Midpoints between the values for small discrete features, deciles for the others."""
    unique = np.unique(values)
    if len(unique) <= bins:
        return ((unique[:-1] + unique[1:]) / 2).tolist()
    return np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1])).tolist()


def _shares(values, edges) -> np.ndarray:
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return counts / counts.sum()


def build_reference(df: pd.DataFrame, features: Iterable[str]) -> dict:
    """Bin edges and training share per bin, for every feature."""
    reference = {}
    for name in features:
        values = df[name].to_numpy(dtype=float)
        edges = _edges(values)
        reference[name] = {"edges": edges, "shares": _shares(values, edges).tolist()}
    return reference


def write_reference(reference: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(reference, f, indent=2)


def psi(expected, actual) -> float:
    expected = np.clip(np.asarray(expected, dtype=float), EPS, None)
    actual = np.clip(np.asarray(actual, dtype=float), EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


class DriftMonitor:
    """Keeps the last `window` values of every feature and computes PSI on demand.

    PSI is noisy on small samples (about bins / n even without drift), so a feature is reported only after
    `min_samples` values. Features the caller did not really know (imputed defaults) are skipped: otherwise the
    agent, which fills unknown specs with medians, would look like drift.
    """

    def __init__(self, reference: Optional[dict], window: int = 500, min_samples: int = 200) -> None:
        self.reference = reference or {}
        self.min_samples = min_samples
        self._lock = threading.Lock()
        self._values = {name: deque(maxlen=window) for name in self.reference}

    def observe(self, row: dict, imputed: Iterable[str] = ()) -> None:
        skip = set(imputed)
        with self._lock:
            for name, values in self._values.items():
                if name in row and name not in skip:
                    values.append(float(row[name]))

    def scores(self) -> Dict[str, float]:
        with self._lock:
            ready = {n: list(v) for n, v in self._values.items() if len(v) >= self.min_samples}
        return {
            name: psi(self.reference[name]["shares"], _shares(values, self.reference[name]["edges"]))
            for name, values in ready.items()
        }
