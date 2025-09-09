"""Fairness metrics: demographic parity and equalized odds wrappers using Fairlearn.

Returns simple dict of metrics. If fairlearn isn't available, compute basic difference metrics.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence
import numpy as np


def _basic_demographic_parity(y_pred: Sequence[int], sensitive: Sequence[Any]) -> Dict[str, float]:
    arr = np.asarray(y_pred)
    sens = np.asarray(sensitive)
    groups = np.unique(sens)
    rates = {}
    for g in groups:
        mask = sens == g
        if mask.sum() == 0:
            rates[str(g)] = float('nan')
        else:
            rates[str(g)] = float(arr[mask].mean())
    vals = [v for v in rates.values() if not np.isnan(v)]
    if not vals:
        return {"demographic_parity_difference": float('nan'), "demographic_parity_ratio": float('nan'), **rates}
    return {"demographic_parity_difference": float(max(vals) - min(vals)), "demographic_parity_ratio": float(min(vals) / max(vals) if max(vals) > 0 else float('nan')), **rates}


def compute_fairness(y_true: Sequence[int], y_pred: Sequence[int], sensitive_features: Sequence[Any]) -> Dict[str, float]:
    try:
        from fairlearn.metrics import demographic_parity_difference, equalized_odds_ratio

        dp_diff = float(demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive_features))
        eo_ratio = float(equalized_odds_ratio(y_true, y_pred, sensitive_features=sensitive_features))
        return {"demographic_parity_difference": dp_diff, "equalized_odds_ratio": eo_ratio}
    except Exception:
        # fallback
        base = _basic_demographic_parity(y_pred, sensitive_features)
        base.setdefault("equalized_odds_ratio", float('nan'))
        return base
