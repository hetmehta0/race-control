"""Display/scoring orders derived from the same full-field probabilities."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ORDER_LABELS = {"likelihood": "Position likelihood", "mean": "Average finish", "win": "Win odds"}


def order_forecast(frame: pd.DataFrame, ordering: str = "likelihood") -> pd.DataFrame:
    if ordering not in ORDER_LABELS:
        raise ValueError("Forecast ordering must be likelihood, mean or win")
    out = frame.sort_values("driver_id", kind="stable").copy().reset_index(drop=True)
    n = len(out)
    if ordering == "likelihood":
        if "position_probabilities" not in out:
            raise ValueError("This saved forecast has no position distribution; regenerate it to use likelihood ordering")
        probabilities = np.asarray(out.position_probabilities.tolist(), dtype=float)
        if (probabilities.shape != (n, n) or not np.isfinite(probabilities).all()
                or (probabilities < 0).any()
                or not np.allclose(probabilities.sum(axis=1), 1)
                or not np.allclose(probabilities.sum(axis=0), 1)):
            raise ValueError("Position probabilities must describe a complete race field")
        drivers, positions = linear_sum_assignment(probabilities, maximize=True)
        ranks = np.empty(n, dtype=int)
        ranks[drivers] = positions + 1
        out["predicted_position"] = ranks
    else:
        column = "expected_finish" if ordering == "mean" else "win_probability"
        out = out.sort_values([column, "driver_id"], ascending=[ordering == "mean", True], kind="stable")
        out["predicted_position"] = np.arange(1, n + 1)
    out["prediction_order"] = ordering
    out["prediction_score"] = out.predicted_position
    return out.sort_values("predicted_position").reset_index(drop=True)
