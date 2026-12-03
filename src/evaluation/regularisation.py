"""Side experiment: does L1 (Lasso) or Elastic Net beat FormRidge's fixed L2?

Runs on exactly the races and training windows ``run_backtest`` uses, with the
same cutoff guards. It never changes ``evaluation_report.json`` or the frozen
model selection; it writes its own ``regularisation_report.json``. A candidate
is only flagged worth promoting when it beats FormRidge on paired races with a
family-wise block-bootstrap bound, the same bar ``choose_model`` applies.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate_all_races
from src.features.historical import add_historical_features
from src.models.regularised import PENALTIES, FormLinear, ridge_coefficients
from src.models.simple import FormRidge, baseline_prediction
from src.pipeline.contracts import KEYS, eligible_history, guard_cutoff, race_order, validate_field

logger = logging.getLogger(__name__)
CANDIDATES = ("grid_baseline", "form_ridge") + tuple(f"form_{p}" for p in PENALTIES)


def _paired(pivot: pd.DataFrame, name: str, reference: str, draws: int = 5000, quantile: float = .975, seed: int = 7):
    difference = (pivot[name] - pivot[reference]).to_numpy()
    n = len(difference)
    block = min(3, n)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, (n + block - 1) // block))
    indices = ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    means = difference[indices].mean(axis=1)
    return {"mean_mae_delta": float(difference.mean()),
            "interval": [float(np.quantile(means, 1 - quantile)), float(np.quantile(means, quantile))],
            "races_better": int((difference < 0).sum()), "races": n}


def run_regularisation_experiment(dataset: pd.DataFrame, min_train_races: int = 40, tuning_races: int = 10,
                                  last_races: int | None = None) -> dict:
    validate_field(dataset)
    df = add_historical_features(dataset.copy(), dataset.copy())
    keys = race_order(df)
    start = min_train_races + tuning_races
    targets = keys[start:]
    if last_races:
        targets = targets[-last_races:]
    if not targets:
        raise ValueError(f"Need more than {start} complete races")
    rows, preds, coef_rows = [], [], []
    for number, (season, rnd) in enumerate(targets, start=1):
        test = df[(df.season == season) & (df["round"] == rnd)].copy()
        guard_cutoff(test, test.prediction_cutoff.iloc[0], test.race_start.iloc[0])
        train = df[eligible_history(df, test.iloc[0])].copy()
        logger.info("Regularisation %d/%d: %s round %s (%d training rows)", number, len(targets), season, rnd, len(train))
        fitted = {"form_ridge": FormRidge().fit(train)}
        for penalty in PENALTIES:
            fitted[f"form_{penalty}"] = FormLinear(penalty).fit(train)
        for name in CANDIDATES:
            pred = baseline_prediction(test, name) if name == "grid_baseline" else fitted[name].predict(test)
            if set(map(tuple, pred[KEYS].to_numpy())) != set(map(tuple, test[KEYS].to_numpy())):
                raise ValueError("Model changed the driver field")
            pred["model"] = name
            preds.append(pred)
        for name, model in fitted.items():
            coefs = ridge_coefficients(model) if name == "form_ridge" else model.coefficients()
            coef_rows.append({"season": season, "round": rnd, "model": name,
                              "alpha": 20.0 if name == "form_ridge" else model.alpha,
                              "l1_ratio": getattr(model, "l1_ratio", None) if name != "form_ridge" else None,
                              **coefs.to_dict()})
    predictions = pd.concat(preds, ignore_index=True)
    for name, group in predictions.groupby("model"):
        metrics = evaluate_all_races(group)
        metrics["model"] = name
        rows.append(metrics)
    metrics = pd.concat(rows, ignore_index=True)
    pivot = metrics.pivot(index=["season", "round"], columns="model", values="mae")
    coefs = pd.DataFrame(coef_rows)
    features = [c for c in coefs.columns if c not in ("season", "round", "model", "alpha", "l1_ratio")]

    summary = metrics.groupby("model")[["mae", "spearman_rho", "winner_accuracy", "podium_overlap"]].mean()
    # Family-wise bound across the L1/EN/L2-CV challengers, as in choose_model.
    quantile = 1 - .05 / (2 * len(PENALTIES))
    challengers = {}
    for penalty in PENALTIES:
        name = f"form_{penalty}"
        vs_ridge = _paired(pivot, name, "form_ridge", quantile=quantile)
        vs_grid = _paired(pivot, name, "grid_baseline", quantile=quantile)
        model_coefs = coefs[coefs.model == name][features]
        challengers[name] = {
            "vs_form_ridge": vs_ridge, "vs_grid": vs_grid,
            "worth_promoting": vs_ridge["interval"][1] < 0,
            "median_alpha": float(coefs.loc[coefs.model == name, "alpha"].median()),
            "median_l1_ratio": (float(coefs.loc[coefs.model == name, "l1_ratio"].median())
                                if penalty == "elasticnet" else None),
            # How often each input was switched off entirely: L1's feature selection.
            "zeroed_share": {f: float((model_coefs[f].abs() < 1e-10).mean()) for f in features},
            "mean_coefficient": {f: float(model_coefs[f].mean()) for f in features},
        }
    ridge_coefs = coefs[coefs.model == "form_ridge"][features]
    report = {
        "experiment": "L1 / Elastic Net / tuned L2 vs FormRidge (fixed α 20)",
        "races": len(pivot), "first_race": list(map(int, targets[0])), "last_race": list(map(int, targets[-1])),
        "inner_cv": "4 expanding-window folds over whole races, inside each training window only",
        "interval": f"paired circular 3-race block bootstrap, family-wise {1 - quantile:.4f}/{quantile:.4f} quantiles",
        "metrics": summary.to_dict(orient="index"),
        "form_ridge_mean_coefficient": {f: float(ridge_coefs[f].mean()) for f in features},
        "challengers": challengers,
        "production_selection_changed": False,
    }
    return report


def format_report(report: dict) -> str:
    lines = [report["experiment"], f"{report['races']} walk-forward races, {report['first_race']} to {report['last_race']}", ""]
    table = pd.DataFrame(report["metrics"]).T[["mae", "spearman_rho", "winner_accuracy"]].sort_values("mae")
    lines.append(table.round(3).to_string())
    for name, item in report["challengers"].items():
        delta = item["vs_form_ridge"]
        zeroed = [f for f, share in item["zeroed_share"].items() if share >= .5]
        lines += ["", f"{name}: Δ MAE vs FormRidge {delta['mean_mae_delta']:+.3f} "
                      f"(interval {delta['interval'][0]:+.3f} to {delta['interval'][1]:+.3f}); "
                      f"better in {delta['races_better']}/{delta['races']} races; "
                      f"median α {item['median_alpha']:.4g}"
                      + (f", L1 ratio {item['median_l1_ratio']:.1f}" if item["median_l1_ratio"] is not None else ""),
                  f"  switched off in ≥50% of races: {', '.join(zeroed) if zeroed else 'none'}",
                  f"  worth promoting: {'yes' if item['worth_promoting'] else 'no'}"]
    return "\n".join(lines)
