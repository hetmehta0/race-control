"""Explicit weather scenario weights; forecast measurements stay separate.

Hourly precipitation probability is not the probability of a wet Grand Prix.
The conversion below is a declared sensitivity assumption, not a fitted model.
"""
from __future__ import annotations

import math
from collections.abc import Mapping


def weather_scenarios(observation: Mapping, *, scenario: str = "auto",
                      rain_probability: float | None = None) -> dict:
    if scenario not in {"auto", "reference", "dry", "mixed", "wet"}:
        raise ValueError("Weather must be auto, reference, dry, mixed or wet")
    if rain_probability is not None:
        if scenario != "auto":
            raise ValueError("Use --rain-probability with --weather auto only")
        if not math.isfinite(rain_probability) or not 0 <= rain_probability <= 1:
            raise ValueError("Rain probability must be between 0 and 1")
        probability = float(rain_probability)
        source = "manual rain probability; user scenario, not an observation"
    elif scenario in {"dry", "mixed", "wet"}:
        return {"dry": float(scenario == "dry"), "mixed": float(scenario == "mixed"),
                "wet": float(scenario == "wet"), "source": f"manual {scenario} scenario",
                "assumption": "Scenario changes risk/dispersion; driver rain skill is not fitted."}
    else:
        value = observation.get("forecast_precipitation_probability")
        try:
            probability = float(value) / 100
        except (ValueError, TypeError):
            probability = float("nan")
        if (scenario == "reference" or observation.get("weather_status") != "available"
                or not math.isfinite(probability) or not 0 <= probability <= 1):
            return {"dry": 1., "mixed": 0., "wet": 0.,
                    "source": "historical reference; race weather unknown, not observed dry",
                    "assumption": "Reference risk includes historical weather. Inspect mixed/wet sensitivity separately."}
        source = "forecast-informed scenario weights from Open-Meteo race-start hour"
    return {"dry": 1 - probability, "mixed": probability * 2 / 3,
            "wet": probability / 3, "source": source,
            "assumption": "Hourly rain probability mapped to dry/mixed/wet as (1-p, 2p/3, p/3); assumed split, not whole-race rain odds or learned wet skill."}
