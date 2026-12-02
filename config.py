from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
PROCESSED_DIR = DATA_DIR / "processed"
LAPS_DIR = PROCESSED_DIR / "laps"

HISTORICAL_SEASONS = list(range(2019, 2026))
PREDICTION_SEASON = 2026

REFERENCE_RACE = {
    "circuit": "Albert Park Grand Prix Circuit",
    "round_2025": 1,
    "round_2026": 1,
    "season_2025": 2025,
    "season_2026": 2026,
}

SHRINKAGE_K = 5

RANDOM_SEED = 42

QUALI_SESSIONS = ["Q1", "Q2", "Q3"]

DNF_STATUSES = frozenset({
    "Retired", "Accident", "Collision", "Engine", "Gearbox",
    "Hydraulics", "Brakes", "Suspension", "Electrical",
    "Mechanical", "Spun off", "Damage", "Withdrew",
    "Power Unit", "ERS", "Overheating", "Puncture",
})

DSQ_STATUSES = frozenset({"Disqualified"})

PACE_SENSITIVE_FEATURES = [
    "best_lap_seconds",
    "gap_to_pole_seconds",
    "gap_to_teammate_seconds",
    "q1_best_seconds",
    "q2_best_seconds",
    "q3_best_seconds",
    "sector1_best",
    "sector2_best",
    "sector3_best",
]

RATIO_FEATURES = [
    "pace_index_rolling",
    "team_pace_ratio",
]
