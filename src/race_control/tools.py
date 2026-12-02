"""Read the existing pipeline's measured season report without retraining."""
from config import PROCESSED_DIR


def season_summary(year: int) -> str:
    import pandas as pd
    path = PROCESSED_DIR / 'evaluation_results.parquet'
    frame = pd.read_parquet(path)
    if 'phase' in frame:
        frame = frame[frame.phase == 'evaluation']
    frame = frame[frame.season == year]
    if frame.empty:
        return f'No untouched evaluation races for {year}. Earlier races may be training/calibration only.'
    model = 'model' if 'model' in frame else None
    columns = [c for c in ['mae', 'spearman_rho', 'winner_accuracy', 'podium_overlap'] if c in frame]
    summary = frame.groupby(model)[columns].mean() if model else frame[columns].mean()
    return (f'{year} SEASON BACKTEST / {frame["round"].nunique()} evaluation races\n'
            'Earlier seasons retained for training. Races weighted equally.\n\n' + summary.to_string() +
            '\n\nMAE lower is better; rank correlation closer to 1 is better.\nHistorical replayed predictions, not a record of live predictions.')
