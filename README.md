# RACE CONTROL

**At a glance**

- A terminal F1 pit-wall tool: pre-race tyre strategy planner, race replay from timing data, live timing adapter, and a race-order forecaster.
- Strategy search runs seeded Monte Carlo over zero-to-three-stop plans with tyre degradation, fuel correction, pit loss, traffic and safety-car uncertainty.
- Forecasts are backtested chronologically against a qualifying-order baseline, and the results are reported as measured, including where the baseline wins.
- About 14k lines of Python (Textual, pandas, LightGBM, FastF1/OpenF1/Jolpica data) with an offline test suite. See [ROADMAP.md](ROADMAP.md) for what is next.

A local Textual/Rich F1 strategy workstation: pre-race tyre planning, timing-driven replay, an anonymous live adapter, and estimated circuit positions. No hosting, API subscription, F1 TV account or paid key. The existing prediction and backtest pipeline remains available. The old Streamlit file is retained for compatibility; the main application is a terminal UI.

## Run

```bash
git clone https://github.com/hetmehta0/race-control.git
cd race-control
uv sync
uv run python run_pipeline.py
uv run python run_pipeline.py --demo
uv run python run_pipeline.py --help
```

Python 3.11–3.13; the project requests 3.12. `uv` manages `.venv` and the checked-in `uv.lock`. If needed, add `~/.local/bin` to PATH. No global Python installation changes are required. The existing LightGBM dependency may require the native Homebrew `libomp` library on macOS.

Default launch opens the home screen without downloading data or training. Choose **OFFLINE DEMO** for an authored, deterministic fictional race. Choose **RACE REPLAY → Saved replays → Enter** for local historical sessions. This workspace has a complete Bahrain 2023 replay converted from its existing FastF1 HTTP cache: 33,297 timing events, 20 drivers, 57 scheduled laps. The application discovers seasons/entries; those values are not a fixed application lineup.

For another event, enter the season separately, choose **Fetch schedule**, select a race, then **Download / open**. **Open cached** never downloads. First downloads run in a background worker and can take time. A missing source produces an inline explanation. Cached real races remain available offline. They are local data, not a redistributable bundled fixture.

## Controls

| Key | Action |
| --- | --- |
| Up / Down, Enter | Select menu item or driver |
| Tab / Shift+Tab | Move between controls and scrollable panels |
| P / L / R / D / F | Planner / live / replay / demo / forecast results |
| Escape | Return to previous screen |
| Space | Pause/resume replay |
| + / - | Replay speed, 0.25×–64× |
| N / J | Next event / next leader-lap checkpoint |
| Left / Right | Seek back/forward 30 seconds, rebuild state |
| Home | Restart replay |
| V | Toggle timing/map and strategy at compact sizes |
| E | Race-control event history |
| S | Save the original wall plan |
| Ctrl+Enter | Compare planner strategies |
| Ctrl+S | Export current screen to `reports/*.svg` |
| ? | Operator reference |
| Q / Ctrl+C / Ctrl+D | Exit and restore terminal |

Letter shortcuts do not intercept typing in text inputs. Plan inputs and results scroll independently; comparison/save buttons stay visible. The 120×36 layout shows timing, map, selected driver and strategy together. At 80×24, **V** opens strategy details. Status words, tyre initials, selected `@`, stale `x` and PIT labels remain meaningful without colour. Use `--ascii`, `NO_COLOR=1`, or DATA STATUS / SETTINGS. Animation is configurable at 8, 10 or 12 fps; it does not drive network polling.

## Strategy model

The objective is minimum expected race/remaining race time **within the evaluated model and search**. Search compares feasible zero-to-three-stop sequences and coarse pit windows, with shared seeded Monte Carlo draws for fair comparison. It models compound offsets, linear tyre degradation, bounded fuel pace correction, uncertain pit loss, traffic penalties, uncertain safety-car timing and a manual weather scenario. Fuel changes pace only; there are no refuelling decisions.

The planner exposes race length, pace, green/SC/VSC pit losses, tyre stock, degradation, fuel/traffic/SC assumptions, seed and sporting constraints. New replacement sets are assumed; actual remaining inventory is unknown. Dry, wet and changeable scenarios are manual inputs, not forecasts. Changeable weather is a sensitivity model, not a validated crossover strategy. Pit-window bounds describe near-best evaluated timing combinations; arbitrary combinations inside all bounds are not guaranteed feasible.

Available cached practice observations are filtered before the scheduled prediction cutoff, by driver and suitable green-flag laps. Pit/in/out, neutralised, inaccurate and future observations are excluded. Qualifying-only data does not establish race pace. The current Bahrain cache is Q-only, so its planner explicitly uses manual race assumptions. Fit sample counts/fallback reasons are shown; clean completed laps can update the live model without changing the saved original. Chronological pace MAE versus a median baseline and pit-loss diagnostics are available when suitable observations exist. No empirical strategy-win claim is made from this cache.

The wall preserves the original plan beside the latest recommendation and compares feasible **STAY OUT**, **PIT NOW**, and **PIT WITHIN A WINDOW** actions. Pit entry/exit, rival pits, lap/pace changes, flags and weather trigger reassessment. Hysteresis suppresses small switches. Rejoin ranges use timing gaps, contextual pit loss and rival pace; rivals staying out is explicit. Animation coordinates never enter the strategy engine. No map ghost is drawn because the strategic timing-to-distance conversion is too uncertain.

Red flags suspend normal strategy; post-red continuation is conditional. Missing distance/tyres/timing or stale data yields an unavailable recommendation. Rain invalidates a dry recommendation instead of inventing a crossover. Estimates remain conditional on unknown inventory and traffic. These are simulated counterfactuals, not proof that a strategy would have beaten a recorded result.

General tyre rules are sourced for 2024–26; other seasons are marked unverified. Season/event overrides include Monaco 2025's three-set rule and the Qatar 2023/2025 tyre-age directives. Mandatory M/H allocation remains an explicit assumption, and other event directives may require manual adjustment. Editing a rule removes its verified label. Source references are recorded with saved plans:

- [FIA 2026 sporting regulations, B6.3.6](https://www.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_b_sporting_-_iss_09_-_2026-10-01.pdf)
- [FIA 2025 sporting regulations](https://www.fia.com/system/files/documents/fia_2025_formula_1_sporting_regulations_-_issue_5_-_2025-04-30.pdf)
- [Qatar 2023 FIA directive](https://www.fia.com/news/fia-statement-treatment-tyres-2023-fia-formula-1-qatar-grand-prix-update), [Qatar 2025 Pirelli limit](https://press.pirelli.com/a-maximum-of-25-laps-per-tyre-set-in-qatar/)

## Timing, map and live availability

Demo, replay and live share typed events, a partial-update reducer and driver clocks. Unknown values display `--`. Per-field timestamps and duplicate IDs protect against old updates. The timing tower uses confirmed positions and completed laps; crossing dots cannot change either. Replay rebuilds only the prefix of available events. Archived message timestamps approximate crossing times; original receipt timestamps are unavailable. Completed lap rows are never revealed at lap start. Background strategy results from before a seek are discarded.

The map is always **ESTIMATED POSITIONS — NOT GPS**. Each car anchors to its own lap/validated sector checkpoints and observed pace. Prior-session centreline geometry and time/distance profiles account approximately for direction, sectors, straights/corners and terminal character aspect. Bahrain uses cached pre-race qualifying geometry, not its future race telemetry. No mini-sector status is interpreted as a precise crossing. Long gaps freeze stale estimates; retirement and red flags stop circulation; SC/VSC use observed pace or a labelled conservative estimate. PIT is a schematic strip. A pit exit waits for a valid new checkpoint rather than inventing an exit coordinate. If geometry is absent, the UI clearly shows a schematic progress strip. At race start, markers may wait for the first valid timing anchor.

The live adapter uses the current anonymous [F1 SignalR Core endpoint used by FastF1](https://github.com/theOehrly/Fast-F1/blob/main/fastf1/livetiming/client.py), the [Microsoft hub protocol](https://github.com/dotnet/aspnetcore/blob/main/src/SignalR/docs/specs/HubProtocol.md), and [websockets](https://websockets.readthedocs.io/en/stable/reference/sync/client.html). TLS is verified. It uses bounded connection timeouts, at most three retries/backoff, full resubscription, session reset and freshness checks. Access denial/rate limiting stops retries. No credential workaround, paid OpenF1 endpoint or synthetic fallback exists.

**Development probe, 10 October 2026 11:42 UTC:** anonymous negotiation, WebSocket subscription and a 22-driver retained snapshot worked. The snapshot described a completed session; zero fresh timing updates arrived in the bounded check. **Anonymous snapshot access is verified; active race timing remains unverified.** The UI therefore reports WAITING FOR SESSION, not RECEIVING DATA. Other states are CONNECTING, STALE, DISCONNECTED and ACCESS UNAVAILABLE. Re-enter Live to retry after exhausted attempts. Live shows the session identified by the feed; its CLK is connection-relative, not official elapsed race time. Probe record: `data/cache/race_control/live_probe.json`.

Data are cached locally through the existing [FastF1 stack](https://github.com/theOehrly/Fast-F1). FastF1 software is [MIT licensed](https://github.com/theOehrly/Fast-F1/blob/main/LICENSE); that does not license Formula 1 timing data or marks for redistribution. This is an unofficial personal analysis tool; source data remain subject to [Formula 1's rights and guidelines](https://www.formula1.com/en/information/guidelines.4EOKE9RRqevL4niTK9kWyt). No third-party client source was copied. The fictional demo geometry and events are authored in this project.

## Lap cache

`ingest-laps` stores one normalised parquet file per session in `data/processed/laps/` (laps, stints, compound, tyre age, sector times, pit in/out, track status, a `clean` flag and an `available_at` cutoff). Sources are tried in order: FastF1's local cache, read offline with no requests, then the free [OpenF1](https://openf1.org) historical API with its own HTTP cache in `data/cache/openf1_http_cache.sqlite`. F1's static timing archive now answers 401 to anonymous requests, so uncached sessions are not requested from it. Sessions an event never held (FP2/FP3 on sprint weekends) get an `.unavailable.json` marker and are skipped on later runs; `--retry-missing` asks again and `--refresh` re-downloads. A rate limit pauses the run, and the same command resumes it. The strategy planner reads cached practice laps (FP2, then FP1, then FP3), never race laps. OpenF1 has no lap-accuracy flag, so its laps count as accurate only with all three sector times; practice stints are assumed to end with an in-lap.

## Existing prediction/data tools

Home → PREDICTION / DATA TOOLS exposes named-race prediction, season backtest, historical refresh and the race directory. Work runs in a separate process with a bounded output panel. Escape stops that process. Earlier history remains available for training/calibration; the season view filters measured evaluation rows. The original commands still work:

```bash
uv run python run_pipeline.py ingest-summary --seasons 2019 2020 2021 2022 2023 2024 2025 2026
# Or use the original detailed FastF1 ingestion:
# uv run python run_pipeline.py ingest --seasons 2023 2024 2025 2026
uv run python run_pipeline.py tabularize
uv run python run_pipeline.py features
uv run python run_pipeline.py evaluate
uv run python run_pipeline.py predict --season 2026 --race next --cutoff now
uv run python run_pipeline.py forecast-backtest --season 2026 --simulations 5000
# Explicit weather sensitivity, with no weather request:
uv run python run_pipeline.py predict --season 2026 --race Singapore --cutoff now --weather wet
# Optional manual grid scenario (driver ID or three-letter abbreviation):
uv run python run_pipeline.py predict --season 2026 --race next --cutoff now --grid-penalty RUS=back --grid-penalty HAD=back
uv run python run_pipeline.py status
# Cache practice and race laps (one parquet per session; resumable):
uv run python run_pipeline.py ingest-laps --seasons 2024 2025 2026 --sessions FP1 FP2 FP3 R
uv run python run_pipeline.py laps-status
uv run python run_pipeline.py legacy-menu
```

`train`, `normalize` and `all` remain explicit stages. Timestamped `--entries`, `--round`, `--race-start`, `--cutoff` and circuit-coordinate flags are preserved; use `--help`. Predictions still require valid qualifying/entry fields and pre-race availability. The retrospective regulation normalisation remains excluded from the default training/evaluation path. The legacy point model is available with `--prediction-model selected`. Its weather is context only; the default probability model uses explicit weather scenarios.

Starting-grid changes now enter the predictions. **QUAL** retains the qualifying classification; **GRID** shows the amended starting position or **PIT**. Saved forecasts preserve the grid source, availability time and reason. In **PREDICTION / DATA TOOLS**, the optional penalties field accepts `RUS=back,HAD=back`, `LEC=5` (five-place drop), or `RUS=pit`. Manual scenarios are applied from qualifying and override automatic saved-grid selection. Multiple back-of-grid starters retain qualifying order; pit-lane starters follow the grid. Pit-lane time loss is not separately fitted. Qualifying pace and the qualifying comparison benchmark remain available.

Predictions automatically use the latest eligible full grid in `data/processed/starting_grids/`, matched by season, round, race start and the complete entrant field. This workspace includes the [2026 Singapore FIA provisional grid](https://api.fia.com/system/files/decision-document/2026_singapore_grand_prix_-_provisional_starting_grid.pdf): Russell P21 (power-unit penalty), Hadjar P22 (no qualifying time, permitted to start). Its availability is conservatively recorded at retrieval, so it cannot affect earlier-cutoff forecasts. Re-running a prediction writes a new snapshot; previous forecasts retain their original inputs. These local grids do not refresh automatically from FIA.

Use `--starting-grid path/to/grid.json` to import a complete published grid. The JSON contains `season`, `round`, timezone-aware `race_start` and `available_at`, a `source` reference, and a `drivers` list with each driver's `driver_id` or `driver_abbreviation`, `grid_position`, `pit_lane_start` and `reason`. Use position `0` for a pit-lane starter; the model places those drivers after the numbered grid in source-list order. See `data/processed/starting_grids/2026-17-singapore.json` for an example. Future, mismatched or incomplete supplied grids are rejected. Manual allocation also requires a published grid when qualifying includes untimed entrants, whose position depends on the stewards; leave the penalty field blank to use the saved Singapore grid. Without an eligible grid or manual adjustment, the app explicitly labels qualifying order as an unconfirmed starting grid. Historical model fitting may still use qualifying-order proxies.

The default **probabilistic_v1** model simulates complete race orders using qualifying, prior driver/team form among finishers, and smoothed driver/team retirement risk. Finisher-only pace fitting separates genuine position changes from places gained through other retirements. Qualifying order stays visible as a benchmark. Output includes a unique position-likelihood order, fractional mean finish, the 10th–90th percentile range, DNF risk, and win/podium probabilities. Each simulation has exactly one winner and up to three podium places; retirement is sampled rather than applied as a hard probability threshold. Disqualifications are censored from pace/reliability fitting. **PRED defaults to most likely finishing positions**: a one-driver-per-position assignment maximizes the sum of simulated marginal position probabilities (expected exact-position hits). It does not claim the most probable joint full race order. Average finish and win odds remain separate estimates and selectable orders (`--ordering mean` / `--ordering win`). Unknown qualifying pace uses the prior-data median; it is not treated as pole pace.

**Home → FORECAST / RESULTS** (or **F**) opens cached forecasts in **ASCII RACE DUEL**. Each driver has a forecast `[o=o]` lane and actual `[O=O]` lane on a shared finishing-position axis, with `[x=x]` for a confirmed retirement. Left is P1; pending results stay unknown. Arrow keys select and scroll cars. **A** switches between ASCII art and the detailed table; **V** switches result/odds details. The order selector offers the saved forecast, position likelihood, average finish and win odds; comparison scores update for the selected order. Older snapshots retain their original forecast order, and need regeneration for position likelihood when they lack a saved distribution. Results show qualifying, predicted and actual positions, signed error bars, model-versus-qualifying MAE, probability Brier scores and interval coverage. Positive bars mean the driver finished better than the forecast; negative means worse. Missing actuals stay unknown. **PREDICTION / DATA TOOLS → FORECAST BACKTEST** generates comparisons for the selected season in a background process. Downloaded result summaries become available after `tabularize` and `features`; reload the view with **F5**.

Weather controls are **auto**, **reference**, **dry**, **mixed**, and **wet**. Auto uses a saved, pre-cutoff [Open-Meteo](https://open-meteo.com/en/docs) race-start-hour precipitation probability when available. Its conversion into dry/mixed/wet weights `(1-p, 2p/3, p/3)` is an explicit assumption: hourly rain probability is not whole-race wet-weather probability. `--rain-probability 0.6` supplies a manual scenario. Missing forecasts use the historical reference and are labelled **weather unknown**, never observed dry. The reference includes historical weather; wet/mixed multipliers add risk and pace dispersion as sensitivity assumptions, not learned driver rain skill. Every default forecast includes all three scenario means for inspection. The default CLI and Tools weather setting is **auto**, so available pre-cutoff weather changes the simulated order, DNF risk and win/podium odds without an extra flag. The **RETIREMENT WATCH** shows the highest driver risks and their current-season team DNF counts; Cadillac and Aston Martin acquire elevated risk from recorded results, rather than a hardcoded team penalty. Counts are car starts, so two cars in a race contribute two observations. Unknown/new teams use a smoothed fleet prior.

`--seed` and `--simulations` make simulations reproducible (default 42 / 10,000). Unique snapshots and their model settings, fitted samples, cutoff and weather assumptions are saved under `data/processed/forecasts/`; reruns never overwrite earlier forecasts. Forecasts generated after a race are labelled retrospective even when an earlier cutoff is supplied. Backtests fit only prior available races and save separately as `probabilistic_backtest_*`; they never use the target's actual weather/results as input. They score position error, winner/podium/DNF Brier and log loss, reliability bins and interval coverage against qualifying, uniform odds and prior DNF-rate baselines. These are retrospective diagnostics, not a guarantee that probabilities are calibrated or that the model beats qualifying order.

**QUICK HISTORY** imports qualifying/results summaries for the selected season without downloading telemetry. The CLI accepts several explicit seasons, as above. Summaries come from the free [Jolpica API](https://github.com/jolpica/jolpica-f1/tree/main/docs), with bounded requests, throttling and a local cache. They have reconstructed availability times and may contain later classification amendments: this is a retrospective archive benchmark, not proof of forecasts saved live. Ambiguous qualifying/result driver fields are excluded. Missing telemetry/weather stays unknown. Detailed same-event FastF1 records are retained when refreshing summaries.

The earlier ordinal benchmark reports used an incorrect DNF label for Jolpica's newer **Lapped** status. That status now counts as a completed race, separately from classified retirements, following the [source status documentation](https://github.com/jolpica/jolpica-f1/blob/main/docs/endpoints/status.md). `tabularize` repairs old local imports and `features` rebuilds history; schema 3 prevents reusing the old model-selection reports. Earlier reported accuracy figures are superseded. Existing six-candidate point-model evaluation remains available through `evaluate`; it must be regenerated after the label repair.

Current probability-model diagnostic: **60 cached races** (2024: 24, 2025: 22, 2026: 14), 5,000 simulations, seed 42, prior-only fitting. Position-likelihood ordering has MAE **3.445** and exact-position hit rate **14.5%**; average-finish ordering has MAE **3.216** and hit rate **14.9%**; qualifying has MAE **3.165** and hit rate **15.6%**. The default likelihood assignment optimizes expected exact-position matches, a different objective from mean position error. These measurements do not establish future superiority. Weather effects remain sensitivity assumptions, with no as-of historical forecast archive used for this diagnostic. Full scores, settings and reliability bins are in `data/processed/probabilistic_backtest_report.json`.

Race history and training eligibility follow UTC event and publication times, not numeric round order. Driver/team source IDs and physical circuit keys connect the two data sources. Grand Prix names are separate from host venues: the [2026 Bahrain GP took place at Sepang, Malaysia](https://corp.formula1.com/formula-1-and-fia-confirm-that-malaysia-will-join-the-2026-calendar-as-host-venue-for-the-bahrain-grand-prix/). Bahrain, Malaysia and Sepang resolve the same current event; cancelled entries are excluded. Venue checks prevent a stale round mapping from fetching weather for another circuit. The directory shows the venue beside the event name. Starting-grid amendments use timestamped grid sources or explicit manual scenarios.

## Files, verification and limitations

Probability forecasting lives in `src/models/probabilistic.py`, `forecast_weather.py`, `src/pipeline/forecast_storage.py`, `src/evaluation/forecast.py`, and `src/race_control/forecast_ui.py` / `forecast_data.py`.

`src/race_control/` contains `data.py`/`live.py` adapters, `state.py`, `replay.py`, `position.py`, `strategy.py`, `ui.py`/`terminal.tcss`, and the authored `demo.py`. Existing predictor modules remain in place. Replay/geometry cache is under `data/cache/race_control/`; plans/settings/seeds and rotating logs under `data/race_control/`; pipeline results under `data/processed/`.

```bash
uv sync
uv run pytest -q
uv run python -m compileall -q src tests run_pipeline.py
```

The offline suite covers state merges, ordering/duplicates, flags/pits/lapping, stale feeds, replay leakage/seek, geometry, seeded feasibility, cutoff fitting, live protocol states, existing predictor regressions, input/keyboard handling and both terminal sizes. Live network checks are separate. Real cached replay and planner flows were exercised through Textual's headless pilot and inspected as SVG exports. The actual default and `--demo` commands were also exercised through a pseudo-terminal, including navigation and Q/Ctrl+C/Ctrl+D exits; alternate-screen and termios restoration were checked. Native Terminal UI automation was blocked by this environment, so no native-window visual verification is claimed.

Exports: `reports/race-control-demo.svg`, `reports/race-control-compact.svg`, `reports/race-control-bahrain.svg`, `reports/race-control-planner.svg`. The original NumPy/pandas timedelta deprecation warnings remain. No project lint/type-check command was configured; compilation and tests are the automated checks.
## Resumable, scoped backfill

Refresh now selects one season and an inclusive race range (Australia through
Bahrain by default in the terminal). It does not automatically fetch the previous
three seasons. Names are resolved against the published calendar and sorted by
scheduled UTC race time. Future/in-progress races are excluded using a conservative
four-hour completion buffer; this buffer is not a substitute for source result
availability timestamps.

```bash
uv run python run_pipeline.py ingest --seasons 2026 --from-race Australia --through-race Bahrain
uv run python run_pipeline.py ingest-status
```

Every successful qualifying or race session is saved atomically under
`data/processed/raw/checkpoints-v1/`. The tracker is
`data/processed/raw/ingestion_progress.json`. A rate-limit exception stops ingestion
immediately, without trying later races, retrying, disabling the limiter, or resetting
its counter. The limit counts API requests, not sessions. Resume the same command
later; saved sessions are loaded locally, including qualifying saved before a race
result request failed. Ctrl+C also retains successful checkpoints.

After a successful backfill, run `tabularize` and `features`. The terminal refresh
runs these stages automatically only if ingestion completes. Existing raw races
outside the chosen range are retained; each refreshed race replaces its whole driver
field. Training history is never fetched implicitly. Full model comparison still
requires more than 40 training plus 10 calibration races; a small backfill does not
establish learned-model accuracy.

For a single circuit in explicit earlier seasons, use:

```bash
uv run python run_pipeline.py ingest --seasons 2023 2024 2025 --race Singapore
```


Probability screen exports: `reports/probabilistic-forecast-120.svg`, `reports/probabilistic-forecast-80.svg`, `reports/probabilistic-results-120.svg`, `reports/probabilistic-results-80.svg`.

ASCII comparison exports: `reports/ascii-forecast-120.svg`, `reports/ascii-forecast-80.svg`, `reports/ascii-results-120.svg`, `reports/ascii-results-80.svg`.
