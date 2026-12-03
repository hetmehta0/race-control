# RACE CONTROL roadmap

Live board: the RACE CONTROL roadmap whiteboard in Claude. This file is the versioned copy.

## Done
- **Backed up** to a private GitHub repo.
- **Lap cache** (`ingest-laps`): practice and race laps per session from FastF1's local cache, then OpenF1. Resumable, pauses on rate limits and timeouts.
- **L1 / Elastic Net experiment** (`regularisation`): ties FormRidge using roughly half its inputs; not promoted.

## Now
- **Non-linear tyre model.** Warm-up, steady wear and a sigmoid "cliff" per compound: a wear state of 0 (fresh) to 1 (cooked) over tyre age. Pooled across tracks, evaluated walk-forward against the planner's current linear slope, then wired into the strategy planner.
- **Recalibrate the odds.** Win odds of 25–34% came true 41–48% of the time; 80% ranges caught 87%.
- **Dependency warnings.** The 777 warnings come from pandas 2.3.3 with NumPy 2.5; update the pin.

## Next
- **Safety-car model.** Per-track safety-car and VSC odds by lap, replacing the flat 30% / random-lap assumption.
- **FP2 long-run pace feature** for the predictor: the input most likely to beat qualifying order.
- **Validate strategy calls.** Replay real races: the planner's call against the team's, and how it turned out.

## Neural-network track (after the tyre model)
1. **Lap-time network.** Predict each lap from compound, tyre age, fuel, stint, track evolution and temperature (~150k cached laps). A direct challenger to the tyre model on held-out races.
2. **Simulator surrogate.** A network that approximates the Monte Carlo strategy simulator, so live pit-wall calls return in milliseconds.
3. **Reinforcement learning for pit calls.** An agent trained in the simulator. Only as good as the simulator, so it comes last.

Not planned: a network that outputs "the optimal strategy" from history. Teams' past calls are not optimal labels, and about 150 races is too few outcomes to learn from directly.

## Later
- **Lap-by-lap race simulator** that joins the predictor and the strategy engine.
- **Bayesian skill model** (PyMC) formalising the hand-coded shrinkage.
- **Live mode** tested on a real session.
