"""Authored fictional data for deterministic, network-free demonstrations.

No driver, race or circuit in this fixture represents an actual F1 result.
"""
from __future__ import annotations

from .position import CircuitGeometry
from .replay import ReplaySession
from .state import Event


def demo_session() -> ReplaySession:
    events: list[Event] = []

    def emit(t: float, kind: str, data: dict, driver_id: str | None = None) -> None:
        events.append(Event(f"demo-{len(events):05}", round(t, 4), kind, driver_id, data, "DEMO / synthetic fixture"))

    geometry = CircuitGeometry(
        # Original, authored fictional outline. Start/finish on the lower straight.
        points=[(25, 0), (80, 0), (96, 6), (103, 20), (99, 31), (87, 33),
                (78, 24), (71, 24), (69, 48), (54, 61), (33, 64), (17, 58),
                (13, 49), (30, 43), (41, 38), (43, 30), (33, 27), (13, 31),
                (2, 23), (0, 11), (8, 3)],
        sector_fractions=(0.0, 0.38, 0.72, 1.0),
        profile=[(0.0, 0.0), (0.12, 0.20), (0.24, 0.30), (1 / 3, 0.38),
                 (0.48, 0.52), (2 / 3, 0.72), (0.84, 0.81), (1.0, 1.0)],
        label="Foundry Park — fictional demonstration circuit",
    )
    drivers = [
        ("11", "AVA", "Ava Mercer", "Vector", "MEDIUM"),
        ("22", "BEN", "Ben Okada", "Vector", "SOFT"),
        ("33", "CAM", "Cam Rivera", "Atlas", "MEDIUM"),
        ("44", "DEV", "Dev Arora", "Atlas", "HARD"),
        ("55", "ELI", "Eli Meyer", "Orbit", "MEDIUM"),
        ("66", "FIN", "Fin Rossi", "Orbit", "SOFT"),
        ("77", "GIA", "Gia Novak", "North", "HARD"),
        ("88", "HAL", "Hal Chen", "North", "MEDIUM"),
    ]
    emit(0, "session", {"session_name": "Foundry Park / SYNTHETIC DEMO", "total_laps": 12})
    emit(0, "track", {"status": "GREEN"})
    emit(0, "weather", {"air_temp": 24.0, "track_temp": 36.0, "rainfall": False, "source": "synthetic observation"})
    emit(0, "message", {"text": "DEMO: fictional drivers, timing and circuit. Not live or historical results."})
    for index, (number, abbreviation, name, team, compound) in enumerate(drivers):
        pace = 60 + index * 0.5
        emit(0, "driver", {
            "abbreviation": abbreviation, "name": name, "team": team,
            "position": index + 1, "lap": 0, "gap": round(index * 1.6, 1),
            "interval": 0.0 if not index else 1.6, "lapped": 0,
            "compound": compound, "tyre_age": 0, "stint": 1, "in_pit": False,
            "stops": 0, "retired": False, "last_lap": pace,
            "checkpoint_time": 0.0, "checkpoint_progress": max(0.0, 0.10 - index * 0.012),
            "checkpoint_lap": 0,
        }, number)
        t = 0.0
        completed = 0
        stint_age = 0
        while completed < 12 and t < 960:
            lap_seconds = pace + completed * 0.16
            if 280 <= t < 390:
                lap_seconds *= 1.48
            elif 160 <= t < 210:
                lap_seconds *= 1.20
            if t < 440 < t + lap_seconds:
                lap_seconds += 35  # Red flag interruption, not a normal pace observation.
            for sector in (1, 2, 3):
                checkpoint = t + lap_seconds * sector / 3
                if number == "88" and checkpoint >= 355:
                    break
                if 570 < checkpoint < 660:  # Deliberate all-driver timing outage.
                    continue
                if 440 < checkpoint < 475:
                    continue
                progress = geometry.sector_fractions[sector] % 1
                fields = {"checkpoint_time": checkpoint, "checkpoint_progress": progress,
                          "checkpoint_lap": completed + (sector == 3),
                          "sector_times": {sector: lap_seconds / 3}}
                if sector == 3:
                    reported_lap = completed + 1
                    if number == "77" and checkpoint > 500:
                        reported_lap = max(0, reported_lap - 1)
                        fields["checkpoint_lap"] = reported_lap
                    fields.update(lap=reported_lap, last_lap=round(lap_seconds, 3), tyre_age=stint_age + 1,
                                  gap=round(index * 1.6 + completed * index * 0.18, 1), interval=1.6 + index * 0.18)
                emit(checkpoint, "driver", fields, number)
            t += lap_seconds
            completed += 1
            stint_age += 1
            if number == "88" and t > 355:
                break
    # Small opening events make event stepping useful immediately.
    emit(4, "message", {"text": "Timing anchors are independent of confirmed order; map dots are estimates."})
    emit(30, "driver", {"in_pit": True}, "22")
    emit(30, "message", {"text": "BEN enters PIT. Stop duration remains unknown until exit."})
    emit(34, "driver", {"position": 5, "gap": 20.2}, "22")
    for number, position in [("33", 2), ("44", 3), ("55", 4)]:
        emit(34, "driver", {"position": position}, number)
    emit(49, "driver", {"in_pit": False, "stops": 1, "compound": "HARD", "stint": 2,
                         "tyre_age": 0, "checkpoint_time": 49.0, "checkpoint_progress": 0.04,
                         "checkpoint_lap": 0}, "22")
    emit(49, "message", {"text": "BEN exits PIT: observed transit 19 s; HARD tyre confirmed."})
    emit(160, "track", {"status": "VSC"})
    emit(160, "message", {"text": "Virtual Safety Car: reassess pit loss and track position."})
    emit(210, "track", {"status": "GREEN"})
    emit(280, "track", {"status": "SC"})
    emit(300, "driver", {"in_pit": True}, "33")
    emit(317, "driver", {"in_pit": False, "stops": 1, "compound": "HARD", "stint": 2,
                          "tyre_age": 0, "checkpoint_time": 317.0, "checkpoint_progress": 0.03,
                          "checkpoint_lap": 4}, "33")
    emit(355, "driver", {"retired": True, "position": 8}, "88")
    emit(355, "message", {"text": "HAL retired — estimate no longer circulates."})
    emit(390, "track", {"status": "GREEN"})
    emit(440, "track", {"status": "RED"})
    emit(440, "message", {"text": "RED FLAG: normal motion suspended; unsupported restart strategy is qualified."})
    emit(475, "track", {"status": "GREEN"})
    emit(510, "driver", {"lapped": 1, "gap": "+1 LAP"}, "77")
    emit(510, "message", {"text": "GIA confirmed one lap down. Classification stays independent of map progress."})
    emit(570, "message", {"text": "DEMO timing interruption begins; extrapolation is bounded, then freezes."})
    emit(660, "message", {"text": "Timing messages resume; new checkpoints correct visual estimates."})
    emit(700, "weather", {"air_temp": 23.0, "track_temp": 31.0, "rainfall": True, "source": "synthetic observation"})
    emit(700, "message", {"text": "Rain observed. Dry tyre predictions are qualified until conditions stabilise."})
    end = max(e.event_time for e in events) + 1
    emit(end, "session", {"finished": True})
    return ReplaySession("Foundry Park / SYNTHETIC DEMO", None, None, events, 12, geometry,
                         {"source": "DEMO", "synthetic": True, "geometry_source": "original authored fictional centreline",
                          "event_times": "deterministic authored fixture", "pit_loss": 20.0})
