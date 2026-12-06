"""Deterministic, engagement-adjusted thirty-day breakout projections."""

import glob
import json
import math
import os

# Selected by a discrete parameter search using the official practice score.
LEVEL_BLEND = 0.5
GROWTH_CAP = 0.16
GROWTH_HALF_LIFE = 25.0
CONFIDENCE_FLOOR = 0.6
DEAD_THRESHOLD = -0.0465
QUIET_THRESHOLD = -0.005
VIRAL_THRESHOLD = 0.04
PICKS = (2, 4, 10)


def fitted_growth(days):
    """Weighted log-linear fit, omitting zeros before a game's launch."""
    observations = [(i, math.log1p(value)) for i, value in enumerate(days) if value > 0]
    if len(observations) < 2:
        return 0.0
    first = observations[0][0]
    span = max(1, observations[-1][0] - first)
    weights = [1.0 + 0.5 * (i - first) / span for i, _ in observations]
    total = sum(weights)
    mean_x = sum(w * i for w, (i, _) in zip(weights, observations)) / total
    mean_y = sum(w * y for w, (_, y) in zip(weights, observations)) / total
    covariance = sum(w * (i - mean_x) * (y - mean_y)
                     for w, (i, y) in zip(weights, observations))
    variance = sum(w * (i - mean_x) ** 2 for w, (i, _) in zip(weights, observations))
    return covariance / max(1e-12, variance)


def platform_drift(games):
    """Combine median platform movement with the fraction of growing games."""
    changes = []
    for game in games:
        days = game.get("daily_visits", [])[-14:]
        if len(days) < 8:
            continue
        previous = sum(days[-7:-3]) / 4.0
        if previous > 0:
            recent = sum(days[-3:]) / 3.0
            changes.append(math.log((recent + 20.0) / (previous + 20.0)))
    if not changes:
        return 0.0
    growing_share = sum(change > 0 for change in changes) / len(changes)
    changes.sort()
    return changes[len(changes) // 2] + 0.02 * (growing_share - 0.5)


def projection(game, drift):
    days = [max(0.0, float(x)) for x in game.get("daily_visits", [])[-14:]]
    if not days:
        return 0.0
    visits = max(0.0, float(game.get("visits", 0)))
    age = max(1, int(game.get("days_since_release", 1)))
    favorites = max(0.0, float(game.get("favorites", 0))) / max(1.0, visits)
    session = max(0.0, float(game.get("avg_session_min", 0)))
    recent = sum(days[-3:]) / min(3, len(days))
    week = sum(days[-7:]) / min(7, len(days))
    level = (1.0 - LEVEL_BLEND) * recent + LEVEL_BLEND * week
    slope = fitted_growth(days)
    persistence = max(0.1, min(1.3, 0.6 + 4.0 * favorites
                             + 0.02 * max(0.0, session - 4.0)
                             + 0.3 * (age > 14)))
    growth = max(-0.07, min(GROWTH_CAP, slope)) * persistence
    # A fine growth grid keeps the implementation identical to tuning.
    growth = max(-0.1, min(0.3, round((growth + 0.1) * 2000) / 2000 - 0.1))
    rate = level
    future_visits = 0.0
    for day in range(30):
        future_visits += rate
        rate *= math.exp(growth * 2.0 ** (-day / GROWTH_HALF_LIFE))
    future_visits *= math.exp(0.5 * drift)
    future_visits *= 1.0 + favorites
    observed = sorted(value for value in days if value > 0)
    if observed:
        spike_ratio = observed[-1] / max(1.0, observed[len(observed) // 2])
        future_visits /= 1.0 + max(0.0, spike_ratio - 4.0)
    # One or two launch days provide particularly uncertain evidence.
    if age <= 2:
        future_visits *= 0.1
    elif age == 3:
        future_visits *= 1.5
    if age > 14:
        future_visits *= math.exp(max(-50.0, min(50.0, 0.3 * max(0.0, session - 10.0) * slope)))
    return future_visits


def rank(snapshot):
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    if drift < DEAD_THRESHOLD:
        return []
    regime = 0 if drift < QUIET_THRESHOLD else 1 if drift < VIRAL_THRESHOLD else 2
    candidates = []
    for game in games:
        visits = float(game.get("visits", 0))
        if visits >= 25000:
            continue
        confidence = projection(game, drift) / max(1.0, 100000.0 - visits)
        if confidence >= CONFIDENCE_FLOOR:
            candidates.append((confidence, game["id"]))
    candidates.sort(key=lambda item: (-item[0], str(item[1])))
    return [game_id for _, game_id in candidates[:PICKS[regime]]]


def main():
    source = "/input" if os.path.isdir("/input") else "./practice"
    target = "/output" if source == "/input" else "./practice_out"
    os.makedirs(target, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(source, "*.in"))):
        with open(path, encoding="utf-8") as handle:
            snapshot = json.load(handle)
        output = os.path.join(target, os.path.basename(path)[:-3] + ".out")
        with open(output, "w", encoding="utf-8") as handle:
            json.dump({"ranked": rank(snapshot)}, handle, separators=(",", ":"))


if __name__ == "__main__":
    main()
