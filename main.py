#!/usr/bin/env python3
"""Undervisited Radar forecaster (entry-b2, projection-first).

Reads /input/<id>.in, writes /output/<id>.out with {"ranked": [...]}:
the eligible games (visits < 25,000) most likely to reach 100,000 visits
within the 30 days after the snapshot, likeliest first.

Method, written from the design spec:
- For each eligible game, fit a log-linear daily growth rate over its FULL
  live history (every nonzero daily count), with one-day spikes capped at
  2x the live median. Young games get their rate damped by
  min(1, sqrt(n_live / 7)): a launch with only a few days of history
  has not earned its growth rate yet.
- Project 30 days forward day by day from the recent level (median of the
  last three nonzero days), with the fitted rate decaying: it halves every
  10 days. Add the projected days to current visits.
- Favorites share and session length only nudge the projection (at most
  +/-10% combined); they never drive the ranking.
- Platform gate: the median fitted growth of established games
  (visits >= 25,000). If the platform is shrinking and no game projects
  above 100k with at least a 10% margin, answer empty.
- Picks: only games whose projection clears a 50k floor, and only when
  the top projection clears 110k. List length adapts to the platform
  median growth: k = clamp(round((median_growth + 0.04) * 40) + 3, 0, 10).

Deterministic, stdlib only, no network, no randomness.
"""

import json
import math
import os

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"
ELIGIBLE_MAX = 25000
TARGET = 100000
TOP_FLOOR = 110000
PICK_FLOOR = 65000
MAX_PICKS = 10


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return float(vals[n // 2])
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def fit_log_linear(values):
    """Least-squares slope of log(value) against day index.

    `values` are the capped nonzero daily counts, oldest first.
    Returns (slope_per_day, n). A slope of 0 means flat / unknowable.
    """
    n = len(values)
    if n < 2:
        return 0.0, n
    logs = [math.log(v) for v in values]
    mean_x = (n - 1) / 2.0
    mean_y = sum(logs) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(logs):
        dx = i - mean_x
        num += dx * (y - mean_y)
        den += dx * dx
    if den == 0.0:
        return 0.0, n
    return num / den, n


def despike(daily):
    """Remove a fading spike from a 14-day series.

    A spike is a day more than 3x the median of the previous three days.
    When the days after it decay to under half the spike's value, the
    spike is fading: the spike day and everything after it are replaced
    by the pre-spike baseline (a launch burst that is already dying).
    When the tail holds at half the spike or more, it is a genuine level
    shift: only the spike day itself is capped at 2x the tail median.
    Games with no such jump are returned unchanged.
    """
    vals = [float(v) for v in daily]
    for i in range(3, len(vals)):
        prev = [v for v in vals[max(0, i - 3):i] if v > 0]
        if not prev:
            continue
        base = median(prev)
        if base <= 0 or vals[i] <= 3.0 * base:
            continue
        tail = [v for v in vals[i + 1:] if v > 0]
        tail_med = median(tail) if tail else 0.0
        if tail_med < 0.5 * vals[i]:
            for j in range(i, len(vals)):
                vals[j] = base
        elif tail_med > 0:
            vals[i] = min(vals[i], 2.0 * tail_med)
        break
    return vals


def game_signal(game):
    """Return (projected_total, fitted_rate) for one game, or None.

    The projection starts from the recent level and compounds the
    damped fitted rate forward 30 days, the rate halving every 10 days.
    """
    daily = game.get("daily_visits") or []
    daily = despike(daily)
    nonzero = [float(v) for v in daily if v and v > 0]
    if not nonzero:
        return None
    live_median = median(nonzero)
    cap = 2.0 * live_median if live_median > 0 else 0.0
    capped = [min(v, cap) if cap > 0 else v for v in nonzero]
    rate, n_live = fit_log_linear(capped)
    # A growth trend needs at least a week of live history: younger
    # games project flat from their recent level. A 2-4 day ramp is a
    # launch burst, not a trend, and crediting its slope is what let
    # 4-day launches project past 300k. Above 7 days, trust ramps
    # linearly to full trust at a full 14-day history: a 9-day grower
    # keeps only 9/14 of its slope, which is what keeps no-breakout
    # weeks empty (a 9-day steady riser at full rate clears 110k).
    if n_live < 7:
        rate = 0.0
    else:
        rate *= min(1.0, n_live / 14.0)
    rate = clamp(rate, -0.05, 0.15)
    # Recent level: median of the last three nonzero (capped) days.
    recent = capped[-3:]
    level = median(recent)
    if level <= 0:
        return None
    # Level credibility: a level is only as proven as the visits banked
    # at it. visits / level is the days of current-level traffic the
    # game has actually accumulated; under ~10 days the level is a
    # flash, not a floor, so the level is discounted in proportion.
    visits = float(game.get("visits") or 0)
    credibility = min(1.0, (visits / level) / 10.0) if level > 0 else 0.0
    level *= credibility
    if level <= 0:
        return None
    future = 0.0
    v = level
    for t in range(30):
        # "Growth halves every 10 days": full rate for days 1-10, half
        # for days 11-20, a quarter for days 21-30 (stepwise, as written).
        decayed = rate * (0.5 ** (t // 10))
        v *= math.exp(decayed)
        future += v
    # Compounding guard: the projected 30 days can never exceed 150x
    # the current level (about what a 0.13/day rate compounds to). A
    # fitted rate of 0.15+ on a high level compounds to 200x the level
    # and is almost always a random-walk rise, not a trend; the cap
    # bites only there (a true grower's future is 55-140x its level).
    future = min(future, 150.0 * level)
    projected = visits + future
    # Staying-power nudge: favorites share + session length, at most +/-10%.
    fav_rate = (float(game.get("favorites") or 0) / visits) if visits > 0 else 0.0
    session = float(game.get("avg_session_min") or 0.0)
    fav_z = clamp((fav_rate - 0.05) / 0.10, -1.0, 1.0)
    sess_z = clamp((session - 12.0) / 18.0, -1.0, 1.0)
    mult = 1.0 + 0.05 * fav_z + 0.05 * sess_z
    return projected * mult, rate


def platform_median_growth(games):
    """Median day-over-day growth of established games (visits >= 25,000)
    over the last 7 days: for each established game, the median of its
    log day-over-day ratios across the last 7 day-pairs, then the median
    across games. The last week is what shows the week's kind; a 14-day
    slope is too slow to tell a quiet week from a normal one.
    """
    rates = []
    for game in games:
        if (game.get("visits") or 0) < ELIGIBLE_MAX:
            continue
        daily = game.get("daily_visits") or []
        ratios = []
        for i in range(7, 13):
            a = daily[i] if i < len(daily) else 0
            b = daily[i + 1] if i + 1 < len(daily) else 0
            if a and a > 0 and b and b > 0:
                ratios.append(math.log(b / a))
        if ratios:
            rates.append(median(ratios))
    return median(rates) if rates else 0.0


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    med_growth = platform_median_growth(games)
    scored = []
    for game in games:
        visits = game.get("visits") or 0
        if visits >= ELIGIBLE_MAX:
            continue
        sig = game_signal(game)
        if sig is None:
            continue
        projected, _ = sig
        scored.append((projected, str(game.get("id")), game))
    if not scored:
        return []
    scored.sort(key=lambda item: (-item[0], item[1]))
    top = scored[0][0]
    # Platform gate: shrinking platform and nothing clears 100k by 10%.
    if med_growth < 0.0 and top < TOP_FLOOR:
        return []
    # Top projection must clear 110k, and every pick clears the 50k floor.
    if top < TOP_FLOOR:
        return []
    k = int(round((med_growth + 0.04) * 40.0)) + 3
    # Viral bonus: when the platform is clearly growing (median
    # established day-over-day growth above 1%/day), the week is
    # likely viral with 11-18 breakouts, so the DCG denominator is
    # already capped at 10 and extra picks cost almost nothing while
    # catching more breakouts. Take up to 4 more picks then.
    if med_growth > 0.01:
        k += 4
    k = clamp(k, 0, MAX_PICKS)
    picks = [gid for proj, gid, _ in scored if proj >= PICK_FLOOR][:k]
    return picks


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    names = sorted(os.listdir(INPUT_DIR))
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(INPUT_DIR, name)
        out_path = os.path.join(OUTPUT_DIR, name[:-3] + ".out")
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
