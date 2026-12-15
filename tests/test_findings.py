"""Findings code on synthetic data: the DiD recovers a planted effect, and the placebo is ~0."""

import datetime as dt

import numpy as np
import polars as pl

from trendpulse.analysis import findings as f


def _weekly(n_ctrl: int, effect: float, event_week: dt.date, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    weeks = pl.date_range(dt.date(2019, 6, 3), dt.date(2023, 12, 25), "1w", eager=True)
    rows = []
    for p in range(n_ctrl + 1):
        level = rng.uniform(2, 6)
        y = level + 0.002 * np.arange(len(weeks)) + rng.normal(0, 0.05, len(weeks))
        if p == 0:  # treated: + effect in weeks 0..3 after the event
            k = np.array([(w - event_week).days // 7 for w in weeks])
            y = y + effect * ((k >= 0) & (k <= 3))
        rows.append(pl.DataFrame({"page_id": p, "week": weeks, "y": y}))
    return pl.concat(rows)


def test_did_recovers_planted_effect_and_placebo_is_null():
    event = dt.date(2022, 9, 5)  # a Monday
    wk = _weekly(60, np.log(2), event)
    ev = pl.DataFrame(
        {
            "lang": ["en"],
            "prev_page": [0],
            "sequel_page": [-1],
            "qid": ["Q1"],
            "prev_qid": ["Q0"],
            "event_week": [event],
        }
    )
    pool = pl.DataFrame({"page_id": list(range(1, 61))})
    rng = np.random.default_rng(0)
    _, per = f._boot_events(f._event_panel(ev, wk, pool, 0), rng)
    eff = {p["period"]: p["log_effect"] for p in per}
    assert abs(eff["effect (weeks 0..3)"] - np.log(2)) < 0.1
    assert abs(eff["pre-trend check (weeks -8..-5)"]) < 0.1
    assert abs(eff["later (weeks 4..11)"]) < 0.1
    _, per = f._boot_events(f._event_panel(ev, wk, pool, f.PLACEBO_SHIFT), rng)
    assert abs({p["period"]: p["log_effect"] for p in per}["effect (weeks 0..3)"]) < 0.1


def test_did_controls_exclude_treated_and_sequel_pages():
    event = dt.date(2022, 9, 5)
    wk = _weekly(10, 1.0, event)
    ev = pl.DataFrame(
        {"lang": ["en"], "prev_page": [0], "sequel_page": [1], "qid": ["Q1"], "prev_qid": ["Q0"], "event_week": [event]}
    )
    pool = pl.DataFrame({"page_id": list(range(0, 11))})  # pool wrongly contains the treated page and the sequel
    panel = f._event_panel(ev, wk, pool, 0)
    # if the treated page were its own control, the gap would be ~0 in the effect weeks
    assert panel.filter(pl.col("k") == 0)["D"].item() > 0.5


def test_did_skips_controls_with_a_nearby_franchise_event():
    event = dt.date(2022, 9, 5)
    wk = _weekly(10, 1.0, event)
    ev = pl.DataFrame(
        {
            "lang": ["en"],
            "prev_page": [0],
            "sequel_page": [-1],
            "qid": ["Q1"],
            "prev_qid": ["Q0"],
            "event_week": [event],
        }
    )
    pool = pl.DataFrame({"page_id": list(range(1, 11))})
    # pages 1..8 have their own franchise event 10 weeks after: only 9 and 10 can be controls
    busy = pl.DataFrame({"page_id": list(range(1, 9)), "busy_week": [event + dt.timedelta(weeks=10)] * 8})
    panel = f._event_panel(ev, wk, pool, 0, busy)
    full = f._event_panel(ev, wk, pool, 0)
    assert panel.height == full.height  # the event survives with the 2 remaining controls
    assert not panel["y_c"].equals(full["y_c"])  # ...which differ from the unrestricted 5
