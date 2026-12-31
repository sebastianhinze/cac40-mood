"""The calendars against dates that the exchanges published, and the verdict."""

import numpy as np
import pandas as pd

from cac40_mood.trading import half_days_world as world

ALL_YEARS = range(2000, 2028)


def _in_year(days: world.Days, year: int) -> list[str]:
    return sorted(str(day.date()) for dates in days.values() for day in dates if day.year == year)


def test_calendars_match_published_dates():
    # ASX, Borsa Istanbul, Oslo (Cboe's list for 2027), Bursa Malaysia, Hong Kong.
    assert _in_year(world.last_weekdays(ALL_YEARS), 2027) == ["2027-12-24", "2027-12-31"]
    assert _in_year(world.istanbul(ALL_YEARS), 2026) == ["2026-03-19", "2026-05-26", "2026-10-28"]
    assert _in_year(world.oslo(ALL_YEARS), 2027) == ["2027-03-24"]
    assert "2018-02-15" in _in_year(world.kuala_lumpur(ALL_YEARS), 2018)
    assert _in_year(world.chinese_eves(ALL_YEARS), 2026) == [
        "2026-02-16",
        "2026-12-24",
        "2026-12-31",
    ]


def test_short_day_moves_to_friday_when_the_eve_is_on_a_weekend():
    assert _in_year(world.last_weekdays(ALL_YEARS), 2022) == ["2022-12-23", "2022-12-30"]
    assert _in_year(world.wellington(ALL_YEARS), 2011) == []
    assert _in_year(world.frankfurt(ALL_YEARS), 2018) == ["2018-12-28"]


def test_tokyo_stops_when_the_half_days_were_abolished():
    days = [day for dates in world.tokyo(ALL_YEARS).values() for day in dates]
    assert max(days) == pd.Timestamp("2009-01-05")


def test_tel_aviv_has_only_fridays_since_the_new_trading_week():
    fridays = world.tel_aviv(ALL_YEARS)["Fridays"]
    assert str(fridays[0].date()) == "2026-01-09"
    assert {day.dayofweek for day in fridays} == {4}


def _table(average: float, first_day: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range(first_day, periods=60, freq="60D")
    trade = pd.Series(average + rng.normal(0, 0.005, 60), index=days)
    return pd.DataFrame({"trade": trade, "extra": trade})


def test_verdict_needs_a_clear_result_that_survives_costs():
    strong = {name: _table(0.004, "2005-01-03", 1) for name in world.EXCHANGES}
    text = world.report(strong | {"Tel Aviv": _table(0.0, "2005-01-03", 2)})
    main_table = text.split("## Details")[0]
    assert main_table.count("| HOLDS UP |") == 1
    assert main_table.count("| DOES NOT HOLD UP |") == 1
