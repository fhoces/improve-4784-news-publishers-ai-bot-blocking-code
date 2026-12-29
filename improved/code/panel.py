"""Daily visits -> weekly log visits, joined with the blocking weeks (sections 3.1 and 5.2)."""
import numpy as np
import pandas as pd

import settings as S
from robots import week_of


def weekly_visits(daily):
    """Sum of desktop and mobile visits over the days of each week; returns domain, week, visits, n_days."""
    c = S.VISITS_COLUMNS
    df = daily.rename(columns={c["domain"]: "domain", c["date"]: "date"})
    df["date"] = pd.to_datetime(df["date"])
    parts = df[c["parts"]].apply(pd.to_numeric, errors="coerce")
    df["visits"] = parts.sum(axis=1, min_count=len(c["parts"]))  # a day with a blank part is missing
    df["week"] = week_of(df["date"])
    wk = df.groupby(["domain", "week"]).agg(visits=("visits", "sum"), n_days=("visits", "count")).reset_index()
    return wk


def build_panel(daily, gweeks, log=print):
    wk = weekly_visits(daily)
    n0 = len(wk)
    wk = wk[wk["n_days"] >= S.MIN_DAYS_PER_WEEK]
    log(f"weeks with fewer than {S.MIN_DAYS_PER_WEEK} days dropped: {n0 - len(wk)}")
    if S.DROP_ZERO_WEEKS:
        zero = wk["visits"] <= 0
        log(f"weeks with zero visits dropped: {int(zero.sum())}")
        wk = wk[~zero]
    start = wk["week"].min() if S.PANEL_START is None else week_of(pd.Series([pd.Timestamp(S.PANEL_START)]))[0]
    end = wk["week"].max() if S.PANEL_END is None else week_of(pd.Series([pd.Timestamp(S.PANEL_END)]))[0]
    wk = wk[(wk["week"] >= start) & (wk["week"] <= end)].copy()
    wk["y"] = np.log(wk["visits"])
    if not np.isfinite(wk["y"]).all():
        raise SystemExit("non-finite log visits in the panel")
    p = wk.merge(gweeks, on="domain", how="left")
    missing = p["G"].isna() & ~p["domain"].isin(gweeks["domain"])
    if missing.any():
        raise SystemExit(f"domains without robots.txt snapshots: {sorted(p.loc[missing, 'domain'].unique())}")
    # a domain blocking after the last panel week is never treated in this panel
    p.loc[p["G"] > end, ["G", "U"]] = pd.NaT
    # always treated: blocking in or before the first panel week (no pre-period)
    # also a domain whose first robots.txt snapshot already blocks (frozen note, step b): its blocking week is unknown
    first = p["blocks_at_first_snapshot"].fillna(False).astype(bool) if "blocks_at_first_snapshot" in p else False
    always = (p["G"].notna() & (p["G"] <= start)) | first
    log(f"always-treated domains dropped: {sorted(p.loc[always, 'domain'].unique())}")
    p = p[~always]
    # drop observations after the first unblocking week (section 5.2)
    if S.UNBLOCK_DROP == "after":
        cut = p["U"].notna() & (p["week"] > p["U"])
    elif S.UNBLOCK_DROP == "from":
        cut = p["U"].notna() & (p["week"] >= p["U"])
    else:
        raise SystemExit(f"unknown UNBLOCK_DROP {S.UNBLOCK_DROP}")
    log(f"rows dropped after unblocking: {int(cut.sum())}")
    p = p[~cut]
    # calendar index of weeks, so a dropped week leaves a gap instead of shifting later weeks
    p["t"] = (p["week"] - start).dt.days // 7
    p["g"] = np.where(p["G"].notna(), (p["G"] - start).dt.days / 7, np.inf)
    if (np.isfinite(p["g"]) & (p["g"] % 1 != 0)).any():
        raise SystemExit("a blocking week does not start on the panel's first weekday (check WEEK_START)")
    return p[["domain", "week", "t", "g", "y", "visits"]].reset_index(drop=True)
