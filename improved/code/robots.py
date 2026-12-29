"""From robots.txt snapshots to the blocking week G_i and the unblocking week of each domain.

Section 5.1: a publisher blocks a GenAI bot when its robots.txt names that bot's user agent (Table WA.5)
in a group with an explicit Disallow line. Section 5.2: G_i is the week of the first Disallow for any GenAI crawler.
"""
import pandas as pd

import settings as S


def week_of(dates, week_start=None):
    """First day of the week that holds each date (week_start: 0 = Monday ... 6 = Sunday). Takes a Series."""
    ws = S.WEEK_START if week_start is None else week_start
    d = pd.to_datetime(pd.Series(dates)).dt.normalize()
    shift = (d.dt.dayofweek - ws) % 7
    return d - pd.to_timedelta(shift, unit="D")


def parse_groups(body):
    """robots.txt -> list of (set of user-agent tokens, list of (directive, path))."""
    groups, agents, rules, last = [], set(), [], None
    for raw in (body or "").splitlines():
        line = raw.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key, val = key.strip().lower(), val.strip()
        if key == "user-agent":
            if last == "rule":  # a new group starts
                groups.append((agents, rules))
                agents, rules = set(), []
            agents.add(val.lower())
            last = "agent"
        elif key in ("disallow", "allow"):
            rules.append((key, val))
            last = "rule"
    if agents:
        groups.append((agents, rules))
    return groups


def blocks(body, agent_list, scope=None):
    scope = S.DISALLOW_SCOPE if scope is None else scope
    wanted = set(agent_list)
    for agents, rules in parse_groups(body):
        if not agents & wanted:  # "*" is not an explicit agent of the list
            continue
        for key, path in rules:
            if key != "disallow" or path == "":
                continue
            if scope == "root" and path != "/":
                continue
            return True
    return False


def blocking_weeks(robots, agent_list):
    """One row per domain: G (first blocking week, NaT if never) and U (first unblocking week after G, NaT if none)."""
    c = S.ROBOTS_COLUMNS
    df = robots.rename(columns={c["domain"]: "domain", c["date"]: "date", c["client"]: "client", c["body"]: "body"})
    df["date"] = pd.to_datetime(df["date"])
    df["blocks"] = [blocks(b, agent_list) for b in df["body"].fillna("")]
    if S.SNAPSHOT_CLIENT in ("desktop", "mobile"):
        df = df[df["client"] == S.SNAPSHOT_CLIENT]
    df = df.groupby(["domain", "date"], as_index=False)["blocks"].max().sort_values(["domain", "date"])
    out = []
    for dom, g in df.groupby("domain", sort=True):
        dates, flags = list(g["date"]), list(g["blocks"])
        G = U = pd.NaT
        first_snapshot = dates[0]
        if any(flags):
            k = flags.index(True)
            first_block = dates[k]
            if S.SNAPSHOT_TO_WEEK == "first_block" or k == 0:
                G = week_of(pd.Series([first_block]))[0]
            elif S.SNAPSHOT_TO_WEEK == "midpoint":
                mid = dates[k - 1] + (first_block - dates[k - 1]) / 2
                G = week_of(pd.Series([mid.normalize()]))[0]
            elif S.SNAPSHOT_TO_WEEK == "after_last_clean":
                G = week_of(pd.Series([dates[k - 1]]))[0] + pd.Timedelta(days=7)
            else:
                raise SystemExit(f"unknown SNAPSHOT_TO_WEEK {S.SNAPSHOT_TO_WEEK}")
            later = [d for d, f in zip(dates[k + 1:], flags[k + 1:]) if not f]
            if later:
                U = week_of(pd.Series([later[0]]))[0]
        # blocking already in its first snapshot: the blocking week is unknown (log/frozen.txt, step b); the panel drops it
        blocks_first = bool(flags[0])
        out.append({"domain": dom, "G": G, "U": U, "first_snapshot_week": week_of(pd.Series([first_snapshot]))[0],
                    "blocks_at_first_snapshot": blocks_first})
    return pd.DataFrame(out)
