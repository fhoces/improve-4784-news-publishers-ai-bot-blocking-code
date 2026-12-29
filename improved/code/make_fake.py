"""Made-up input files of the shape the paper describes (sections 3.1, 3.2, 3.4, 5.1, 5.2). They mean nothing.

python3 code/make_fake.py <out folder> [--seed N] [--effect X]

visits.csv: one row per domain and day, 1 Jan 2019 to 28 Feb 2026 (section 3.1), desktop and mobile visits,
  a few blank days. robots.csv: one robots.txt body per domain, monthly crawl date and client (desktop, mobile),
  as the HTTP Archive keeps them. truth.json: what the generator planted, for the tests.
Sizes: 30 publisher domains (section 3.4), of which 24 block at some point (section 5.4.3); two unblock later
(section 1 says some publishers unblocked in 2024). The planted effect is a value of ours, not the paper's.
Domain names are invented. Bot names below are written only to make robots.txt bodies; the code under test
reads its list from the paper.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

START, END = "2019-01-01", "2026-02-28"


def robots_body(dom, rules):
    base = ("User-agent: *\nDisallow: /search\nDisallow: /api/\nAllow: /\n\n"
            "User-agent: Googlebot-News\nDisallow: /archive/\n\n")
    return base + rules + f"Sitemap: https://{dom}/sitemap.xml\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--effect", type=float, default=-0.10)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--blockers", type=int, default=24)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    days = pd.date_range(START, END, freq="D")
    weeks = days - pd.to_timedelta(days.dayofweek, unit="D")  # Monday of each day's week
    wk_ids, wk_idx = np.unique(weeks, return_inverse=True)
    crawls = pd.date_range(START, END, freq="MS")  # monthly crawls, labelled on the 1st
    doms = [f"news{k:02d}.example" for k in range(1, a.n + 1)]
    order = rng.permutation(a.n)
    blockers = set(order[: a.blockers])
    block_choices = crawls[(crawls >= "2023-08-01") & (crawls <= "2024-10-01")]
    unblock_ids = list(order[:2])  # two blockers unblock later
    early_mobile = order[2]  # its mobile copy shows the block one crawl before the desktop copy
    common = np.cumsum(rng.normal(0, 0.02, len(wk_ids)))  # shocks shared by all sites, by week
    dow = np.array([0.05, 0.06, 0.05, 0.04, 0.0, -0.1, -0.1])
    vis_rows, rob_rows, truth = [], [], {"effect": a.effect, "domains": {}, "zero_weeks": [], "short_weeks": []}
    outage_dom = None
    for k, dom in enumerate(doms):
        level = rng.normal(14.5, 0.8)
        ar = np.zeros(len(wk_ids))
        for w in range(1, len(wk_ids)):
            ar[w] = 0.7 * ar[w - 1] + rng.normal(0, 0.02)
        G = U = None
        eff_w = np.zeros(len(wk_ids))
        if k in blockers:
            bc = block_choices[rng.integers(0, len(block_choices))]
            bweek = bc - pd.Timedelta(days=bc.dayofweek)
            G = bweek
            gi = int(np.searchsorted(wk_ids, np.datetime64(bweek)))
            eff_w[gi:] = a.effect
            if k in unblock_ids:
                months_later = 1 if k == unblock_ids[0] else 5
                uc = bc + pd.DateOffset(months=months_later)
                U = uc - pd.Timedelta(days=uc.dayofweek)
                ui = int(np.searchsorted(wk_ids, np.datetime64(U)))
                eff_w[ui:] = 0.15  # traffic comes back above its old level after unblocking
            if outage_dom is None:  # a vendor outage: a whole week of zeros two weeks after blocking
                outage_dom = dom
                ow = wk_ids[gi + 2]
                truth["zero_weeks"].append([dom, str(pd.Timestamp(ow).date())])
        logv = level + common[wk_idx] + ar[wk_idx] + eff_w[wk_idx] + dow[days.dayofweek] + rng.normal(0, 0.05, len(days))
        tot = np.exp(logv)
        share = rng.uniform(0.25, 0.45)
        desk, mob = np.round(tot * share).astype(np.int64), np.round(tot * (1 - share)).astype(np.int64)
        desk, mob = desk.astype(object), mob.astype(object)
        if dom == outage_dom:
            z = np.asarray(weeks == pd.Timestamp(truth["zero_weeks"][0][1]))
            desk[z], mob[z] = 0, 0
        blank = rng.random(len(days)) < 0.002
        mob[blank] = ""
        bl_weeks = set(pd.Index(weeks[blank]).unique())
        truth["short_weeks"] += [[dom, str(pd.Timestamp(w).date())] for w in sorted(bl_weeks)]
        vis_rows.append(pd.DataFrame({"domain": dom, "date": days.strftime("%Y-%m-%d"), "desktop_visits": desk, "mobile_visits": mob}))
        for c in crawls:
            for client in ("desktop", "mobile"):
                blocked = G is not None and c >= bc and (U is None or c < uc)
                if k == early_mobile and client == "mobile" and G is not None and c == bc - pd.DateOffset(months=1):
                    blocked = True
                if blocked:
                    style = k % 3
                    rules = ("User-agent: GPTBot\nDisallow: /\n\n" if style == 0 else
                             "User-agent: CCBot\nUser-agent: ClaudeBot\nUser-agent: Google-Extended\nDisallow: /\n\n" if style == 1 else
                             "User-agent: anthropic-ai  # added\nDisallow: /news/\n\n")
                elif k % 5 == 4:  # decoys that are not an explicit Disallow of a listed agent
                    rules = "User-agent: CCBot\nDisallow: /\n\nUser-agent: GPTBot\nAllow: /\nDisallow:\n\n"
                else:
                    rules = ""
                rob_rows.append({"domain": dom, "crawl_date": c.strftime("%Y-%m-%d"), "client": client,
                                 "robots_txt": robots_body(dom, rules)})
        truth["domains"][dom] = {"G": None if G is None else str(G.date()), "U": None if U is None else str(U.date())}
    pd.concat(vis_rows).to_csv(os.path.join(a.out, "visits.csv"), index=False)
    pd.DataFrame(rob_rows).to_csv(os.path.join(a.out, "robots.csv"), index=False)
    truth["early_mobile_domain"] = doms[early_mobile]
    with open(os.path.join(a.out, "truth.json"), "w") as f:
        json.dump(truth, f, indent=1)


if __name__ == "__main__":
    main()
