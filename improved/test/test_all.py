"""Tests of our code. Printed values of the paper appear here only (never in code/ or the generator).

python3 test/test_all.py [--code DIR] [--fake DIR] [--paper PDF] [--write out/checks.txt]
Exit status 1 if any test fails. Planted-error runs point --code at a changed copy of code/.
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--code", default=os.path.join(HERE, "..", "code"))
ap.add_argument("--fake", default=os.path.join(HERE, "..", "fake"))
ap.add_argument("--paper", required=True)
ap.add_argument("--write")
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.code))
S = importlib.import_module("settings")
agents = importlib.import_module("agents")
robots = importlib.import_module("robots")
P = importlib.import_module("panel")
csdid = importlib.import_module("csdid")

results = []


def check(name, ok, detail):
    results.append((name, bool(ok), detail))


def guard(name, fn):
    try:
        fn()
    except BaseException as e:  # a crash is a failure
        check(name, False, f"error: {type(e).__name__}: {e}")


# T1. Agent list read from Table WA.5 (19 rows in the printed table).
def t1():
    a = agents.read_agents(args.paper)
    want = {"claude-searchbot", "cohere-training-data-crawler", "applebot-extended", "meta-externalagent", "gptbot", "bytespider"}
    check("T1 agents read from Table WA.5", len(a) == 19 and want <= set(a) and len(set(a)) == 19, f"{len(a)} agents (printed table: 19)")


# T2. robots.txt rules on hand-made bodies.
def t2():
    L = ["gptbot", "claudebot", "google-extended"]
    cases = [("User-agent: GPTBot\nDisallow: /\n", True),
             ("User-agent: *\nDisallow: /\n", False),
             ("User-agent: CCBot\nUser-agent: ClaudeBot\nDisallow: /\n", True),
             ("User-agent: GPTBot\nAllow: /\nDisallow:\n", False),
             ("User-agent: gptbot # x\nDisallow: /news/\n", True),
             ("User-agent: CCBot\nDisallow: /\n\nUser-agent: Googlebot\nDisallow: /x\n", False),
             ("User-agent: Google-Extended\nAllow: /a\nUser-agent: GPTBot\nDisallow: /b\n", True)]
    got = [robots.blocks(b, L, scope="nonempty") for b, _ in cases]
    check("T2 robots.txt parsing, 7 hand cases", got == [w for _, w in cases], f"got {got}")


fake_truth = json.load(open(os.path.join(args.fake, "truth.json")))


def build():
    snaps = pd.read_csv(os.path.join(args.fake, "robots.csv"), dtype=str, keep_default_na=False)
    gw = robots.blocking_weeks(snaps, agents.read_agents(args.paper))
    daily = pd.read_csv(os.path.join(args.fake, "visits.csv"))
    return gw, P.build_panel(daily, gw, log=lambda s: None)


state = {}


# T3. Blocking and unblocking weeks against the generator's truth (frozen mapping: week of the first blocking snapshot).
def t3():
    gw, pan = build()
    state["gw"], state["pan"] = gw, pan
    bad = []
    for dom, tr in fake_truth["domains"].items():
        row = gw[gw["domain"] == dom].iloc[0]
        g = None if pd.isna(row["G"]) else str(pd.Timestamp(row["G"]).date())
        u = None if pd.isna(row["U"]) else str(pd.Timestamp(row["U"]).date())
        if g != tr["G"] or u != tr["U"]:
            bad.append((dom, g, tr["G"], u, tr["U"]))
    check("T3 blocking weeks equal the planted ones (30 domains)", not bad, f"{len(bad)} differ {bad[:3]}")


# T4. Weekly panel: zero weeks and short weeks out, logs finite.
def t4():
    pan = state["pan"]
    zw = fake_truth["zero_weeks"]
    present = [z for z in zw if ((pan["domain"] == z[0]) & (pan["week"] == pd.Timestamp(z[1]))).any()]
    finite = np.isfinite(pan["y"]).all() and (pan["visits"] > 0).all()
    check("T4a zero-visit weeks left out, all logs finite", finite and not present and len(zw) == 1, f"zero weeks in panel: {present}")
    weeks = pd.date_range("2019-01-07", "2026-02-16", freq="7D")  # full Monday weeks of 1 Jan 2019 to 28 Feb 2026
    drop = {tuple(x) for x in fake_truth["short_weeks"]} | {tuple(x) for x in zw}
    want = set()
    for dom, tr in fake_truth["domains"].items():
        for w in weeks:
            key = (dom, str(w.date()))
            if key in drop or (tr["U"] and w > pd.Timestamp(tr["U"])):
                continue
            want.add(key)
    have = {(d, str(pd.Timestamp(w).date())) for d, w in zip(pan["domain"], pan["week"])}
    check("T4b panel rows = full weeks - short - zero - after unblocking (exact set)", have == want,
          f"{len(have)} rows, expected {len(want)}, {len(have ^ want)} differ")


# T5. Hand-computed toy: two cohorts, two never-treated units (numbers worked by hand in the comment).
def t5():
    Y = np.array([[1.0, 1.0, 1.5, 1.6], [2.0, 2.2, 2.6, 2.0], [3.0, 3.1, 3.1, 3.3], [0.0, 0.1, 0.3, 0.2]])
    g = np.array([2, 3, np.inf, np.inf])
    # not yet treated: ATT(2,2) = 0.5 - mean(0.4, 0.0, 0.2) = 0.3; ATT(2,3) = 0.6 - 0.15 = 0.45; ATT(3,3) = -0.6 - 0.05 = -0.65
    # theta_0 = (0.3 - 0.65) / 2 = -0.175; theta_1 = 0.45; mean over e = 0..1 = 0.1375. Never treated only: 0.1625.
    nyt = csdid.estimate(Y, g, control="notyettreated", pre=0, post_first=0, post_last=1, aggregation="dynamic", weights="cohort_size")[0]
    nev = csdid.estimate(Y, g, control="nevertreated", pre=0, post_first=0, post_last=1, aggregation="dynamic", weights="cohort_size")[0]
    check("T5a toy, not-yet-treated controls", abs(nyt - 0.1375) < 1e-9, f"{nyt:.6f} vs 0.137500 by hand")
    check("T5b toy, never-treated controls", abs(nev - 0.1625) < 1e-9, f"{nev:.6f} vs 0.162500 by hand")
    check("T5c frozen control group is not-yet-treated (section 5.2)", S.CONTROL_GROUP == "notyettreated", S.CONTROL_GROUP)


# T6. Window: theta_e = e gives 3.0 only for e = 0..6.
def t6():
    cells = [{"g": 10, "t": 10 + e, "e": e, "att": float(e), "n_cohort": 1, "n_cell": 1} for e in range(-3, 10)]
    val = csdid.aggregate(cells)[0]  # weights do not matter: one cell per e
    check("T6 post window e = 0..6 (theta_e = e gives 3.0)", abs(val - 3.0) < 1e-12, f"{val}")


# T7. Recovery of the planted effect on the made-up panel; T8 clustering; T9 unblocking.
def t7():
    res = csdid.run(state["pan"])
    state["res"] = res
    eff = fake_truth["effect"]
    check("T7 planted effect recovered within 0.02", abs(res["att"] - eff) < 0.02, f"{res['att']:.4f} vs planted {eff}")
    pre = res["event"][res["event"]["e"] < 0]
    check("T7b pre-blocking event coefficients near 0 (max abs < 0.03)", pre["theta"].abs().max() < 0.03, f"max {pre['theta'].abs().max():.4f}")


def t8():
    units, Y, g = csdid.to_matrix(state["pan"])
    att, Pm, es, parts, cells, IF = csdid.estimate(Y, g)
    m = csdid.multiplier_se(Pm, 4000, 1)
    an = csdid.analytic_se(Pm)
    r = csdid.resample_se(Y, g, 200, 2)
    check("T8a multiplier se (one weight per publisher) vs influence-function se clustered by publisher", abs(m / an - 1) < 0.10, f"{m:.4f} vs {an:.4f}")
    # band set after a diagnostic on made-up files (log/diag/se_diag.py; log/frozen.txt, dated lines); T11 is the exact check
    check("T8b multiplier se vs publisher-resampling se, ratio in 0.6 to 1.5", 0.6 < m / r < 1.5, f"{m:.4f} vs {r:.4f}")


def t9():
    pan = state["pan"]
    bad = []
    for dom, tr in fake_truth["domains"].items():
        if tr["U"]:
            after = (pan["domain"] == dom) & (pan["week"] > pd.Timestamp(tr["U"]))
            at = (pan["domain"] == dom) & (pan["week"] == pd.Timestamp(tr["U"]))
            if after.any() or (S.UNBLOCK_DROP == "after" and not at.any()):
                bad.append(dom)
    check("T9 weeks after the first unblocking week dropped, unblocking week kept", not bad, f"bad: {bad}")


# Added at the second check (29 December 2026): three planted errors passed the tests above, because the made-up
# effect is the same for every cohort and the toy of T5 has cohorts of one publisher each.
# T10. Toy with cohorts of different sizes and different effects, run with the frozen settings (no overrides), so a
# wrong aggregation (simple in place of dynamic) or wrong cohort weights (equal, in place of cohort size) fails.
# Units: two in cohort 2, one in cohort 3, two never treated; weeks 0 to 3; not-yet-treated controls.
# ATT(2,2) = mean(1.0, 0.6) - mean(0, 0, 0.2) = 0.8 - 1/15; ATT(2,3) = 0.9 - 0.05 = 0.85; ATT(3,3) = 0.3 - (-0.05) = 0.35.
# theta_0 = (2 * (0.8 - 1/15) + 0.35) / 3 = 0.6055556; theta_1 = 0.85; mean = 0.7277778.
# Equal cohort weights would give 0.6958333; the simple aggregation 0.7033333; never-treated controls 0.7166667.
TOY_Y = np.array([[0, 0, 1.0, 1.0], [0, 0, 0.6, 0.8], [0, 0, 0, 0.3], [0, 0, 0, 0], [0, 0, 0.2, 0.1]])
TOY_G = np.array([2, 2, 3, np.inf, np.inf])


def t10():
    val = csdid.estimate(TOY_Y, TOY_G)[0]
    want = (2 * (0.8 - 1 / 15) + 0.35) / 3 / 2 + 0.85 / 2
    check("T10 toy with unequal cohorts and effects, frozen settings", abs(val - want) < 1e-9, f"{val:.7f} vs {want:.7f} by hand")


# T11. The influence function (with the term for the estimated cohort weights) against an independent numerical
# derivative: the estimator rewritten with a weight per publisher, IF_i = n * d(estimate)/d(weight_i) at weights 1.
def _weighted_dynamic(Y, g, om, post=(0, 6)):
    cohorts = sorted(set(g[np.isfinite(g)].astype(int)))
    thetas = []
    for e in range(post[0], post[1] + 1):
        num = den = 0.0
        for c in cohorts:
            t, b = c + e, c - 1
            if t >= Y.shape[1] or b < 0:
                continue
            ok = np.isfinite(Y[:, t]) & np.isfinite(Y[:, b])
            tr, co = ok & (g == c), ok & (g > t)
            if not tr.any() or not co.any():
                continue
            dy = Y[:, t] - Y[:, b]
            att = (om[tr] * dy[tr]).sum() / om[tr].sum() - (om[co] * dy[co]).sum() / om[co].sum()
            pg = om[g == c].sum() / om.sum()
            num, den = num + pg * att, den + pg
        if den > 0:
            thetas.append(num / den)
    return float(np.mean(thetas))


def t11():
    n = TOY_Y.shape[0]
    att, Pm = csdid.estimate(TOY_Y, TOY_G)[:2]
    psi = Pm.sum(axis=1)
    h, num = 1e-6, []
    for i in range(n):
        up, dn = np.ones(n), np.ones(n)
        up[i] += h
        dn[i] -= h
        num.append(n * (_weighted_dynamic(TOY_Y, TOY_G, up) - _weighted_dynamic(TOY_Y, TOY_G, dn)) / (2 * h))
    num = np.array(num)
    same_point = abs(_weighted_dynamic(TOY_Y, TOY_G, np.ones(n)) - att) < 1e-9
    check("T11 influence function equals the numerical derivative (cohort-weight term included)",
          same_point and np.abs(psi - num).max() < 1e-5, f"max gap {np.abs(psi - num).max():.2e}")


# T12. A domain whose first robots.txt snapshot already blocks has no known blocking week: dropped (frozen step b).
def t12():
    c = S.ROBOTS_COLUMNS
    yes, no = "User-agent: GPTBot\nDisallow: /\n", "User-agent: *\nDisallow: /x\n"
    rows = []
    for d, bodies in (("a.example", [yes, yes, yes]), ("b.example", [no, yes, yes]), ("c.example", [no, no, no])):
        for date, body in zip(["2023-01-02", "2023-01-16", "2023-01-30"], bodies):
            rows.append({c["domain"]: d, c["date"]: date, c["client"]: "desktop", c["body"]: body})
    gw = robots.blocking_weeks(pd.DataFrame(rows), ["gptbot"])
    days = pd.date_range("2022-12-05", "2023-02-26", freq="D")
    vc = S.VISITS_COLUMNS
    daily = pd.concat([pd.DataFrame({vc["domain"]: d, vc["date"]: days.strftime("%Y-%m-%d"), vc["parts"][0]: 100, vc["parts"][1]: 200})
                       for d in ("a.example", "b.example", "c.example")])
    pan = P.build_panel(daily, gw, log=lambda s: None)
    kept = sorted(pan["domain"].unique())
    check("T12 domain blocking in its first snapshot dropped", kept == ["b.example", "c.example"], f"kept {kept}")


for name, fn in [("T1", t1), ("T2", t2), ("T3", t3), ("T4", t4), ("T5", t5), ("T6", t6), ("T7", t7), ("T8", t8), ("T9", t9), ("T10", t10), ("T11", t11), ("T12", t12)]:
    guard(name, fn)

lines = [f"{'PASS' if ok else 'FAIL'}  {name}: {d}" for name, ok, d in results]
print("\n".join(lines))
if args.write:
    with open(args.write, "w") as f:
        f.write("\n".join(lines) + "\n")
sys.exit(0 if all(ok for _, ok, _ in results) else 1)
