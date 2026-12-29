"""Staggered difference in differences of Callaway and Sant'Anna (2021), no covariates (section 5.2, equation 2).

ATT(g,t) = E[Y_t - Y_{g-1} | G = g] - E[Y_t - Y_{g-1} | control], control = G > t (not yet treated, never
treated included) or G = infinity. Pre-period cells (for the event-study figure only) compare t with t - 1.
Aggregation and inference follow footnote 20 and the notes of Figure 5 and Table 2; see settings.py.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

import settings as S


def to_matrix(panel):
    units = sorted(panel["domain"].unique())
    T = int(panel["t"].max()) + 1
    Y = np.full((len(units), T), np.nan)
    row = {u: k for k, u in enumerate(units)}
    Y[panel["domain"].map(row).to_numpy(), panel["t"].to_numpy().astype(int)] = panel["y"].to_numpy()
    g = panel.groupby("domain")["g"].first().reindex(units).to_numpy(dtype=float)
    return units, Y, g


def att_cells(Y, g, control=None, pre=None, post_last=None):
    """All cells (g, t) with e = t - g in [-pre, post_last]. Returns a list of dicts and the n x K matrix of
    influence-function columns (one column per cell, one row per unit)."""
    control = S.CONTROL_GROUP if control is None else control
    pre = S.PRE_WEEKS if pre is None else pre
    post_last = S.POST_LAST if post_last is None else post_last
    n, T = Y.shape
    cohorts = sorted(set(g[np.isfinite(g)].astype(int)))
    cells, cols = [], []
    for c in cohorts:
        in_c = g == c
        for e in range(-pre, post_last + 1):
            t = c + e
            b = c - 1 if e >= 0 else t - 1  # base week: g - 1 after blocking, t - 1 before
            if t < 0 or b < 0 or t >= T or t == b:
                continue
            if control == "notyettreated":
                ctrl = g > max(t, b)
            elif control == "nevertreated":
                ctrl = ~np.isfinite(g)
            else:
                raise SystemExit(f"unknown CONTROL_GROUP {control}")
            ok = np.isfinite(Y[:, t]) & np.isfinite(Y[:, b])
            tr, co = in_c & ok, ctrl & ok
            if tr.sum() == 0 or co.sum() == 0:
                continue
            dy = Y[:, t] - Y[:, b]
            mt, mc = dy[tr].mean(), dy[co].mean()
            inf = np.zeros(n)
            inf[tr] = n / tr.sum() * (dy[tr] - mt)
            inf[co] -= n / co.sum() * (dy[co] - mc)
            cells.append({"g": c, "t": t, "e": e, "att": mt - mc, "n_cohort": int(in_c.sum()), "n_cell": int(tr.sum()),
                          "n_control": int(co.sum())})
            cols.append(inf)
    return cells, (np.column_stack(cols) if cols else np.zeros((n, 0)))


def _weighted_parts(IF, df, keep, g, key):
    """Influence of a cohort-weighted average of the cells in keep, as an n x (2 * len(keep)) matrix of parts
    (the cells' own influence times their weights, then the influence of the estimated weights times the ATTs).
    The weight term follows the usual form for this estimator (weights proportional to cohort shares)."""
    n = IF.shape[0]
    w_raw = df.loc[keep, key].to_numpy(float)
    w = w_raw / w_raw.sum()
    own = IF[:, keep] * w[None, :]
    if key != "n_cohort":
        return own, w
    pg = df.loc[keep, "n_cohort"].to_numpy(float) / n
    ind = np.column_stack([(g == c).astype(float) for c in df.loc[keep, "g"]])
    if1 = (ind - pg[None, :]) / pg.sum()
    if2 = (ind - pg[None, :]).sum(axis=1, keepdims=True) * (pg / pg.sum() ** 2)[None, :]
    wif = if1 - if2  # same scale as IF: the variance of a mean is the sum of squares over n squared
    att = df.loc[keep, "att"].to_numpy(float)
    return np.hstack([own, wif * att[None, :]]), w


def aggregate(cells, IF=None, g=None, aggregation=None, post_first=None, post_last=None, weights=None):
    """Return (overall ATT, n x m matrix of influence parts whose row sums are each publisher's influence,
    event-time table, dict e -> parts of theta_e)."""
    aggregation = S.AGGREGATION if aggregation is None else aggregation
    post_first = S.POST_FIRST if post_first is None else post_first
    post_last = S.POST_LAST if post_last is None else post_last
    weights = S.COHORT_WEIGHTS if weights is None else weights
    key = "n_cohort" if weights == "cohort_size" else "n_cell"
    df = pd.DataFrame(cells)
    if IF is None:
        IF, g = np.zeros((1, len(df))), np.array([np.nan])
    theta, parts = {}, {}
    for e, sub in df.groupby("e"):
        keep = sub.index.to_numpy()
        pe, w = _weighted_parts(IF, df, keep, g, key)
        theta[e], parts[e] = float(w @ df.loc[keep, "att"].to_numpy(float)), pe
    post = [e for e in range(post_first, post_last + 1) if e in theta]
    if not post:
        raise SystemExit("no post-blocking cells in the window")
    if aggregation == "dynamic":
        att = float(np.mean([theta[e] for e in post]))
        P = np.hstack([parts[e] / len(post) for e in post])
    elif aggregation == "simple":
        keep = df.index[df["e"].between(post_first, post_last)].to_numpy()
        P, w = _weighted_parts(IF, df, keep, g, key)
        att = float(w @ df.loc[keep, "att"].to_numpy(float))
    else:
        raise SystemExit(f"unknown AGGREGATION {aggregation}")
    es = pd.DataFrame({"e": list(theta), "theta": list(theta.values())}).sort_values("e")
    return att, P, es, parts


def multiplier_se(parts, draws, seed):
    """Mammen multiplier bootstrap, one weight per publisher (clustered by publisher): each publisher's
    influence is the sum of its parts over all cells before the weight is applied."""
    n = parts.shape[0]
    psi = parts.sum(axis=1)
    rng = np.random.default_rng(seed)
    k1, k2 = (1 - np.sqrt(5)) / 2, (1 + np.sqrt(5)) / 2
    p = (np.sqrt(5) + 1) / (2 * np.sqrt(5))
    V = np.where(rng.random((draws, n)) < p, k1, k2)
    boot = V @ psi / n
    q75, q25 = np.quantile(boot, [0.75, 0.25])
    return float((q75 - q25) / (norm.ppf(0.75) - norm.ppf(0.25)))


def analytic_se(parts):
    """Standard error from the influence function, clustered by publisher."""
    psi = parts.sum(axis=1)
    return float(np.sqrt((psi ** 2).sum()) / parts.shape[0])


def estimate(Y, g, **kw):
    cells, IF = att_cells(Y, g, kw.get("control"), kw.get("pre"), kw.get("post_last"))
    att, Pm, es, parts = aggregate(cells, IF, g, kw.get("aggregation"), kw.get("post_first"), kw.get("post_last"), kw.get("weights"))
    return att, Pm, es, parts, cells, IF


def resample_se(Y, g, draws, seed, **kw):
    """Publishers drawn with replacement, the whole estimator run again on each draw."""
    rng = np.random.default_rng(seed)
    n = Y.shape[0]
    vals = []
    for _ in range(draws):
        idx = rng.integers(0, n, n)
        try:
            vals.append(estimate(Y[idx], g[idx], **kw)[0])
        except SystemExit:
            continue
    return float(np.std(vals, ddof=1))


def run(panel, draws=None, seed=None, method=None, **kw):
    draws = S.BOOT_DRAWS if draws is None else draws
    seed = S.BOOT_SEED if seed is None else seed
    method = S.BOOTSTRAP if method is None else method
    units, Y, g = to_matrix(panel)
    att, Pm, es, parts, cells, IF = estimate(Y, g, **kw)
    if method == "multiplier":
        se = multiplier_se(Pm, draws, seed)
    elif method == "resample":
        se = resample_se(Y, g, draws, seed, **kw)
    else:
        raise SystemExit(f"unknown BOOTSTRAP {method}")
    es = es.copy()
    es["se"] = [multiplier_se(parts[e], draws, seed) for e in es["e"]]
    return {"att": att, "se": se, "lo": att - 1.96 * se, "hi": att + 1.96 * se, "event": es,
            "cells": pd.DataFrame(cells), "n_units": len(units),
            "n_treated": int(np.isfinite(g).sum()), "n_never": int((~np.isfinite(g)).sum())}
