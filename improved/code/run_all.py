"""One command, from the input files to the number of Table 2, column 1.

python3 code/run_all.py <inputs folder> [--paper PDF] [--out folder] [--set NAME=VALUE ...]

<inputs folder> holds visits.csv (daily visits by domain) and robots.csv (robots.txt snapshots). The paper's PDF
(arXiv 2512.24968 v4) gives the list of GenAI user agents (Table WA.5); default <inputs folder>/paper.pdf.
--set changes a switch of settings.py for a diagnostic run (the main result uses the frozen values).
"""
import argparse
import ast
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import settings as S
import agents
import robots
import panel as P
import csdid


def apply_sets(pairs):
    for pair in pairs or []:
        name, val = pair.split("=", 1)
        if not hasattr(S, name):
            raise SystemExit(f"unknown switch {name}")
        try:
            val = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            pass
        setattr(S, name, val)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--paper")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out"))
    ap.add_argument("--set", nargs="*")
    args = ap.parse_args(argv)
    apply_sets(args.set)
    paper = args.paper or os.path.join(args.inputs, "paper.pdf")
    need = {"visits": os.path.join(args.inputs, "visits.csv"), "robots": os.path.join(args.inputs, "robots.csv"), "paper": paper}
    for k, f in need.items():
        if not os.path.exists(f):
            raise SystemExit(f"missing input ({k}): {f}")
    os.makedirs(args.out, exist_ok=True)
    lines = []
    log = lambda s: (print(s), lines.append(s))

    agent_list = agents.read_agents(paper)
    log(f"GenAI user agents read from Table WA.5: {len(agent_list)}")
    snaps = pd.read_csv(need["robots"], dtype=str, keep_default_na=False)
    gw = robots.blocking_weeks(snaps, agent_list)
    gw.to_csv(os.path.join(args.out, "blocking_weeks.tsv"), sep="\t", index=False, date_format="%Y-%m-%d")
    log(f"domains: {len(gw)}, ever blocking: {int(gw['G'].notna().sum())}, unblocking later: {int(gw['U'].notna().sum())}")
    daily = pd.read_csv(need["visits"])
    pan = P.build_panel(daily, gw, log=log)
    log(f"panel rows: {len(pan)}, weeks {pan['week'].min().date()} to {pan['week'].max().date()}")
    res = csdid.run(pan)
    log(f"treated publishers: {res['n_treated']}, never treated: {res['n_never']}")
    log(f"ATT (log weekly visits, e = {S.POST_FIRST}..{S.POST_LAST}, {S.AGGREGATION}, {S.CONTROL_GROUP}): "
        f"{res['att']:.4f}  se {res['se']:.4f}  95% [{res['lo']:.4f}, {res['hi']:.4f}]  ({S.BOOTSTRAP}, {S.BOOT_DRAWS} draws)")
    res["event"].to_csv(os.path.join(args.out, "event_study.tsv"), sep="\t", index=False, float_format="%.5f")
    with open(os.path.join(args.out, "result.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return res


if __name__ == "__main__":
    main()
