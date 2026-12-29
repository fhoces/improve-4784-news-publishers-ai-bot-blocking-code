# Diagnostic run once after the first runs on made-up files (see the dated lines of log/frozen.txt). It was written
# for the first version of csdid.py, before the term of the cohort weights was added, and does not run with the current one.
import sys, os, numpy as np, pandas as pd, tempfile, subprocess
sys.path.insert(0, os.path.abspath("code"))
import csdid, robots, agents, panel as P
from scipy.stats import norm
paper = sys.argv[1]  # the paper PDF
al = agents.read_agents(paper)
def pan_of(folder):
    gw = robots.blocking_weeks(pd.read_csv(f"{folder}/robots.csv", dtype=str, keep_default_na=False), al)
    return P.build_panel(pd.read_csv(f"{folder}/visits.csv"), gw, log=lambda s: None)
pan = pan_of("fake")
u, Y, g = csdid.to_matrix(pan)
att, a, es, A, cells, IF = csdid.estimate(Y, g)
n = IF.shape[0]
rng = np.random.default_rng(1)
k1, k2 = (1 - 5**.5)/2, (1 + 5**.5)/2; p = (5**.5 + 1)/(2*5**.5)
V = np.where(rng.random((4000, n, IF.shape[1])) < p, k1, k2)
wrong = (V * IF[None] * a[None, None]).sum((1, 2)) / n
q = np.quantile(wrong, [.75, .25]); print("wrong (per cell) se", (q[0]-q[1])/(norm.ppf(.75)-norm.ppf(.25)))
print("analytic clustered se", np.sqrt(((IF @ a)**2).sum())/n)
atts = []
for s in range(100, 130):
    d = tempfile.mkdtemp(dir="log/diag")
    subprocess.run([sys.executable, "-I", "code/make_fake.py", d, "--seed", str(s)], check=True)
    atts.append(csdid.run(pan_of(d), draws=10)["att"])
    subprocess.run(["rm", "-r", d])
print("sd of ATT across 30 generator seeds", np.std(atts, ddof=1), "mean", np.mean(atts))
