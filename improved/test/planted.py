"""Plant each error in a copy of code/ and check that test_all.py fails on it.

python3 test/planted.py --paper PDF [--write out/planted.txt]
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "code")
PLANTS = [
    ("P1a event week one week late", "robots.py", "G = week_of(pd.Series([first_block]))[0]",
     "G = week_of(pd.Series([first_block]))[0] + pd.Timedelta(days=7)"),
    ("P1b base week g instead of g - 1", "csdid.py", "b = c - 1 if e >= 0 else t - 1", "b = c if e >= 0 else t - 1"),
    ("P1c weeks start on Sunday", "settings.py", "WEEK_START = 0", "WEEK_START = 6"),
    ("P2a never-treated controls only", "settings.py", 'CONTROL_GROUP = "notyettreated"', 'CONTROL_GROUP = "nevertreated"'),
    ("P2b not-yet-treated branch uses never-treated", "csdid.py", "ctrl = g > max(t, b)", "ctrl = ~np.isfinite(g)"),
    ("P2c treated cohorts counted among controls", "csdid.py", "ctrl = g > max(t, b)", "ctrl = g != c"),
    ("P3a zero weeks kept as log(1)", "panel.py", 'wk["y"] = np.log(wk["visits"])', 'wk["y"] = np.log(wk["visits"].clip(lower=1))',
     ("settings.py", "DROP_ZERO_WEEKS = True", "DROP_ZERO_WEEKS = False")),
    ("P3b log1p with zero weeks kept", "panel.py", 'wk["y"] = np.log(wk["visits"])', 'wk["y"] = np.log1p(wk["visits"])',
     ("settings.py", "DROP_ZERO_WEEKS = True", "DROP_ZERO_WEEKS = False")),
    ("P4 bootstrap weights per cell, not per publisher", "csdid.py",
     "V = np.where(rng.random((draws, n)) < p, k1, k2)\n    boot = V @ psi / n",
     "V = np.where(rng.random((draws,) + parts.shape) < p, k1, k2)\n    boot = (V * parts[None]).sum(axis=(1, 2)) / n"),
    ("P5a window e = 0..5", "settings.py", "POST_LAST = 6", "POST_LAST = 5"),
    ("P5b window e = 1..6", "settings.py", "POST_FIRST = 0", "POST_FIRST = 1"),
    ("P5c off-by-one in the window loop", "csdid.py", "post = [e for e in range(post_first, post_last + 1) if e in theta]",
     "post = [e for e in range(post_first, post_last) if e in theta]"),
    ("P6a weeks after unblocking kept", "panel.py", "    p = p[~cut]\n", "    p = p\n"),
    ("P6b unblocking week dropped too", "settings.py", 'UNBLOCK_DROP = "after"', 'UNBLOCK_DROP = "from"'),
    ("P7 wildcard user agent counted as a block", "robots.py", "if not agents & wanted:", "if not agents & (wanted | {'*'}):"),
    # added at the second check: each of these passed the 14 tests of the build
    ("P8a equal cohort weights in theta_e", "csdid.py", "w_raw = df.loc[keep, key].to_numpy(float)", "w_raw = np.ones(len(keep))"),
    ("P8b simple aggregation in place of the dynamic one", "settings.py", 'AGGREGATION = "dynamic"', 'AGGREGATION = "simple"'),
    ("P8c influence term of the cohort weights left out", "csdid.py", '    if key != "n_cohort":\n        return own, w',
     "    if True:\n        return own, w"),
    ("P8d domain blocking in its first snapshot kept", "panel.py", 'always = (p["G"].notna() & (p["G"] <= start)) | first',
     'always = (p["G"].notna() & (p["G"] <= start))'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    ap.add_argument("--write")
    a = ap.parse_args()
    lines, all_caught = [], True
    for plant in PLANTS:
        name, edits = plant[0], [plant[1:4]] + list(plant[4:])
        tmp = tempfile.mkdtemp(prefix="plant-", dir=os.path.join(HERE, ".."))
        code = os.path.join(tmp, "code")
        shutil.copytree(CODE, code, ignore=shutil.ignore_patterns("__pycache__"))
        for f, old, new in edits:
            p = os.path.join(code, f)
            s = open(p).read()
            if s.count(old) != 1:
                raise SystemExit(f"{name}: text to replace found {s.count(old)} times in {f}")
            open(p, "w").write(s.replace(old, new))
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "test_all.py"), "--code", code, "--paper", a.paper],
                           capture_output=True, text=True)
        failed = [l.split(":")[0].replace("FAIL  ", "") for l in r.stdout.splitlines() if l.startswith("FAIL")]
        caught = r.returncode != 0 and failed
        all_caught &= bool(caught)
        lines.append(f"{'CAUGHT' if caught else 'MISSED'}  {name}: failing tests {failed}")
        shutil.rmtree(tmp)
    print("\n".join(lines))
    if a.write:
        open(a.write, "w").write("\n".join(lines) + "\n")
    sys.exit(0 if all_caught else 1)


if __name__ == "__main__":
    main()
