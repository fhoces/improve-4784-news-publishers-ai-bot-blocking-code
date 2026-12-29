"""Every open choice of the build, one switch each, with its place in the paper.

Paper: Zhao and Berman, "Strategic Response of News Publishers to Generative AI", arXiv 2512.24968 v4.
The first option named in each comment is the frozen one (see log/frozen.txt). Diagnostics may override
switches through run_all.py --set NAME=VALUE; the main result always uses the values below.
"""

# 1. How robots.txt snapshot dates become the blocking week G_i (sections 5.1, 5.2: not stated).
#    "first_block": week of the first snapshot that blocks; "midpoint": week of the day halfway between the
#    last clean snapshot and the first blocking one; "after_last_clean": week after the last clean snapshot.
SNAPSHOT_TO_WEEK = "first_block"

# 2. First day of the week (not stated). 0 = Monday, 6 = Sunday.
WEEK_START = 0

# 3. Estimation panel (section 3.1 gives the data range, 1 Jan 2019 to 28 Feb 2026; the first week of the
#    estimation panel is not stated). None = all full weeks of the visits file.
PANEL_START = None
PANEL_END = None

# 4. Control group (section 5.2: never-blocking publishers together with not-yet-treated ones).
#    "notyettreated" (includes never-treated) or "nevertreated".
CONTROL_GROUP = "notyettreated"

# 5. Event window (Figure 5 note: 12 weeks before, 6 after). The main number averages theta_e over
#    e = POST_FIRST .. POST_LAST. Section 5.3 says "within 6 weeks"; e = 0..5 is a diagnostic.
PRE_WEEKS = 12
POST_FIRST = 0
POST_LAST = 6

# 6. Aggregation of ATT(g,t) into the single number of Table 2 (footnote 20 gives event-time weights).
#    "dynamic": mean of theta_e over the post window; "simple": all post cells in the window weighted by cohort size.
AGGREGATION = "dynamic"

# 6b. Weights of cohorts inside theta_e (footnote 20: in proportion to the cohort's part of the treated
#     publishers seen at that event week). "cohort_size": units in the cohort; "cell_count": units of the cohort observed in the cell.
COHORT_WEIGHTS = "cohort_size"

# 7. Unblocking (section 5.2: "we drop observations after the first unblocking week").
#    "after": keep the unblocking week, drop later weeks; "from": drop the unblocking week too.
UNBLOCK_DROP = "after"

# 8. Weekly sums (not stated): a week needs this many non-missing days; a week summing to 0 is dropped
#    because the outcome is the log of weekly visits (section 5.2).
MIN_DAYS_PER_WEEK = 7
DROP_ZERO_WEEKS = True

# 9. HTTP Archive crawls as a desktop and as a mobile client; the paper does not say which robots.txt it read.
#    "desktop", "mobile" or "either" (a crawl date blocks if any client's copy blocks).
SNAPSHOT_CLIENT = "desktop"

# 10. What counts as an explicit Disallow for a listed agent (section 5.1).
#     "nonempty": any Disallow line with a non-empty path; "root": only "Disallow: /".
DISALLOW_SCOPE = "nonempty"

# 11. Inference (Table 2 note: 50 bootstrap replications; software not named).
#     "multiplier": Mammen weights per publisher on the influence function; "resample": publishers drawn with replacement.
BOOTSTRAP = "multiplier"
BOOT_DRAWS = 50
BOOT_SEED = 20261229

# 12. Column names of the vendor files (the real names are unknown to us; section 3.1 describes daily
#     domain-level worldwide visits, desktop and mobile).
VISITS_COLUMNS = {"domain": "domain", "date": "date", "parts": ["desktop_visits", "mobile_visits"]}
ROBOTS_COLUMNS = {"domain": "domain", "date": "crawl_date", "client": "client", "body": "robots_txt"}
