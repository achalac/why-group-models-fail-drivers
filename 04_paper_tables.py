"""
STEP 04: Tables and statistics reported in the paper (seconds)
Uses RESULTS_GAP/gap_nb.csv, gap_slp.csv and gap_mlp.csv from step 01.
Drivers 1 and 43 are excluded (fewer than 30 windows in one condition), N = 48.

Reports:
  - dataset size after exclusions: windows per driver (mean, SD) and in total
for NB, SLP and MLP under G0, G1, G2 and P:
  - mean +/- SD and median of MCC, F1 and balanced accuracy        (Table I)
  - % drivers with MCC >= 0.5, % with MCC < 0, mean MCC of worst 10%,
    % drivers with single-class (degenerate) predictions
  - share of the personalisation gap recovered by G1 and G2,
    (MCC_v - MCC_G0) / (MCC_P - MCC_G0), with 95% bootstrap CIs
    (5000 resamples of drivers)                                       (Table II)
  - two-sided Wilcoxon signed-rank tests of G1, G2 and P vs G0, Holm
    correction across the 9 comparisons, matched-pairs rank-biserial r

Run:  python 04_paper_tables.py
Outputs: RESULTS_GAP/paper_tables/

Author  : Achala Aponso, Edith Cowan University, Joondalup, Australia
          ORCID 0000-0002-7256-365X
Paper   : A. Aponso, C. Speelman and M. N. Johnstone, "Why Group Models Fail
          Individual Drivers: Non-Ergodic Physiological Responses to Cognitive
          Load and the Limits of Label-Free Adaptation," IEEE Transactions on
          Human-Machine Systems (submitted, 2026).
Code    : https://github.com/achalac/why-group-models-fail-drivers
Licence : MIT
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import gap_lib as L

MODELS = ["nb", "slp", "mlp"]
VARIANTS = ["G0", "G1", "G2", "P"]
METRICS = ["mcc", "f1", "balanced_accuracy"]
EXCLUDE = {1, 43}
N_BOOT = 5000
OUT = os.path.join(L.RESULTS_DIR, "paper_tables")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(L.SEED)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def rank_biserial(diff):
    """Matched-pairs rank-biserial correlation (Kerby, 2014); zero differences dropped."""
    d = np.asarray(diff, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def gap_share(w, v):
    g0, p, x = w["G0"].mean(), w["P"].mean(), w[v].mean()
    return (x - g0) / (p - g0)


summary, reliab, gaps, tests = [], [], [], []
dataset = {}
for model in MODELS:
    path = os.path.join(L.RESULTS_DIR, f"gap_{model}.csv")
    if not os.path.exists(path):
        print(f"Missing {path}: run 01_gap_nb_slp_mlp.py first")
        continue
    d = pd.read_csv(path)
    d = d[~d.participant.isin(EXCLUDE) & d.variant.isin(VARIANTS)]

    for metric in METRICS:
        for v in VARIANTS:
            x = d.loc[d.variant == v, metric]
            summary.append(dict(model=model, metric=metric, variant=v, n=len(x),
                                mean=x.mean(), sd=x.std(ddof=1), median=x.median()))

    if not dataset:
        # in G0 each driver's full recording is the test set, so n_test = all windows
        nwin = d.loc[d.variant == "G0", "n_test"]
        dataset = dict(n_drivers=len(nwin), windows_mean=nwin.mean(),
                       windows_sd=nwin.std(ddof=1), windows_total=int(nwin.sum()))

    w = d.pivot_table(index="participant", columns="variant", values="mcc").dropna()
    for v in VARIANTS:
        x = np.sort(w[v].values)
        k = max(1, int(round(0.10 * len(x))))
        reliab.append(dict(model=model, variant=v, n=len(x),
                           pct_mcc_ge_0_5=100 * np.mean(x >= 0.5),
                           pct_mcc_lt_0=100 * np.mean(x < 0),
                           worst10_mean_mcc=x[:k].mean(),
                           pct_degenerate=100 * d.loc[d.variant == v, "degenerate"].mean()))

    for v in ["G1", "G2"]:
        boot = []
        idx = np.arange(len(w))
        for _ in range(N_BOOT):
            b = w.iloc[rng.choice(idx, len(idx), replace=True)]
            boot.append(gap_share(b, v))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        gaps.append(dict(model=model, variant=v, gap_recovered=gap_share(w, v),
                         ci_low=lo, ci_high=hi))

    for v in ["G1", "G2", "P"]:
        diff = w[v] - w["G0"]
        res = stats.wilcoxon(w[v], w["G0"], alternative="two-sided")
        tests.append(dict(model=model, variant=v, n=len(diff), W=res.statistic, p=res.pvalue,
                          median_diff=diff.median(), rank_biserial=rank_biserial(diff)))

tests = pd.DataFrame(tests)
if len(tests):
    tests["p_holm"] = holm(tests["p"])

pd.DataFrame([dataset]).to_csv(os.path.join(OUT, "dataset_summary.csv"), index=False)
pd.DataFrame(summary).to_csv(os.path.join(OUT, "table_performance_summary.csv"), index=False)
pd.DataFrame(reliab).to_csv(os.path.join(OUT, "table_reliability.csv"), index=False)
pd.DataFrame(gaps).to_csv(os.path.join(OUT, "table_gap_recovered.csv"), index=False)
tests.to_csv(os.path.join(OUT, "table_wilcoxon_tests.csv"), index=False)

pd.set_option("display.width", 140)
print(pd.DataFrame([dataset]).round(1).to_string(index=False))
print(pd.DataFrame(reliab).round(3).to_string(index=False))
print(pd.DataFrame(gaps).round(3).to_string(index=False))
print(tests.round(4).to_string(index=False))
print(f"\nStep 04 done. Tables saved in {OUT}\nNext: python 05_figures.py")
