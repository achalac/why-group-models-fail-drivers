"""
STEP 03: Per-driver reliability tables and figures (seconds)
Per-driver reliability view of every model x variant in RESULTS_GAP/gap_*.csv.

For each model and variant it reports:
  - mean / median MCC and F1
  - % of drivers reaching usable performance (MCC >= 0.5, MCC >= 0.7)
  - % of drivers with degenerate (single-class) predictions
  - worst-10% driver MCC (mean of the bottom 5 drivers)
  - share of the G0 -> P gap closed by each label-free variant
  - Wilcoxon signed-rank tests vs G0 (paired by driver)
Plus an ECDF figure of per-driver MCC for each model.

Run:  python 03_reliability.py   (after step 01)
Outputs: <project_root>/RESULTS_GAP/reliability/

Author  : Achala Aponso, Edith Cowan University, Joondalup, Australia
          ORCID 0000-0002-7256-365X
Paper   : A. Aponso, C. Speelman and M. N. Johnstone, "Why Group Models Fail
          Individual Drivers: Non-Ergodic Physiological Responses to Cognitive
          Load and the Limits of Label-Free Adaptation," IEEE Transactions on
          Human-Machine Systems (submitted, 2026).
Code    : https://github.com/achalac/why-group-models-fail-drivers
Licence : MIT
"""

import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import gap_lib as gc_

OUT = os.path.join(gc_.RESULTS_DIR, "reliability")
ORDER = ["G0", "G1", "G2", "G3_noadapt", "G3_adabn", "P"]


def main():
    os.makedirs(OUT, exist_ok=True)
    files = [f for f in glob.glob(os.path.join(gc_.RESULTS_DIR, "gap_*.csv"))
             if not f.endswith("_summary.csv")]
    if not files:
        print("No gap_*.csv files found. Run step 01 first.")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    rows, tests = [], []
    for model, mdf in df.groupby("model"):
        piv = mdf.pivot_table(index="participant", columns="variant", values="mcc")
        g0 = piv["G0"].mean() if "G0" in piv else np.nan
        p = piv["P"].mean() if "P" in piv else np.nan
        for v in [c for c in ORDER if c in piv.columns]:
            vdf = mdf[mdf["variant"] == v]
            mcc = vdf["mcc"].to_numpy()
            rows.append({
                "model": model, "variant": v, "n_drivers": len(vdf),
                "MCC_mean": mcc.mean(), "MCC_median": np.median(mcc),
                "F1_mean": vdf["f1"].mean(),
                "pct_MCC_ge_0.5": 100 * np.mean(mcc >= 0.5),
                "pct_MCC_ge_0.7": 100 * np.mean(mcc >= 0.7),
                "pct_degenerate": 100 * vdf["degenerate"].mean(),
                "worst10pct_MCC": np.sort(mcc)[: max(1, len(mcc) // 10)].mean(),
                "pct_gap_closed": (100 * (mcc.mean() - g0) / (p - g0)
                                   if np.isfinite(g0) and np.isfinite(p) and p != g0 else np.nan),
            })
            if v != "G0" and "G0" in piv:
                pair = piv[["G0", v]].dropna()
                if len(pair) > 5 and not np.allclose(pair["G0"], pair[v]):
                    w = stats.wilcoxon(pair[v], pair["G0"])
                    diff = pair[v] - pair["G0"]
                    r_rb = (np.sum(diff > 0) - np.sum(diff < 0)) / len(diff)
                    tests.append({"model": model, "comparison": f"{v} vs G0", "n": len(pair),
                                  "median_diff_MCC": diff.median(), "W": w.statistic,
                                  "p": w.pvalue, "sign_effect_r": r_rb})

        fig, ax = plt.subplots(figsize=(6, 4))
        for v in [c for c in ORDER if c in piv.columns]:
            x = np.sort(piv[v].dropna().to_numpy())
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=v)
        ax.set_xlabel("Per-driver MCC")
        ax.set_ylabel("Cumulative share of drivers")
        ax.set_title(f"{model.upper()}: per-driver MCC by variant")
        ax.axvline(0.5, color="grey", ls=":", lw=0.8)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"ecdf_mcc_{model}.png"), dpi=300)
        plt.close(fig)

    summary = pd.DataFrame(rows)
    tests_df = pd.DataFrame(tests)
    xlsx = os.path.join(OUT, "per_driver_reliability.xlsx")
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        summary.round(4).to_excel(w, sheet_name="Reliability", index=False)
        tests_df.round(6).to_excel(w, sheet_name="Wilcoxon_vs_G0", index=False)
    print(summary.round(3).to_string(index=False))
    print(f"\nSaved: {xlsx}")
    print("Step 03 done. Next: python 04_paper_tables.py")


if __name__ == "__main__":
    main()
