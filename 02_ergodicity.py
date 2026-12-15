"""
STEP 02: Direct ergodicity test (no training, about 5-10 minutes)
Direct (not inferred) test of non-ergodicity in the driver physiology data,
and a per-driver heterogeneity score that can be linked to group-model failure.

Uses the 5 s window means of the 16 signals (14 EEG + GSR + HR). No model training.

Analyses
  1. Variance decomposition (ICC): share of each signal's variance that lies
     BETWEEN drivers vs WITHIN drivers.
  2. Individual condition effects: rank-biserial r (Load vs Normal, bounded -1..1) for
     every driver and signal, compared with the group effect (sign flips, spread).
     Cohen's d is also saved for reference. Drivers with < 30 windows in a condition
     (P001 and P043) are excluded.
  3. Random-slope mixed models: does the Load effect vary significantly across
     drivers? (likelihood-ratio test, random intercept vs random intercept + slope,
     on 1-minute block means to limit autocorrelation).
  4. Within- vs between-person correlation structure (the formal ergodicity
     condition: equal structure within and between people).
  5. Per-driver scores:
       H_direction  1 - cosine similarity of the driver's effect profile with the group's
       H_magnitude  distance between the driver's effect profile and the group's
       E_structure  distance between the driver's own correlation matrix and the pooled one
     For each model with results in RESULTS_GAP/gap_<model>.csv (NB, SLP, MLP),
     these are correlated (Spearman, and partial Spearman controlling for
     response strength) with each driver's group-model MCC and with the gains
     from personalisation and from per-driver normalisation (Table IV).

Run:  python 02_ergodicity.py
Outputs: <project_root>/RESULTS_GAP/ergodicity/  (Excel + figures)

Author  : Achala Aponso, Edith Cowan University, Joondalup, Australia
          ORCID 0000-0002-7256-365X
Paper   : A. Aponso, C. Speelman and M. N. Johnstone, "Why Group Models Fail
          Individual Drivers: Non-Ergodic Physiological Responses to Cognitive
          Load and the Limits of Label-Free Adaptation," IEEE Transactions on
          Human-Machine Systems (submitted, 2026).
Code    : https://github.com/achalac/why-group-models-fail-drivers
Licence : MIT
"""

import argparse
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import gap_lib as gc_

OUT = os.path.join(gc_.RESULTS_DIR, "ergodicity")
MIN_WINDOWS = 30  # drivers with fewer windows in either condition are excluded
BLOCK = 12  # 12 x 5 s windows = 1-minute blocks for the mixed models


def cohens_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (b.mean() - a.mean()) / sp if sp > 0 else 0.0


def rank_biserial(a, b):
    """Bounded effect size in [-1, 1]: 2*AUC - 1 (positive = higher under Load)."""
    u = stats.mannwhitneyu(b, a, alternative="two-sided").statistic
    return 2 * u / (len(a) * len(b)) - 1


def partial_spearman(x, y, z):
    """Spearman correlation of x and y controlling for z (rank residuals)."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    Z = np.column_stack([np.ones_like(rz), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return stats.pearsonr(ex, ey)


def icc1(values, groups):
    """One-way random-effects ICC(1) from window-level data."""
    df = pd.DataFrame({"v": values, "g": groups})
    k = df.groupby("g")["v"].size().mean()
    grand = df["v"].mean()
    ms_b = (df.groupby("g")["v"].apply(lambda s: len(s) * (s.mean() - grand) ** 2).sum()
            / (df["g"].nunique() - 1))
    ms_w = (df.groupby("g")["v"].apply(lambda s: ((s - s.mean()) ** 2).sum()).sum()
            / (len(df) - df["g"].nunique()))
    return (ms_b - ms_w) / (ms_b + (k - 1) * ms_w)


def corr_dist(A, B):
    """Frobenius distance between two correlation matrices (off-diagonal only)."""
    iu = np.triu_indices_from(A, k=1)
    return float(np.sqrt(np.sum((A[iu] - B[iu]) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--link-models", default="nb,slp,mlp",
                    help="comma-separated models whose results are linked to the driver scores")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    names = gc_.feature_names()
    data = gc_.load_all(mode="mean")
    excluded = [p for p in sorted(data)
                if min(np.sum(data[p]["y"] == 0), np.sum(data[p]["y"] == 1)) < MIN_WINDOWS]
    for p in excluded:
        print(f"Excluding P{p:03d}: fewer than {MIN_WINDOWS} windows in one condition")
        del data[p]
    pids = sorted(data)

    X = np.concatenate([data[p]["X"] for p in pids])
    y = np.concatenate([data[p]["y"] for p in pids])
    g = np.concatenate([np.full(len(data[p]["y"]), p) for p in pids])

    # ---- 1. ICC per signal (separately per condition, to avoid mixing in the Load effect)
    icc_rows = []
    for j, n in enumerate(names):
        icc_rows.append({"signal": n,
                         "ICC_Normal": icc1(X[y == 0, j], g[y == 0]),
                         "ICC_Load": icc1(X[y == 1, j], g[y == 1])})
    icc_df = pd.DataFrame(icc_rows)

    # ---- 2. Individual vs group condition effects
    # Primary: rank-biserial r (bounded -1..1). Cohen's d kept for reference only:
    # within-session variance is small, so individual d can be extremely large.
    D = np.zeros((len(pids), len(names)))      # rank-biserial r
    Dd = np.zeros((len(pids), len(names)))     # Cohen's d (reference)
    for i, p in enumerate(pids):
        Xi, yi = data[p]["X"], data[p]["y"]
        for j in range(len(names)):
            D[i, j] = rank_biserial(Xi[yi == 0, j], Xi[yi == 1, j])
            Dd[i, j] = cohens_d(Xi[yi == 0, j], Xi[yi == 1, j])
    d_df = pd.DataFrame(D, index=pids, columns=names)
    d_df.index.name = "participant"
    dd_df = pd.DataFrame(Dd, index=pids, columns=names)
    dd_df.index.name = "participant"

    group_d = np.array([rank_biserial(X[y == 0, j], X[y == 1, j]) for j in range(len(names))])
    mean_d = D.mean(axis=0)
    eff_rows = []
    for j, n in enumerate(names):
        sign_ref = np.sign(group_d[j]) if group_d[j] != 0 else 1
        eff_rows.append({
            "signal": n,
            "pooled_group_r": group_d[j],
            "mean_individual_r": mean_d[j],
            "median_abs_individual_r": np.median(np.abs(D[:, j])),
            "sd_individual_r": D[:, j].std(ddof=1),
            "pct_drivers_opposite_to_group": 100 * np.mean(np.sign(D[:, j]) == -sign_ref),
            "pct_drivers_abs_r_ge_0.5": 100 * np.mean(np.abs(D[:, j]) >= 0.5),
            "min_individual_r": D[:, j].min(),
            "max_individual_r": D[:, j].max(),
        })
    eff_df = pd.DataFrame(eff_rows)

    # ---- 3. Random-slope mixed models on 1-minute blocks
    import statsmodels.formula.api as smf
    blocks = []
    for p in pids:
        for c in (0, 1):
            Xi = data[p]["X"][data[p]["y"] == c]
            nb = len(Xi) // BLOCK
            if nb == 0:
                continue
            Bm = Xi[: nb * BLOCK].reshape(nb, BLOCK, -1).mean(axis=1)
            blocks.append(pd.DataFrame(Bm, columns=names).assign(pid=p, load=c))
    bdf = pd.concat(blocks, ignore_index=True)

    mm_rows = []
    for n in names:
        sub = bdf[["pid", "load", n]].rename(columns={n: "v"})
        sub["v"] = (sub["v"] - sub["v"].mean()) / sub["v"].std()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m0 = smf.mixedlm("v ~ load", sub, groups=sub["pid"]).fit(reml=False)
                m1 = smf.mixedlm("v ~ load", sub, groups=sub["pid"], re_formula="~load").fit(reml=False)
                lr = max(0.0, 2 * (m1.llf - m0.llf))
                # boundary-corrected p (50:50 mixture of chi2 df1 and df2)
                p_lr = 0.5 * stats.chi2.sf(lr, 1) + 0.5 * stats.chi2.sf(lr, 2)
                slope_var = float(m1.cov_re.iloc[1, 1])
                mm_rows.append({"signal": n, "fixed_load_effect": m1.fe_params["load"],
                                "random_slope_SD": np.sqrt(max(slope_var, 0)),
                                "LR_stat": lr, "p_random_slope": p_lr,
                                "converged": bool(m1.converged)})
            except Exception as e:
                mm_rows.append({"signal": n, "error": str(e)})
    mm_df = pd.DataFrame(mm_rows)

    # ---- 4. Within- vs between-person correlation structure
    person_means = np.array([data[p]["X"].mean(axis=0) for p in pids])
    R_between = np.corrcoef(person_means, rowvar=False)
    Xc = np.concatenate([data[p]["X"] - data[p]["X"].mean(axis=0) for p in pids])
    R_within = np.corrcoef(Xc, rowvar=False)
    iu = np.triu_indices_from(R_within, k=1)
    struct = {"frobenius_within_vs_between": corr_dist(R_within, R_between),
              "mean_abs_diff_within_vs_between": float(np.mean(np.abs(R_within[iu] - R_between[iu]))),
              "pct_pairs_sign_change": float(100 * np.mean(np.sign(R_within[iu]) != np.sign(R_between[iu]))),
              "n_signal_pairs": int(len(iu[0]))}

    # ---- 5. Per-driver heterogeneity scores
    rows = []
    for i, p in enumerate(pids):
        di = D[i]
        cos = np.dot(di, mean_d) / (np.linalg.norm(di) * np.linalg.norm(mean_d) + 1e-12)
        Ri = np.corrcoef(data[p]["X"] - data[p]["X"].mean(axis=0), rowvar=False)
        Ri = np.nan_to_num(Ri)
        rows.append({"participant": p,
                     "H_direction": 1 - cos,
                     "H_magnitude": float(np.linalg.norm(di - mean_d)),
                     "E_structure": corr_dist(Ri, R_within),
                     "effect_strength": float(np.mean(np.abs(di)))})
    score_df = pd.DataFrame(rows)

    # ---- link driver scores to per-driver model results (Table IV)
    link_rows = []
    for model in [m.strip() for m in args.link_models.split(",") if m.strip()]:
        path = gc_.results_path(model)
        if not os.path.exists(path):
            print(f"No results at {path}; run 01_gap_nb_slp_mlp.py first to link {model}.")
            continue
        res = pd.read_csv(path).pivot_table(index="participant", columns="variant", values="mcc")
        merged = score_df.set_index("participant").join(res, how="inner")
        targets = {"MCC_G0": merged["G0"]}
        if "P" in res.columns:
            targets["gain_P_minus_G0"] = merged["P"] - merged["G0"]
        if "G1" in res.columns:
            targets["gain_G1_minus_G0"] = merged["G1"] - merged["G0"]
        for s in ["H_direction", "H_magnitude", "E_structure"]:
            for t, tv in targets.items():
                ok = pd.concat([merged[s], tv.rename("t"), merged["effect_strength"]], axis=1).dropna()
                if len(ok) < 5:
                    continue
                rho, pv = stats.spearmanr(ok[s], ok["t"])
                pr, pp = partial_spearman(ok[s].to_numpy(), ok["t"].to_numpy(),
                                          ok["effect_strength"].to_numpy())
                link_rows.append({"model": model, "score": s, "target": t, "n": len(ok),
                                  "spearman_rho": rho, "p": pv,
                                  "partial_rho_ctrl_strength": pr, "partial_p": pp})
    link_df = pd.DataFrame(link_rows) if link_rows else None

    # ---- save
    xlsx = os.path.join(OUT, "ergodicity_results.xlsx")
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        icc_df.to_excel(w, sheet_name="1_ICC", index=False)
        eff_df.to_excel(w, sheet_name="2_EffectHeterogeneity", index=False)
        d_df.to_excel(w, sheet_name="2b_IndividualRankBiserial")
        dd_df.to_excel(w, sheet_name="2c_IndividualCohensD_ref")
        pd.DataFrame({"excluded_participant": excluded}).to_excel(w, sheet_name="0_Excluded", index=False)
        mm_df.to_excel(w, sheet_name="3_RandomSlopeTests", index=False)
        pd.DataFrame([struct]).to_excel(w, sheet_name="4_CorrStructure", index=False)
        pd.DataFrame(R_within, index=names, columns=names).to_excel(w, sheet_name="4b_R_within")
        pd.DataFrame(R_between, index=names, columns=names).to_excel(w, sheet_name="4c_R_between")
        score_df.to_excel(w, sheet_name="5_DriverScores", index=False)
        if link_df is not None:
            link_df.to_excel(w, sheet_name="6_ScoreVsModel", index=False)

    # Figure: individual rank-biserial r per signal (each dot = one driver)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for j in range(len(names)):
        ax.scatter(np.full(len(pids), j) + np.random.uniform(-0.15, 0.15, len(pids)),
                   D[:, j], s=10, alpha=0.6, color="tab:blue")
        ax.plot([j - 0.3, j + 0.3], [group_d[j]] * 2, color="black", lw=2)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel("Rank-biserial r (Load vs Normal)")
    ax.set_title("Individual condition effects (dots) vs pooled group effect (bar)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_individual_effects.png"), dpi=300)

    # Figure: within vs between correlation matrices
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    for a, R, t in zip(axs, [R_within, R_between], ["Within-person", "Between-person"]):
        im = a.imshow(R, vmin=-1, vmax=1, cmap="RdBu_r")
        a.set_title(f"{t} correlation")
        a.set_xticks(range(len(names)))
        a.set_xticklabels(names, rotation=90, fontsize=7)
        a.set_yticks(range(len(names)))
        a.set_yticklabels(names, fontsize=7)
    fig.colorbar(im, ax=axs, shrink=0.8)
    fig.savefig(os.path.join(OUT, "fig_within_vs_between_corr.png"), dpi=300, bbox_inches="tight")

    print(f"Saved: {xlsx}")
    print(eff_df.round(3).to_string(index=False))
    if link_df is not None:
        print(link_df.round(3).to_string(index=False))
    print("\nStep 02 done. Next: python 03_reliability.py")


if __name__ == "__main__":
    main()
