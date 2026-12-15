# Why Group Models Fail Individual Drivers

Analysis code for:

> A. Aponso, C. Speelman and M. N. Johnstone, "Why Group Models Fail Individual Drivers: Non-Ergodic Physiological Responses to Cognitive Load and the Limits of Label-Free Adaptation," submitted to *IEEE Transactions on Human-Machine Systems*, 2026.

The code tests whether drivers' physiological responses to cognitive load (14-channel EEG, GSR and heart rate) are ergodic, that is, whether the pooled group response describes each individual driver, and measures how much of the gap between group-level and personalised models can be recovered without labels.

## Evaluation ladder

| Condition | Description | Data needed from the new driver |
|---|---|---|
| G0 | Group model, leave-one-participant-out, one scaler fitted on training drivers | None |
| G1 | G0 with each driver z-scored on their own data | Unlabelled |
| G2 | G1 plus CORAL covariance alignment to the training drivers | Unlabelled |
| P | Personalised model, chronological 70/30 split per driver | Labelled |

Models: Naive Bayes, single-layer perceptron (SLP) and multilayer perceptron (MLP) on 5 s window means of the 16 signals. Primary metric: Matthews correlation coefficient (MCC), computed per driver.

## Data

The dataset is openly available on Zenodo: https://doi.org/10.5281/zenodo.20233645

Place the 100 CSV files (`GAC001_Normal_F.csv`, `GAC001_Load_F.csv`, ..., `GAC050_Load_F.csv`) in:

```
<repo>/data/ALLDATAFINALPAS/
```

The folder is found automatically if it sits in the repository folder, its parent or its grandparent. Otherwise set `DATA_FOLDER_OVERRIDE` at the top of `gap_lib.py`.

Drivers 1 and 43 retained fewer than 30 valid windows in one condition and are excluded from the reported analyses (N = 48).

## Installation

Python 3.10 or later.

```
pip install -r requirements.txt
```

## Running

Run the scripts in order from the repository folder. Results are written to `RESULTS_GAP/`.

| Step | Script | What it does | Time (CPU) | Paper |
|---|---|---|---|---|
| 00 | `00_check_setup.py` | Checks packages and data, quick test on one driver | 1 to 3 min | |
| 01 | `01_gap_nb_slp_mlp.py` | Trains G0, G1, G2 and P for NB, SLP and MLP; per-driver metrics | Several hours | Input to all tables |
| 02 | `02_ergodicity.py` | Direct ergodicity tests (no training): individual and pooled effect sizes, random-slope mixed models, ICC, within- vs between-person correlation structure, per-driver heterogeneity scores and their link to NB, SLP and MLP performance | 5 to 10 min | Tables III and IV, Sec. IV-D |
| 03 | `03_reliability.py` | Supplementary per-driver reliability summary on all available drivers | Seconds | Supplementary |
| 04 | `04_paper_tables.py` | Dataset size, N = 48 performance summary, reliability, gap recovered with bootstrap CIs, Wilcoxon tests with Holm correction | Seconds | Tables I and II, Sec. III |
| 05 | `05_figures.py` | Figures 1 to 4 | Seconds | Figs. 1 to 4 |

Step 01 saves progress after every driver. If it stops, run it again and it continues where it stopped.

`gap_lib.py` holds the shared code (loading, windowing, normalisation, CORAL, models, metrics) and is not run directly. It also contains sequence-model code (LSTM, GRU, Transformer) from earlier analyses, which is not used in this paper.

## Analyses reported from related work

Two results in the paper come from earlier analyses of the same dataset and are produced by separate repositories:

- The six-architecture comparison of group-level and personalised models (paired t-tests on F1, Sec. IV-A): https://github.com/achalac/driver-distraction-personalized-ml
- The SHAP modality contributions (Sec. IV-F): https://github.com/achalac/shap-inter-individual-variability

## Outputs

```
RESULTS_GAP/
  gap_nb.csv, gap_slp.csv, gap_mlp.csv     per-driver metrics for every condition
  ergodicity/ergodicity_results.xlsx       ergodicity analyses
  reliability/per_driver_reliability.xlsx  supplementary reliability summary
  paper_tables/*.csv                       Tables I and II, dataset summary
  figures/fig1_ladder.png ... fig4_heterogeneity.png
```

## Citation

If you use this code, please cite the paper above (citation details will be updated on publication).

## Licence

Code: MIT License. The dataset is licensed separately on Zenodo.

## Contact

Achala Aponso, Edith Cowan University, Joondalup, Australia. ORCID 0000-0002-7256-365X
