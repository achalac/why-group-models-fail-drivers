"""
STEP 01: Personalisation-gap analysis for Naive Bayes, SLP and MLP (the fast models)
Variants: G0 (group), G1 (per-driver normalised), G2 (+CORAL), P (personalised)
Run:  python 01_gap_nb_slp_mlp.py
If it stops, run it again: it continues from where it stopped.

Author  : Achala Aponso, Edith Cowan University, Joondalup, Australia
          ORCID 0000-0002-7256-365X
Paper   : A. Aponso, C. Speelman and M. N. Johnstone, "Why Group Models Fail
          Individual Drivers: Non-Ergodic Physiological Responses to Cognitive
          Load and the Limits of Label-Free Adaptation," IEEE Transactions on
          Human-Machine Systems (submitted, 2026).
Code    : https://github.com/achalac/why-group-models-fail-drivers
Licence : MIT
"""
import gap_lib as L

for model in ["nb", "slp", "mlp"]:
    print(f"\n===== {model.upper()} =====")
    L.run_feature(model)

print("\nStep 01 done. Results in RESULTS_GAP/gap_nb.csv, gap_slp.csv, gap_mlp.csv\n"
      "Next: python 02_ergodicity.py")
