"""
STEP 00: Check setup (1-3 minutes)
Checks packages and data files, then runs a quick test on driver 1.
Run:  python 00_check_setup.py

Author  : Achala Aponso, Edith Cowan University, Joondalup, Australia
          ORCID 0000-0002-7256-365X
Paper   : A. Aponso, C. Speelman and M. N. Johnstone, "Why Group Models Fail
          Individual Drivers: Non-Ergodic Physiological Responses to Cognitive
          Load and the Limits of Label-Free Adaptation," IEEE Transactions on
          Human-Machine Systems (submitted, 2026).
Code    : https://github.com/achalac/why-group-models-fail-drivers
Licence : MIT
"""
import importlib.util
import os
import sys

pkgs = {"numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn", "scipy": "scipy",
        "tensorflow": "tensorflow", "statsmodels": "statsmodels",
        "matplotlib": "matplotlib", "openpyxl": "openpyxl"}
missing = [pip for mod, pip in pkgs.items() if importlib.util.find_spec(mod) is None]
if missing:
    print("Missing packages. Install with:  pip install " + " ".join(missing))
    sys.exit(1)

import gap_lib as L

print("Data folder:", L.DATA_FOLDER)
if not os.path.isdir(L.DATA_FOLDER):
    print("Data folder NOT found. Open gap_lib.py and set DATA_FOLDER_OVERRIDE to the full "
          "path of the ALLDATAFINALPAS folder.")
    sys.exit(1)

absent = [L.file_name(p, c) for p in range(1, 51) for c in ("Normal", "Load")
          if not os.path.exists(os.path.join(L.DATA_FOLDER, L.file_name(p, c)))]
print(f"Data files found: {100 - len(absent)} / 100")
if absent:
    print("Missing:", ", ".join(absent[:10]))

print("Results will be saved in:", L.RESULTS_DIR)
print("\nQuick test on driver 1 with MLP (nothing is saved)...")
data = L.load_all(mode="mean")
for v in ["G0", "G1"]:
    m, _ = L.run_group_fold("mlp", data, 1, v)
    print(f"  {v}: F1={m['f1']:.3f}  MCC={m['mcc']:.3f}")
m, _ = L.run_personal("mlp", data[1], 1)
print(f"  P : F1={m['f1']:.3f}  MCC={m['mcc']:.3f}")
print("\nSetup OK. Next: python 01_gap_nb_slp_mlp.py")
