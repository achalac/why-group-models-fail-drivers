"""
gap_lib.py
Shared functions for all numbered scripts: data loading, windowing,
normalisation (G0, G1, G2), model definitions, training and metrics.

Do not run this file directly: run the numbered scripts in order. Keep it in the same folder.

The data folder data/ALLDATAFINALPAS is found automatically if it sits in this
folder, its parent, or its grandparent. Otherwise set DATA_FOLDER_OVERRIDE below.

Windowing and cleaning follow the original pipeline (driver-distraction-personalized-ml):
    - first 16 columns, GSR >= 0 filter, median imputation
    - 5 s non-overlapping windows at 128 Hz (640 samples)
    - "mean" mode: one 16-value mean vector per window (SLP / MLP / NB)
    - "seq" mode: [timesteps, 16] sequence per window (LSTM / GRU / Transformer)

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
import re
import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, balanced_accuracy_score,
)

SEED = 42
FS = 128
WINDOW_SEC = 5
N_FEATURES = 16
N_PARTICIPANTS = 50

# ---- EDIT HERE ONLY IF THE DATA FOLDER IS NOT FOUND AUTOMATICALLY ----
DATA_FOLDER_OVERRIDE = None   # e.g. r"/path/to/data/ALLDATAFINALPAS"

_HERE = os.path.dirname(os.path.abspath(__file__))


def _find_data():
    if DATA_FOLDER_OVERRIDE:
        return DATA_FOLDER_OVERRIDE
    for base in [_HERE, os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))]:
        cand = os.path.join(base, "data", "ALLDATAFINALPAS")
        if os.path.isdir(cand):
            return cand
    return os.path.join(os.path.dirname(_HERE), "data", "ALLDATAFINALPAS")


DATA_FOLDER = _find_data()
PROJECT_ROOT = os.path.dirname(os.path.dirname(DATA_FOLDER))
CACHE_DIR = os.path.join(PROJECT_ROOT, "CACHE_GAP")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "RESULTS_GAP")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ---------------------------------------------------------------------------
# Loading and windowing (same rules as the original pipeline)
# ---------------------------------------------------------------------------
def file_name(pid: int, cond: str) -> str:
    return f"GAC{pid:03d}_{cond}_F.csv"


def feature_names():
    """Column names from the first file (used for labelling outputs)."""
    path = os.path.join(DATA_FOLDER, file_name(1, "Normal"))
    return list(pd.read_csv(path, usecols=range(N_FEATURES), nrows=1).columns)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if "GSR" in df.columns:
        df = df[df["GSR"] >= 0]
    df = df.reset_index(drop=True)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.fillna(df.median(numeric_only=True))


def _windows_from_csv(path: str, mode: str, downsample: int):
    df = _clean(pd.read_csv(path, usecols=range(N_FEATURES)))
    win = FS * WINDOW_SEC
    arr = df.to_numpy(dtype=np.float32)
    n_win = len(arr) // win
    if n_win == 0:
        return np.empty((0,), dtype=np.float32)
    arr = arr[: n_win * win].reshape(n_win, win, N_FEATURES)
    if mode == "mean":
        return arr.mean(axis=1)                       # [N, 16]
    ds = max(1, int(downsample))
    return np.ascontiguousarray(arr[:, ::ds, :])      # [N, T, 16]


def load_recording(pid: int, cond: str, mode: str = "mean", downsample: int = 1):
    """Windows for one recording, cached to CACHE_GAP as .npy."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    tag = f"GAC{pid:03d}_{cond}_{mode}_ds{downsample}.npy"
    cpath = os.path.join(CACHE_DIR, tag)
    if os.path.exists(cpath):
        return np.load(cpath)
    path = os.path.join(DATA_FOLDER, file_name(pid, cond))
    if not os.path.exists(path):
        logging.warning(f"Missing file: {path}")
        return None
    X = _windows_from_csv(path, mode, downsample)
    np.save(cpath, X)
    return X


def load_all(mode: str = "mean", downsample: int = 1, pids=None):
    """
    Returns dict pid -> {"X": windows, "y": labels, "file": 0 Normal / 1 Load,
                         "order": window index within its recording}
    Windows are kept in time order: all Normal windows, then all Load windows.
    """
    pids = pids or list(range(1, N_PARTICIPANTS + 1))
    data = {}
    for pid in pids:
        parts = []
        for label, cond in [(0, "Normal"), (1, "Load")]:
            X = load_recording(pid, cond, mode, downsample)
            if X is None or len(X) == 0:
                parts = []
                break
            parts.append((X, np.full(len(X), label), np.arange(len(X))))
        if not parts:
            logging.warning(f"Skipping participant {pid:03d}: missing or empty recording")
            continue
        data[pid] = {
            "X": np.concatenate([p[0] for p in parts]).astype(np.float32),
            "y": np.concatenate([p[1] for p in parts]).astype(int),
            "order": np.concatenate([p[2] for p in parts]).astype(int),
        }
        data[pid]["file"] = data[pid]["y"].copy()
    logging.info(f"Loaded {len(data)} participants ({mode}, ds={downsample})")
    return data


# ---------------------------------------------------------------------------
# Normalisation variants
# ---------------------------------------------------------------------------
def _flat(X):
    return X.reshape(-1, X.shape[-1])


def pooled_scaler(X_train):
    """G0: one scaler fitted on all training drivers (standard group-model approach)."""
    sc = StandardScaler().fit(_flat(X_train))
    return lambda X: sc.transform(_flat(X)).reshape(X.shape).astype(np.float32)


def per_driver_zscore(X):
    """
    G1: z-score a driver using that driver's own windows (both recordings).
    Label-free: uses no condition labels, only the driver's unlabelled signal.
    """
    f = _flat(X)
    mu = f.mean(axis=0)
    sd = f.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return ((X - mu) / sd).astype(np.float32)


def _sqrtm_psd(C, inverse=False, eps=1e-6):
    w, V = np.linalg.eigh(C)
    w = np.clip(w, eps, None)
    p = -0.5 if inverse else 0.5
    return (V * (w ** p)) @ V.T


def coral_to_source(Xt, Xs, eps=1.0):
    """
    G2: CORAL alignment (Sun et al., 2016). Re-colours the target driver's
    feature covariance to match the pooled training covariance. Label-free.
    Expects 2-D [N, F] inputs that are already per-driver z-scored.
    """
    Cs = np.cov(Xs, rowvar=False) + eps * np.eye(Xs.shape[1])
    Ct = np.cov(Xt, rowvar=False) + eps * np.eye(Xt.shape[1])
    A = _sqrtm_psd(Ct, inverse=True) @ _sqrtm_psd(Cs)
    return ((Xt - Xt.mean(0)) @ A).astype(np.float32)


# ---------------------------------------------------------------------------
# Training helpers (same logic as the original pipeline)
# ---------------------------------------------------------------------------
def blockwise_val_mask(file_ids, groups, frac=0.10):
    """Last `frac` of windows in each recording (time-respecting)."""
    mask = np.zeros(len(file_ids), dtype=bool)
    key = groups * 10 + file_ids
    for k in np.unique(key):
        idx = np.where(key == k)[0]
        cut = int((1.0 - frac) * len(idx))
        mask[idx[cut:]] = True
    return mask


def balance(X, y, seed=SEED):
    rng = np.random.default_rng(seed)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    if len(i0) == 0 or len(i1) == 0:
        return X, y
    n = min(len(i0), len(i1))
    sel = np.concatenate([rng.choice(i0, n, replace=False), rng.choice(i1, n, replace=False)])
    rng.shuffle(sel)
    return X[sel], y[sel]


def choose_threshold(y_true, prob):
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        f = f1_score(y_true, (prob >= t).astype(int), zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), float(f)
    return best_t, best_f


def metrics(y_true, y_pred):
    single_class = len(np.unique(y_pred)) < 2
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred) if not single_class else 0.0,
        "pred_load_rate": float(np.mean(y_pred)),
        "degenerate": int(single_class),
        "n_test": int(len(y_true)),
    }


def chronological_split(d, train_frac=0.70):
    """Personalised (P) split: first 70% of each recording trains, last 30% tests."""
    tr = np.zeros(len(d["y"]), dtype=bool)
    for f in (0, 1):
        idx = np.where(d["file"] == f)[0]
        tr[idx[: int(train_frac * len(idx))]] = True
    return tr


# ---------------------------------------------------------------------------
# Results file (one row per model x variant x participant, resumable)
# ---------------------------------------------------------------------------
def results_path(model_name):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, f"gap_{model_name}.csv")


def done_set(model_name):
    p = results_path(model_name)
    if not os.path.exists(p):
        return set()
    df = pd.read_csv(p)
    return set(zip(df["variant"], df["participant"]))


def append_row(model_name, row):
    p = results_path(model_name)
    pd.DataFrame([row]).to_csv(p, mode="a", header=not os.path.exists(p), index=False)


def summarise(model_name):
    df = pd.read_csv(results_path(model_name))
    cols = ["f1", "mcc", "accuracy", "balanced_accuracy", "recall", "precision", "degenerate"]
    s = df.groupby("variant")[cols].agg(["mean", "std"]).round(4)
    out = os.path.join(RESULTS_DIR, f"gap_{model_name}_summary.csv")
    s.to_csv(out)
    print(s)
    logging.info(f"Saved summary: {out}")

# ===========================================================================
# Window-mean models: SLP, MLP, Naive Bayes  (settings from the original *_group.py scripts)
# ===========================================================================
MODEL_SETTINGS = {
    # copied from slp_group.py / mlp_group.py
    "slp": dict(lr=1e-3, l2=1e-3, units=128, epochs=50, batch=2048, patience=6),
    "mlp": dict(lr=1e-3, l2=1e-3, h1=128, h2=64, dropout=0.30, epochs=60, batch=2048, patience=8),
    "nb": dict(),
}


def build_keras(model, input_dim):
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, Input
    from tensorflow.keras.optimizers import Adam
    s = MODEL_SETTINGS[model]
    reg = tf.keras.regularizers.l2(s["l2"])
    if model == "slp":
        m = Sequential([Input(shape=(input_dim,)),
                        Dense(s["units"], activation="relu", kernel_regularizer=reg),
                        Dense(1, activation="sigmoid")])
    else:
        m = Sequential([Input(shape=(input_dim,)),
                        Dense(s["h1"], activation="relu", kernel_regularizer=reg),
                        Dropout(s["dropout"]),
                        Dense(s["h2"], activation="relu", kernel_regularizer=reg),
                        Dropout(s["dropout"]),
                        Dense(1, activation="sigmoid")])
    m.compile(optimizer=Adam(learning_rate=s["lr"]), loss="binary_crossentropy")
    return m


class SkipDriver(Exception):
    """Raised when a driver's training data does not contain both classes."""


def _check_classes(y_bal, y_val):
    if len(np.unique(y_bal)) < 2:
        raise SkipDriver("training data has only one class")
    if len(np.unique(y_val)) < 2:
        raise SkipDriver("validation data has only one class")


def log_skip(model, variant, pid, reason, d=None):
    counts = ""
    if d is not None:
        counts = f" (Normal windows={int(np.sum(d['y'] == 0))}, Load windows={int(np.sum(d['y'] == 1))})"
    msg = f"SKIPPED {model} {variant} P{pid:03d}: {reason}{counts}"
    logging.warning(msg)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "skipped_drivers.txt"), "a") as f:
        f.write(msg + "\n")


def train_predict(model, X_tr, y_tr, X_val, y_val, X_te):
    """Balanced training, threshold tuned on validation, returns test predictions."""
    X_bal, y_bal = balance(X_tr, y_tr)
    _check_classes(y_bal, y_val)
    if model == "nb":
        from sklearn.naive_bayes import GaussianNB
        clf = GaussianNB().fit(X_bal, y_bal)
        p_val = clf.predict_proba(X_val)[:, 1]
        p_te = clf.predict_proba(X_te)[:, 1]
    else:
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping
        s = MODEL_SETTINGS[model]
        clf = build_keras(model, X_bal.shape[1])
        clf.fit(X_bal, y_bal, validation_data=(X_val, y_val), epochs=s["epochs"],
                batch_size=s["batch"], verbose=0,
                callbacks=[EarlyStopping(monitor="val_loss", patience=s["patience"],
                                         restore_best_weights=True)])
        p_val = clf.predict(X_val, verbose=0).ravel()
        p_te = clf.predict(X_te, verbose=0).ravel()
        tf.keras.backend.clear_session()
    thr, _ = choose_threshold(y_val, p_val)
    return (p_te >= thr).astype(int), thr


def run_group_fold(model, data, test_pid, variant):
    train_pids = [p for p in data if p != test_pid]
    X_tr = np.concatenate([data[p]["X"] for p in train_pids])
    y_tr = np.concatenate([data[p]["y"] for p in train_pids])
    f_tr = np.concatenate([data[p]["file"] for p in train_pids])
    g_tr = np.concatenate([np.full(len(data[p]["y"]), p) for p in train_pids])
    X_te, y_te = data[test_pid]["X"], data[test_pid]["y"]

    if variant == "G0":
        tf_ = pooled_scaler(X_tr)
        X_tr, X_te = tf_(X_tr), tf_(X_te)
    else:  # G1 / G2: every driver normalised on their own unlabelled data
        X_tr = np.concatenate([per_driver_zscore(data[p]["X"]) for p in train_pids])
        X_te = per_driver_zscore(X_te)
        if variant == "G2":
            X_te = coral_to_source(X_te, X_tr)

    val = blockwise_val_mask(f_tr, g_tr, frac=0.10)
    y_pred, thr = train_predict(model, X_tr[~val], y_tr[~val], X_tr[val], y_tr[val], X_te)
    return metrics(y_te, y_pred), thr


def run_personal(model, d, pid):
    tr = chronological_split(d)
    X_tr, y_tr, f_tr = d["X"][tr], d["y"][tr], d["file"][tr]
    X_te, y_te = d["X"][~tr], d["y"][~tr]
    sc = pooled_scaler(X_tr)                      # fitted on this driver's train part only
    X_tr, X_te = sc(X_tr), sc(X_te)
    val = blockwise_val_mask(f_tr, np.full(len(f_tr), pid), frac=0.10)
    y_pred, thr = train_predict(model, X_tr[~val], y_tr[~val], X_tr[val], y_tr[val], X_te)
    return metrics(y_te, y_pred), thr



# ===========================================================================
# Sequence models: LSTM, GRU, Transformer  (settings from the original *_group.py scripts)
# ===========================================================================
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping

SETTINGS = {
    "lstm": dict(downsample=4, lr=1e-3, units=64, dropout=0.2, epochs=25, batch=256, patience=5),
    "gru": dict(downsample=1, lr=1e-3, units=64, dropout=0.3, l2=1e-4, epochs=30, batch=64, patience=6),
    "transformer": dict(downsample=1, lr=1e-4, d_model=32, heads=2, ff=64, blocks=1,
                        dropout=0.1, epochs=20, batch=128, patience=4),
}


def build(model, T, F, use_bn=False):
    s = SETTINGS[model]
    inp = layers.Input(shape=(T, F))
    x = layers.BatchNormalization(name="bn_in")(inp) if use_bn else inp

    if model == "lstm":
        x = layers.LSTM(s["units"])(x)
        x = layers.Dropout(s["dropout"])(x)
        x = layers.Dense(32, activation="relu")(x)
        if use_bn:
            x = layers.BatchNormalization(name="bn_head")(x)
        opt = tf.keras.optimizers.Adam(s["lr"])
    elif model == "gru":
        reg = tf.keras.regularizers.l2(s["l2"])
        x = layers.GRU(s["units"], dropout=s["dropout"], kernel_regularizer=reg,
                       recurrent_regularizer=reg)(x)
        if use_bn:
            x = layers.BatchNormalization(name="bn_head")(x)
        x = layers.Dropout(s["dropout"])(x)
        opt = tf.keras.optimizers.Adam(s["lr"])
    else:  # transformer
        x = layers.Dense(s["d_model"])(x)
        for _ in range(s["blocks"]):
            a = layers.LayerNormalization(epsilon=1e-6)(x)
            a = layers.MultiHeadAttention(num_heads=s["heads"], key_dim=s["d_model"],
                                          dropout=s["dropout"])(a, a)
            x = layers.Add()([x, a])
            f = layers.LayerNormalization(epsilon=1e-6)(x)
            f = layers.Dense(s["ff"], activation="relu")(f)
            f = layers.Dropout(s["dropout"])(f)
            f = layers.Dense(s["d_model"])(f)
            x = layers.Add()([x, f])
        x = layers.LayerNormalization(epsilon=1e-6)(x)
        x = layers.GlobalAveragePooling1D()(x)
        if use_bn:
            x = layers.BatchNormalization(name="bn_head")(x)
        x = layers.Dropout(s["dropout"])(x)
        opt = tf.keras.optimizers.Adam(s["lr"], clipnorm=1.0)

    out = layers.Dense(1, activation="sigmoid")(x)
    m = Model(inp, out)
    m.compile(optimizer=opt, loss="binary_crossentropy")
    return m


def adabn(model, X_target, batch=256):
    """Replace each BatchNorm layer's moving statistics with the target driver's own."""
    for layer in model.layers:
        if isinstance(layer, layers.BatchNormalization):
            if layer.name == "bn_in":
                acts = X_target
            else:
                sub = Model(model.input, layer.input)
                acts = sub.predict(X_target, batch_size=batch, verbose=0)
            axes = tuple(range(acts.ndim - 1))
            layer.moving_mean.assign(acts.mean(axis=axes))
            layer.moving_variance.assign(acts.var(axis=axes))


def fit(model_name, X_tr, y_tr, X_val, y_val, use_bn=False):
    s = SETTINGS[model_name]
    X_bal, y_bal = balance(X_tr, y_tr)
    _check_classes(y_bal, y_val)
    m = build(model_name, X_bal.shape[1], X_bal.shape[2], use_bn=use_bn)
    m.fit(X_bal, y_bal, validation_data=(X_val, y_val), epochs=s["epochs"],
          batch_size=s["batch"], verbose=0,
          callbacks=[EarlyStopping(monitor="val_loss", patience=s["patience"],
                                   restore_best_weights=True)])
    thr, _ = choose_threshold(y_val, m.predict(X_val, verbose=0).ravel())
    return m, thr


def predict(m, X, thr):
    return (m.predict(X, verbose=0).ravel() >= thr).astype(int)


def group_fold(model_name, data, pid, variant):
    """Returns list of (variant_name, metrics, threshold)."""
    train = [p for p in data if p != pid]
    y_tr = np.concatenate([data[p]["y"] for p in train])
    f_tr = np.concatenate([data[p]["file"] for p in train])
    g_tr = np.concatenate([np.full(len(data[p]["y"]), p) for p in train])
    y_te = data[pid]["y"]
    val = blockwise_val_mask(f_tr, g_tr, frac=0.10)

    if variant == "G0":
        X_tr = np.concatenate([data[p]["X"] for p in train])
        sc = pooled_scaler(X_tr)
        X_tr, X_te = sc(X_tr), sc(data[pid]["X"])
    else:
        X_tr = np.concatenate([per_driver_zscore(data[p]["X"]) for p in train])
        X_te = per_driver_zscore(data[pid]["X"])

    use_bn = variant == "G3"
    m, thr = fit(model_name, X_tr[~val], y_tr[~val], X_tr[val], y_tr[val], use_bn=use_bn)
    del X_tr
    if not use_bn:
        out = [(variant, metrics(y_te, predict(m, X_te, thr)), thr)]
    else:
        out = [("G3_noadapt", metrics(y_te, predict(m, X_te, thr)), thr)]
        adabn(m, X_te)
        out.append(("G3_adabn", metrics(y_te, predict(m, X_te, thr)), thr))
    tf.keras.backend.clear_session()
    return out


def personal(model_name, d, pid):
    tr = chronological_split(d)
    sc = pooled_scaler(d["X"][tr])
    X_tr, X_te = sc(d["X"][tr]), sc(d["X"][~tr])
    y_tr, f_tr, y_te = d["y"][tr], d["file"][tr], d["y"][~tr]
    val = blockwise_val_mask(f_tr, np.full(len(f_tr), pid), frac=0.10)
    m, thr = fit(model_name, X_tr[~val], y_tr[~val], X_tr[val], y_tr[val])
    res = [("P", metrics(y_te, predict(m, X_te, thr)), thr)]
    tf.keras.backend.clear_session()
    return res




# ===========================================================================
# Runners called by the numbered scripts
# ===========================================================================
def run_feature(model, variants=("G0", "G1", "G2", "P"), pids=None):
    import gc
    import random
    np.random.seed(SEED)
    random.seed(SEED)
    if model != "nb":
        import tensorflow as tf
        tf.random.set_seed(SEED)
    data = load_all(mode="mean")
    done = done_set(model)
    for pid in (pids or sorted(data)):
        for variant in variants:
            if (variant, pid) in done:
                continue
            try:
                if variant == "P":
                    m, thr = run_personal(model, data[pid], pid)
                else:
                    m, thr = run_group_fold(model, data, pid, variant)
            except SkipDriver as e:
                log_skip(model, variant, pid, str(e), data[pid])
                continue
            append_row(model, {"model": model, "variant": variant, "participant": pid,
                               "threshold": thr, **m})
            logging.info(f"{model} {variant} P{pid:03d}: F1={m['f1']:.3f} "
                         f"MCC={m['mcc']:.3f} degenerate={m['degenerate']}")
            gc.collect()
    summarise(model)


def run_sequence(model, variants=("G0", "G1", "G3", "P"), pids=None):
    import gc
    import random
    np.random.seed(SEED)
    random.seed(SEED)
    tf.random.set_seed(SEED)
    data = load_all(mode="seq", downsample=SETTINGS[model]["downsample"])
    done = done_set(model)
    for pid in (pids or sorted(data)):
        for variant in variants:
            check = "G3_adabn" if variant == "G3" else variant
            if (check, pid) in done:
                continue
            try:
                res = personal(model, data[pid], pid) if variant == "P" \
                    else group_fold(model, data, pid, variant)
            except SkipDriver as e:
                log_skip(model, variant, pid, str(e), data[pid])
                tf.keras.backend.clear_session()
                continue
            for name, m, thr in res:
                append_row(model, {"model": model, "variant": name, "participant": pid,
                                   "threshold": thr, **m})
                logging.info(f"{model} {name} P{pid:03d}: F1={m['f1']:.3f} "
                             f"MCC={m['mcc']:.3f} degenerate={m['degenerate']}")
            gc.collect()
    summarise(model)
