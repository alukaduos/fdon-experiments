"""Task 2: unified real-world data loader.

All 8 models share this loader for a FAIR efficiency comparison.
Config: lookback=48, label=24 (TSL decoder concept, unused by FDON/Seq2Seq),
        target/horizon=48.  Univariate forecasting (single target column).

Datasets (all under case3_realworld/long_term_forecast):
  sunspot       -> OT column (sunspot number)
  traffic       -> first sensor column "0"  (862 sensors total)
  ETTh1         -> OT column
  exchange_rate -> OT column
"""
import os
import numpy as np
import pandas as pd

ROOT = r"F:\PythonProject_DON\case3_realworld\long_term_forecast"

LOOKBACK = 48
HORIZON = 48

# dataset -> (csv path relative to ROOT, target column name, skiprows)
DATASETS = {
    "sunspot":       dict(path="sunspot/SN_m_tot_V2.0.csv", target="OT", skiprows=None),
    "traffic":       dict(path="traffic/traffic/traffic.csv", target="0", skiprows=None),
    "ETTh1":         dict(path="ETT_small/ETT-small/ETTh1.csv", target="OT", skiprows=None),
    "exchange_rate": dict(path="exchange_rate/exchange_rate/exchange_rate.csv", target="OT", skiprows=None),
    # --- new candidates (task 2b) ---
    "windspeed":     dict(path="windspeed/T1.csv", target="Wind Speed (m/s)", skiprows=None),
    "ETTh2":         dict(path="ETT_small/ETT-small/ETTh2.csv", target="OT", skiprows=None),
    "illness":       dict(path="illness/illness/national_illness.csv", target="% WEIGHTED ILI", skiprows=None),
}


def load_series(name):
    """Return the 1-D target series as float64 numpy array."""
    cfg = DATASETS[name]
    path = os.path.join(ROOT, cfg["path"])
    df = pd.read_csv(path)
    if cfg["target"] not in df.columns:
        # sunspot file has a weird 4-column header; fall back to positional col
        df.columns = [str(c).strip() for c in df.columns]
        if cfg["target"] not in df.columns:
            # treat as: last numeric column = value
            num_cols = df.select_dtypes(include=[np.number]).columns
            col = num_cols[-1] if len(num_cols) else df.columns[-1]
            return df[col].values.astype(np.float64)
    return df[cfg["target"]].values.astype(np.float64)


def standardize_split(series, train_ratio=0.7, val_ratio=0.1):
    """Fit scaler on train segment, transform all, then window.

    Returns dict with train/val/test (X, y) arrays (float32), plus the scaler.
    Splits are chronological (no shuffle across segments).
    """
    n = len(series)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_seg = series[:train_end]
    mean = train_seg.mean()
    std = train_seg.std()
    if std < 1e-8:
        std = 1.0
    z = (series - mean) / std

    def make_windows(seg_start, seg_len):
        nw = seg_len - LOOKBACK - HORIZON + 1
        X = np.empty((nw, LOOKBACK), dtype=np.float32)
        y = np.empty((nw, HORIZON), dtype=np.float32)
        for i in range(nw):
            s = seg_start + i
            X[i] = z[s:s + LOOKBACK]
            y[i] = z[s + LOOKBACK:s + LOOKBACK + HORIZON]
        return X, y

    train_X, train_y = make_windows(0, train_end)
    val_X, val_y = make_windows(train_end - LOOKBACK, val_end - train_end + LOOKBACK)
    test_X, test_y = make_windows(val_end - LOOKBACK, n - val_end + LOOKBACK)

    return dict(
        train=(train_X, train_y),
        val=(val_X, val_y),
        test=(test_X, test_y),
        scaler=(mean, std),
        n=len(series),
    )


def compute_metrics(pred, true):
    """Same metric convention as task 1: MSE, NMSE=MSE/std^2, NRMSE=RMSE/std."""
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    mae = np.mean(np.abs(pred - true))
    mse = np.mean((pred - true) ** 2)
    rmse = np.sqrt(mse)
    std = np.std(true)
    nmse = mse / (std ** 2)
    nrmse = rmse / std
    return mae, mse, rmse, nmse, nrmse


if __name__ == "__main__":
    for name in DATASETS:
        s = load_series(name)
        d = standardize_split(s)
        print(f"{name:14s} n={d['n']:6d} train={d['train'][0].shape} "
              f"val={d['val'][0].shape} test={d['test'][0].shape} "
              f"scaler=({d['scaler'][0]:.3f},{d['scaler'][1]:.3f})")
