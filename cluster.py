"""
Module D — ICM Quality & Recall Forecasting (Per-UC one-step ahead)
-------------------------------------------------------------------
Forecast next-campaign ICM recall% and FM% per UC using feature-based
time series models (lags/rolls/trends). Optionally tries ARIMA/XGBoost
if installed and picks the best model per UC.

Inputs (in --data_dir):
  - icm_clusters.csv   (required)
  - uc_history.csv     (optional: merges keys for town/uc/timestamps)

Expected shared keys:
  ["campaign","campaign_date","town","uc_name","uc_code"]

Outputs (in --out_dir):
  - eda_* charts (lines, hist, scatter, heatmap)
  - forecasts_recall.csv, forecasts_fm.csv  (next round per UC)
  - metrics_recall.txt, metrics_fm.txt      (RMSE/MAPE macro, per-UC rows)
  - feature_importance_*.csv/png (when tree model selected)
  - per-UC line charts with actual vs fitted (last split) if available

Run (defaults use your Windows paths):
    python module_d_icm_quality_forecast.py

Or override:
    python module_d_icm_quality_forecast.py ^
      --data_dir "C:\\Users\\WHO-SINDH\\Downloads\\ml\\data_dir" ^
      --out_dir  "C:\\Users\\WHO-SINDH\\Downloads\\ml\\reports_d"
"""

from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path

# Headless plots (no Tk)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# Optional models (graceful fallback if not installed)
try:
    from xgboost import XGBRegressor  # type: ignore[reportMissingImports]
    HAS_XGB = True
except Exception:
    HAS_XGB = False
    XGBRegressor = None  # type: ignore

try:
    import statsmodels.api as sm  # ARIMA
    HAS_SM = True
except Exception:
    HAS_SM = False
    sm = None  # type: ignore

# ------------------ Defaults (edit if needed) ------------------
DEFAULT_DATA_DIR = Path(r"C:\Users\WHO-SINDH\Downloads\ML\data_dir")
DEFAULT_OUT_DIR  = Path(r"C:\Users\WHO-SINDH\Downloads\ML\reports_d")
# ---------------------------------------------------------------

REQ_KEYS = ["campaign","campaign_date","town","uc_name","uc_code"]

# ============================ Utils ============================
def coerce_numeric(x):
    if pd.isna(x): return np.nan
    if isinstance(x, (int, float)): return float(x)
    s = str(x).replace("%","").replace(",","").strip()
    if s == "": return np.nan
    try: return float(s)
    except: return np.nan

def ensure_numeric(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if c.endswith("_pct") or c.startswith(("icm_","clusters_","hh_","still_","afghan_","madrassa_","school_")):
            df[c] = df[c].apply(coerce_numeric)
    return df

def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists(): return pd.DataFrame()
    head = pd.read_csv(path, nrows=0)
    parse_dates = ["campaign_date"] if "campaign_date" in head.columns else None
    return pd.read_csv(path, parse_dates=parse_dates, dayfirst=True)

def add_lags_rolls(df: pd.DataFrame, group: str, cols: list[str]) -> pd.DataFrame:
    df = df.sort_values([group, "campaign_date"]).copy()
    for col in cols:
        if col not in df.columns: 
            continue
        for k in (1,2,3):
            df[f"{col}_lag{k}"] = df.groupby(group)[col].shift(k)
        # rolling means 2 & 3; change from t-1
        df[f"{col}_roll2"] = df.groupby(group)[col].transform(lambda s: s.rolling(2, min_periods=1).mean())
        df[f"{col}_roll3"] = df.groupby(group)[col].transform(lambda s: s.rolling(3, min_periods=1).mean())
        df[f"{col}_chg"]   = df.groupby(group)[col].diff(1)
    return df

def month_dt(s): 
    try: return pd.to_datetime(s, errors="coerce").dt.month
    except: return pd.NA

def quarter_dt(s):
    try: return pd.to_datetime(s, errors="coerce").dt.quarter
    except: return pd.NA

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def mape_safe(y_true, y_pred):
    # Clip tiny truths to avoid division explosions
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    y_true_clip = np.clip(y_true, 1e-6, None)
    return float(mean_absolute_percentage_error(y_true_clip, y_pred))

# ============================ EDA ==============================
def eda_pack(df: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Line trends (overall)
    for col in ["icm_recall_pct","icm_fm_pct"]:
        if col in df.columns:
            tmp = df.groupby("campaign_date")[col].mean().sort_index()
            fig, ax = plt.subplots()
            ax.plot(tmp.index, tmp.values, marker="o")
            ax.set_title(f"Average {col} over time")
            ax.set_xlabel("Campaign Date"); ax.set_ylabel(col)
            ax.grid(True); fig.autofmt_xdate()
            fig.savefig(out_dir / f"eda_line_{col}.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    # Histograms
    for col in ["icm_recall_pct","icm_fm_pct","icm_ops_failures","icm_na","icm_guest_pct"]:
        if col in df.columns:
            fig, ax = plt.subplots(); ax.hist(df[col].dropna(), bins=20)
            ax.set_title(f"Histogram — {col}"); ax.set_xlabel(col); ax.set_ylabel("Count")
            fig.savefig(out_dir / f"eda_hist_{col}.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    # Scatter vs failures/NA
    if "icm_ops_failures" in df.columns and "icm_recall_pct" in df.columns:
        fig, ax = plt.subplots()
        ax.scatter(df["icm_ops_failures"], df["icm_recall_pct"], s=12)
        ax.set_title("Recall% vs ICM Ops Failures"); ax.set_xlabel("ICM Ops Failures"); ax.set_ylabel("ICM Recall %")
        fig.savefig(out_dir / "eda_scatter_recall_vs_opsfail.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    if "icm_na" in df.columns and "icm_recall_pct" in df.columns:
        fig, ax = plt.subplots()
        ax.scatter(df["icm_na"], df["icm_recall_pct"], s=12)
        ax.set_title("Recall% vs ICM NA"); ax.set_xlabel("ICM NA"); ax.set_ylabel("ICM Recall %")
        fig.savefig(out_dir / "eda_scatter_recall_vs_na.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    # Heatmap on engineered features
    cols = [c for c in df.columns if (c.endswith("_pct") or c.endswith("_lag1") or c.endswith("_lag2") or
                                      c.endswith("_lag3") or c.endswith("_roll2") or c.endswith("_roll3") or c.endswith("_chg"))]
    use = df[cols].select_dtypes(include=[np.number]).dropna(axis=1, how="all")
    if use.shape[1] > 1:
        corr = use.corr().fillna(0.0)
        fig, ax = plt.subplots(figsize=(11, 9))
        im = ax.imshow(corr.values, vmin=-1, vmax=1); ax.figure.colorbar(im, ax=ax)
        ax.set_xticks(range(len(corr.columns))); ax.set_xticklabels(corr.columns, rotation=90)
        ax.set_yticks(range(len(corr.index)));  ax.set_yticklabels(corr.index)
        ax.set_title("Correlation Heatmap (engineered features)")
        fig.tight_layout(); fig.savefig(out_dir / "eda_heatmap_features.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# =============== Data prep & feature engineering ===============
def load_and_prepare(data_dir: Path) -> pd.DataFrame:
    icm = read_csv_if_exists(data_dir / "icm_clusters.csv")
    if icm.empty:
        print("❌ icm_clusters.csv not found or empty."); sys.exit(1)

    # optional merge to carry town/uc metadata if missing
    uc = read_csv_if_exists(data_dir / "uc_history.csv")

    for df in (icm, uc):
        if not df.empty and "campaign_date" in df.columns:
            df["campaign_date"] = pd.to_datetime(df["campaign_date"], errors="coerce")

    icm = ensure_numeric(icm)
    if not uc.empty: uc = ensure_numeric(uc)

    # Guarantee REQ_KEYS present
    for key in REQ_KEYS:
        if key not in icm.columns and (not uc.empty and key in uc.columns):
            icm = icm.merge(uc[REQ_KEYS].drop_duplicates(), on=["campaign","campaign_date","uc_code"], how="left")

    # Seasonal indicators
    icm["campaign_month"] = month_dt(icm["campaign_date"])
    icm["campaign_quarter"] = quarter_dt(icm["campaign_date"])

    # Feature engineering: lags/rolls/deltas for key ICM metrics
    series_cols = [
        "icm_recall_pct","icm_fm_pct","icm_ops_failures","icm_na","icm_refusal",
        "icm_guest_pct","clusters_sampled"
    ]
    icm = add_lags_rolls(icm, "uc_code", series_cols)

    return icm.sort_values(["uc_code","campaign_date"]).reset_index(drop=True)

# ================ Modeling helpers (per-UC fit) ================
def fit_tree_stack(Xtr, ytr, Xte, yte, cat_cols, num_cols, model_name_prefix="rf_gb_xgb"):
    """
    Train RF & GB (and XGB if available). Return best model, its name, preds, and optional feature importances.
    """
    pre = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)],
        remainder="passthrough", verbose_feature_names_out=False
    )

    models = []
    models.append(("rf", RandomForestRegressor(
        n_estimators=800, max_depth=None, min_samples_leaf=1,
        random_state=42, n_jobs=-1
    )))
    models.append(("gbr", GradientBoostingRegressor(
        n_estimators=800, max_depth=3, learning_rate=0.05, random_state=42
    )))
    if HAS_XGB:
        models.append(("xgb", XGBRegressor(
            n_estimators=1200, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            random_state=42, tree_method="hist", n_jobs=-1
        )))

    best = None; best_name = None; best_rmse = np.inf; best_pred = None; best_pipe = None
    for name, base in models:
        pipe = Pipeline([("pre", pre), ("m", base)])
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        cur_rmse = rmse(yte, pred)
        if cur_rmse < best_rmse:
            best, best_name, best_rmse, best_pred, best_pipe = base, name, cur_rmse, pred, pipe

    # Try ARIMA as baseline if series is long enough
    arima_pred = None; arima_rmse = None
    if HAS_SM and len(ytr) >= 8:
        try:
            # Simple ARIMA(1,0,1) on the raw target (X ignored)
            mod = sm.tsa.ARIMA(ytr, order=(1,0,1))
            res = mod.fit()
            arima_pred = res.forecast(steps=len(yte))
            arima_rmse = rmse(yte, arima_pred)
            if arima_rmse < best_rmse:
                best, best_name, best_rmse, best_pred, best_pipe = res, "arima(1,0,1)", arima_rmse, np.array(arima_pred), None
        except Exception:
            pass

    # Compute MAPE too
    best_mape = mape_safe(yte, best_pred)

    # feature importance (for tree pipelines)
    fi = None
    if best_pipe is not None and best_name in ("rf","gbr","xgb"):
        try:
            pre = best_pipe.named_steps["pre"]
            ohe = pre.named_transformers_["cat"]
            all_names = list(ohe.get_feature_names_out(cat_cols)) + num_cols
            if best_name == "rf":
                importances = best_pipe.named_steps["m"].feature_importances_
            elif best_name == "gbr":
                importances = best_pipe.named_steps["m"].feature_importances_
            else: # xgb
                importances = best_pipe.named_steps["m"].feature_importances_
            fi = pd.DataFrame({"feature": all_names, "importance": importances}).sort_values("importance", ascending=False)
        except Exception:
            fi = None

    return best_pipe if best_pipe is not None else best, best_name, best_pred, best_rmse, best_mape, fi

def rolling_time_split(g: pd.DataFrame, min_train=6, test_horizon=1):
    """
    For a UC group, create a single chronological split:
    - train: all but last test_horizon rows (with at least min_train rows)
    - test : last test_horizon rows
    """
    if len(g) < min_train + test_horizon:
        return None
    g = g.sort_values("campaign_date")
    tr = g.iloc[:-test_horizon]
    te = g.iloc[-test_horizon:]
    return tr, te

# ============================== Main ===========================
def main(data_dir: Path, out_dir: Path):
    print(f"🔍 Data dir: {data_dir}")
    print(f"📂 Out dir : {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_prepare(data_dir)

    # --- EDA ---
    try:
        eda_pack(df, out_dir)
    except Exception as e:
        warnings.warn(f"EDA skipped: {e}")

    # Targets to forecast next round (one-step ahead)
    targets = {
        "recall":  "icm_recall_pct",
        "fm":      "icm_fm_pct"
    }

    # Feature sets
    cat_cols = ["town","campaign_month","campaign_quarter"]
    # Use only engineered lag/roll/trend numeric predictors + contemporaneous ops signals
    base_signal = ["icm_ops_failures","icm_na","icm_refusal","icm_guest_pct","clusters_sampled"]
    lag_feats = []
    for col in targets.values():
        lag_feats += [f"{col}_lag{k}" for k in (1,2,3)] + [f"{col}_roll2", f"{col}_roll3", f"{col}_chg"]
    for col in base_signal:
        lag_feats += [f"{col}_lag{k}" for k in (1,2,3)] + [f"{col}_roll2", f"{col}_roll3", f"{col}_chg"]

    num_cols = [c for c in df.columns if c in set(lag_feats)]

    # Containers for outputs
    for key in targets.keys():
        (out_dir / f"per_uc_plots_{key}").mkdir(parents=True, exist_ok=True)

    # Train per-UC models & forecast next value
    all_rows = []
    metrics_rows_recall, metrics_rows_fm = [], []

    for uc, g in df.groupby("uc_code"):
        g = g.dropna(subset=["campaign_date"]).sort_values("campaign_date").copy()
        if len(g) < 7:
            continue  # too short for meaningful lags

        # Common design matrices for this UC
        X_all = g[cat_cols + num_cols].fillna(0)
        season_cols_ok = ["campaign_month","campaign_quarter"]
        # For each target, define y and perform one-step-ahead split within UC
        for tag, tgt_col in targets.items():
            if tgt_col not in g.columns: 
                continue
            y_all = g[tgt_col].astype(float)

            split = rolling_time_split(g, min_train=6, test_horizon=1)
            if split is None:
                continue
            tr, te = split
            Xtr = X_all.loc[tr.index]; ytr = y_all.loc[tr.index]
            Xte = X_all.loc[te.index]; yte = y_all.loc[te.index]

            model, name, yhat, s_rmse, s_mape, fi = fit_tree_stack(
                Xtr[cat_cols + num_cols], ytr, Xte[cat_cols + num_cols], yte,
                cat_cols=cat_cols, num_cols=num_cols, model_name_prefix=f"{uc}_{tag}"
            )

            # Forecast next step (t+1) using latest row features
            # Use the last available row as "current state" predictors
            X_latest = X_all.iloc[[-1]][cat_cols + num_cols].fillna(0)
            if isinstance(model, Pipeline):
                y_next = float(model.predict(X_latest)[0])
            elif HAS_SM and name.startswith("arima"):
                # ARIMA one-step beyond end of y_all
                try:
                    mod = sm.tsa.ARIMA(y_all, order=(1,0,1)); res = mod.fit()
                    y_next = float(res.forecast(steps=1)[0])
                except Exception:
                    y_next = float(y_all.iloc[-1])  # fallback
            else:
                y_next = float(y_all.iloc[-1])  # fallback

            # Save per-UC small plot (last train/test window)
            try:
                fig, ax = plt.subplots()
                ax.plot(tr["campaign_date"], ytr, label="Train", marker="o")
                ax.plot(te["campaign_date"], yte, label="Test True", marker="o")
                ax.plot(te["campaign_date"], yhat, label="Test Pred", marker="x")
                ax.set_title(f"{tag.upper()} — UC {uc} ({name})  RMSE={s_rmse:.2f}, MAPE={s_mape:.2%}")
                ax.legend(); ax.grid(True); fig.autofmt_xdate()
                fig.savefig(out_dir / f"per_uc_plots_{tag}" / f"{uc}.png", dpi=160, bbox_inches="tight")
                plt.close(fig)
            except Exception:
                pass

            # Record forecast row
            all_rows.append({
                "target": tag,
                "uc_code": uc,
                "uc_name": g["uc_name"].iloc[-1] if "uc_name" in g.columns else "",
                "town": g["town"].iloc[-1] if "town" in g.columns else "",
                "last_campaign": str(g["campaign"].iloc[-1]) if "campaign" in g.columns else "",
                "last_date": g["campaign_date"].iloc[-1],
                "model": name,
                "test_rmse": s_rmse,
                "test_mape": s_mape,
                "forecast_next": y_next
            })

            # Append to metrics list
            row_for_metrics = {
                "uc_code": uc, "model": name, "rmse": s_rmse, "mape": s_mape
            }
            if tag == "recall":
                metrics_rows_recall.append(row_for_metrics)
            else:
                metrics_rows_fm.append(row_for_metrics)

            # Feature importance files (per target, overall; keep last best)
            if fi is not None and not fi.empty:
                fi.to_csv(out_dir / f"feature_importance_{tag}.csv", index=False)
                # quick top 20 plot
                top = fi.head(20)
                fig, ax = plt.subplots(figsize=(10, max(4, 0.35*len(top))))
                ax.barh(range(len(top))[::-1], top["importance"].values[::-1])
                ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels(top["feature"].values[::-1])
                ax.set_title(f"Top Feature Importances — {tag.upper()}"); ax.set_xlabel("Importance")
                fig.tight_layout(); fig.savefig(out_dir / f"feature_importance_{tag}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # Consolidate outputs
    all_df = pd.DataFrame(all_rows)
    if not all_df.empty:
        # Export per target
        for tag in targets.keys():
            sub = all_df[all_df["target"]==tag].copy()
            sub = sub.sort_values(["forecast_next"], ascending=False)
            sub.to_csv(out_dir / f"forecasts_{tag}.csv", index=False)

    # Write macro metrics
    def write_metrics(file_name: str, rows: list[dict]):
        if not rows:
            (out_dir / file_name).write_text("No UC had sufficient history for evaluation.", encoding="utf-8")
            return
        mdf = pd.DataFrame(rows)
        macro_rmse = mdf["rmse"].mean()
        macro_mape = mdf["mape"].mean()
        text = [f"Macro RMSE: {macro_rmse:.3f}", f"Macro MAPE: {macro_mape:.2%}", "", "Per-UC:"]
        for _, r in mdf.sort_values("rmse").iterrows():
            text.append(f"- {r['uc_code']}: RMSE={r['rmse']:.3f}, MAPE={r['mape']:.2%}, model={r['model']}")
        (out_dir / file_name).write_text("\n".join(text), encoding="utf-8")

    write_metrics("metrics_recall.txt", metrics_rows_recall)
    write_metrics("metrics_fm.txt", metrics_rows_fm)

    print("📦 Done. See:")
    print("  - forecasts_recall.csv, forecasts_fm.csv")
    print("  - metrics_recall.txt, metrics_fm.txt")
    print("  - EDA charts and per_uc_plots_* folders")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--out_dir",  type=str, default=str(DEFAULT_OUT_DIR))

    if any(a in sys.argv for a in ["-h","--help"]):
        parser = argparse.ArgumentParser()
        parser.add_argument("--data_dir", type=str, required=True)
        parser.add_argument("--out_dir",  type=str, required=True)
        args = parser.parse_args()
    else:
        args = parser.parse_args()

    main(Path(args.data_dir), Path(args.out_dir))
