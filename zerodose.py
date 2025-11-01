# pyright: reportMissingImports=false
"""
Zero-Dose (ZD) Prediction — Robust EDA + Safe CV/Calibration + Flexible Labels
-------------------------------------------------------------------------------
Goal: Predict whether the *next* round for a UC will have a high ZD gap rate.

Inputs (in --data_dir):
  - zd_summary.csv   (REQUIRED): zd_recorded, zd_covered, keys like uc_code, campaign_date
  - uc_history.csv   (optional): hh_coverage_pct, same_day_pct, still_na/refusal, school/madrassa, afghan, town, etc.
  - icm_clusters.csv (optional): icm_recall_pct, icm_fm_pct, icm_ops_failures, icm_na/refusal, clusters_sampled, etc.

Merge keys (best effort): ["campaign","campaign_date","town","uc_name","uc_code"]
If town is missing after merge, we backfill by uc_code.

Outputs (in --out_dir):
  - EDA charts (bar/pie/box/line/heatmap + risk histogram)
  - metrics_zd.txt
  - predictions_zd.csv        (latest per-UC)
  - shortlist_within_uc.csv   (if school/madrassa columns exist)
  - feature_importance_zd.{csv,png}
  - model_zd.pkl

Examples:
  python zerodose.py --data_dir "C:\\Users\\WHO-SINDH\\Downloads\\ml\\data_dir" ^
                     --out_dir  "C:\\Users\\WHO-SINDH\\Downloads\\ml\\reports_e" ^
                     --label_mode quantile --quantile 0.75

  python zerodose.py --label_mode threshold --gap_rate_high 0.12 --top_k 15
"""

from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path

# --- Headless plotting (avoid Tk errors in VS Code) ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve, confusion_matrix
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
import joblib

# Optional XGBoost — use if installed
try:
    from xgboost import XGBClassifier  # type: ignore
    HAS_XGB = True
except Exception:
    HAS_XGB = False
    XGBClassifier = None  # type: ignore

# ------------------ Defaults ------------------
DEFAULT_DATA_DIR = Path(r"C:\Users\WHO-SINDH\Downloads\ml\data_dir")
DEFAULT_OUT_DIR  = Path(r"C:\Users\WHO-SINDH\Downloads\ml\reports_e")
GAP_RATE_HIGH_DEFAULT = 0.15
LABEL_MODES = ("threshold", "quantile")
# ----------------------------------------------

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
        if (c.endswith("_pct")
            or c.startswith(("hh_","still_","icm_","zd_","afghan_","madrassa_","school_","lock_","o_o_","approach"))):
            df[c] = df[c].apply(coerce_numeric)
    return df

def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists(): return pd.DataFrame()
    head = pd.read_csv(path, nrows=0)
    parse_dates = ["campaign_date"] if "campaign_date" in head.columns else None
    return pd.read_csv(path, parse_dates=parse_dates, dayfirst=True)

def add_lag(df: pd.DataFrame, group: str, cols: list[str], lag: int = 1) -> pd.DataFrame:
    df = df.sort_values([group, "campaign_date"]).copy()
    for col in cols:
        if col in df.columns:
            df[f"{col}_lag{lag}"] = df.groupby(group)[col].shift(lag)
    return df

def add_rolling(df: pd.DataFrame, group: str, cols: list[str], win: int = 2) -> pd.DataFrame:
    df = df.sort_values([group, "campaign_date"]).copy()
    for col in cols:
        if col in df.columns:
            df[f"{col}_roll{win}"] = df.groupby(group)[col].transform(lambda s: s.rolling(win, min_periods=1).mean())
            df[f"{col}_chg"] = df.groupby(group)[col].diff(1)
    return df

def month_dt(s): 
    try: return pd.to_datetime(s, errors="coerce").dt.month
    except: return pd.NA

def quarter_dt(s):
    try: return pd.to_datetime(s, errors="coerce").dt.quarter
    except: return pd.NA

def _has_both_classes(y) -> bool:
    y = np.asarray(y)
    return (y == 0).any() and (y == 1).any()

def auto_best_threshold_combo(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    def best_thr_f1(y_t, y_p):
        if y_t.sum() == 0: return float(np.percentile(y_p, 80))
        p, r, t = precision_recall_curve(y_t, y_p)
        if len(t) == 0: return 0.5
        f1 = (2*p[:-1]*r[:-1])/(p[:-1]+r[:-1]+1e-12)
        return float(t[int(np.argmax(f1))])
    def best_thr_f2(y_t, y_p):
        if y_t.sum() == 0: return float(np.percentile(y_p, 75))
        p, r, t = precision_recall_curve(y_t, y_p)
        if len(t) == 0: return 0.5
        f2 = (5*p[:-1]*r[:-1])/(4*p[:-1]+r[:-1]+1e-12)
        return float(t[int(np.argmax(f2))])
    def best_thr_youden(y_t, y_p):
        if not _has_both_classes(y_t): return 0.5
        fpr, tpr, t = roc_curve(y_t, y_p); j = tpr - fpr
        return float(t[int(np.argmax(j))]) if len(t) else 0.5
    thr_candidates = [best_thr_f1(y_true, y_proba),
                      best_thr_f2(y_true, y_proba),
                      best_thr_youden(y_true, y_proba)]
    return float(np.median(thr_candidates))

def make_group_stratified_cv(X, y, groups, n_splits=3, max_tries=300, test_size=0.2, seed0=1234):
    rng = np.random.RandomState(seed0)
    splits = []; tries = 0
    if not _has_both_classes(y):
        warnings.warn("Dataset has a single class overall. CV will be limited.")
        return [next(GroupShuffleSplit(1, test_size=test_size, random_state=42).split(X, y, groups))]
    while len(splits) < n_splits and tries < max_tries:
        seed = int(rng.randint(0, 10_000_000))
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, te = next(gss.split(X, y, groups=groups))
        y_tr, y_te = y.iloc[tr], y.iloc[te]
        if _has_both_classes(y_tr) and _has_both_classes(y_te):
            splits.append((tr, te))
        tries += 1
    if len(splits) < n_splits:
        warnings.warn(f"Could only build {len(splits)} valid CV split(s). Proceeding with fewer folds.")
        if not splits:
            splits = [next(GroupShuffleSplit(1, test_size=test_size, random_state=42).split(X, y, groups))]
    return splits

def make_group_cal_split(X, y, groups, max_tries=300, test_size=0.2, seed0=9876):
    rng = np.random.RandomState(seed0)
    tries = 0
    if not _has_both_classes(y):
        return None
    while tries < max_tries:
        seed = int(rng.randint(0, 10_000_000))
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, cal = next(gss.split(X, y, groups=groups))
        y_tr, y_cal = y.iloc[tr], y.iloc[cal]
        if _has_both_classes(y_tr) and _has_both_classes(y_cal):
            return tr, cal
        tries += 1
    return None

# ============================ EDA ==============================
def eda_pack(df: pd.DataFrame, out_dir: Path, target_col: str, rate_col: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    nrows = df.shape[0]

    # Choose geography column with fallback
    geo_col = None
    if "town" in df.columns and df["town"].notna().any():
        geo_col = "town"
    elif "uc_name" in df.columns:
        geo_col = "uc_name"

    # BAR: share of positives by town/UC (Top 20)
    if geo_col and target_col in df.columns and nrows > 0:
        grp = df.groupby(geo_col)[target_col].mean().sort_values(ascending=False)
        if len(grp) > 0:
            top = grp.head(20)
            fig, ax = plt.subplots(figsize=(10, max(4, 0.35*len(top))))
            ax.barh(range(len(top))[::-1], top.values[::-1])
            ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels(top.index[::-1])
            ax.set_xlabel(f"Share of {target_col}=1")
            ax.set_title(f"{target_col} by {geo_col} (Top {min(20,len(top))})")
            fig.tight_layout(); fig.savefig(out_dir / f"eda_{target_col}_bar_{geo_col}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # PIE: class balance
    if target_col in df.columns and nrows > 0:
        counts = df[target_col].value_counts().reindex([0,1]).fillna(0).astype(int)
        fig, ax = plt.subplots(); ax.pie(counts, labels=["No","Yes"], autopct="%1.1f%%")
        ax.set_title(f"{target_col}: class balance")
        fig.savefig(out_dir / f"eda_{target_col}_pie.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # BOX: rate by class
    if rate_col in df.columns and target_col in df.columns:
        fig, ax = plt.subplots()
        data = [df.loc[df[target_col]==0, rate_col].dropna(), df.loc[df[target_col]==1, rate_col].dropna()]
        ax.boxplot(data, positions=[1,2], widths=0.6)
        ax.set_xticks([1,2]); ax.set_xticklabels(["No","Yes"])
        ax.set_ylabel(rate_col); ax.set_title(f"{rate_col} by {target_col}")
        fig.savefig(out_dir / f"eda_{target_col}_box_{rate_col}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # LINE: average rate trend
    if "campaign_date" in df.columns and rate_col in df.columns and df["campaign_date"].notna().any():
        tmp2 = df.groupby("campaign_date")[rate_col].mean().sort_index()
        if len(tmp2) > 0:
            fig, ax = plt.subplots(); ax.plot(tmp2.index, tmp2.values, marker="o")
            ax.set_xlabel("Campaign Date"); ax.set_ylabel(f"Avg {rate_col}")
            ax.set_title(f"Trend of {rate_col}"); ax.grid(True); fig.autofmt_xdate()
            fig.savefig(out_dir / f"eda_{target_col}_line_{rate_col}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # If no positives (or empty), also bar plot of continuous rate by geo so something appears
    if geo_col and rate_col in df.columns and df[rate_col].notna().any():
        grp2 = df.groupby(geo_col)[rate_col].mean().sort_values(ascending=False)
        if len(grp2) > 0:
            top2 = grp2.head(20)
            fig, ax = plt.subplots(figsize=(10, max(4, 0.35*len(top2))))
            ax.barh(range(len(top2))[::-1], top2.values[::-1])
            ax.set_yticks(range(len(top2))[::-1]); ax.set_yticklabels(top2.index[::-1])
            ax.set_xlabel(f"Avg {rate_col}")
            ax.set_title(f"{rate_col} by {geo_col} (Top {min(20,len(top2))})")
            fig.tight_layout(); fig.savefig(out_dir / f"eda_{rate_col}_bar_{geo_col}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # HEATMAP: engineered numeric features
    cols = [c for c in df.columns if (c.endswith("_pct") or c.endswith("_lag1") or c.endswith("_lag2")
                                      or c.endswith("_roll2") or c.endswith("_roll3") or c.endswith("_chg")
                                      or c.endswith("_uc_mean"))]
    use = df[cols].select_dtypes(include=[np.number]).dropna(axis=1, how="all")
    if use.shape[1] > 1:
        corr = use.corr().fillna(0.0)
        fig, ax = plt.subplots(figsize=(11, 9)); im = ax.imshow(corr.values, vmin=-1, vmax=1)
        ax.figure.colorbar(im, ax=ax)
        ax.set_xticks(range(len(corr.columns))); ax.set_xticklabels(corr.columns, rotation=90)
        ax.set_yticks(range(len(corr.index)));  ax.set_yticklabels(corr.index)
        ax.set_title(f"Correlation Heatmap ({target_col})")
        fig.tight_layout(); fig.savefig(out_dir / f"eda_{target_col}_heatmap.png", dpi=170, bbox_inches="tight"); plt.close(fig)

def plot_risk_hist(y_proba, out_file: Path):
    fig, ax = plt.subplots(); ax.hist(y_proba, bins=20)
    ax.set_xlabel("Predicted risk"); ax.set_ylabel("Count"); ax.set_title("Risk Score Distribution")
    fig.savefig(out_file, dpi=170, bbox_inches="tight"); plt.close(fig)

# ============== Data prep & feature engineering ================
def build_table(data_dir: Path, label_mode: str, gap_rate_high: float, quantile: float) -> pd.DataFrame:
    uc  = read_csv_if_exists(data_dir / "uc_history.csv")
    zd  = read_csv_if_exists(data_dir / "zd_summary.csv")
    icm = read_csv_if_exists(data_dir / "icm_clusters.csv")

    if zd.empty:
        print("❌ zd_summary.csv not found or empty."); sys.exit(1)

    for df in (uc, zd, icm):
        if not df.empty and "campaign_date" in df.columns:
            df["campaign_date"] = pd.to_datetime(df["campaign_date"], errors="coerce")

    uc, zd, icm = ensure_numeric(uc), ensure_numeric(zd), ensure_numeric(icm)

    # Merge minimal UC metadata to ZD (best effort)
    if not uc.empty:
        zd = zd.merge(
            uc[[k for k in REQ_KEYS if k in uc.columns]].drop_duplicates(),
            on=[k for k in ["campaign","campaign_date","uc_code"] if k in zd.columns and k in uc.columns],
            how="left"
        )

    # Build ZD rates & next label base
    zd["zd_gap"] = (zd.get("zd_recorded", 0) - zd.get("zd_covered", 0)).clip(lower=0)
    zd["zd_gap_rate"] = zd["zd_gap"] / np.where(zd.get("zd_recorded", 0).fillna(0)>0, zd["zd_recorded"], 1)
    zd = zd.sort_values(["uc_code","campaign_date"]).copy()
    zd["zd_gap_rate_next"] = zd.groupby("uc_code")["zd_gap_rate"].shift(-1)

    # Create label
    if label_mode == "threshold":
        zd["high_zd_next"] = (zd["zd_gap_rate_next"] >= gap_rate_high).astype("float")
    else:
        q = zd["zd_gap_rate_next"].quantile(quantile)
        zd["high_zd_next"] = (zd["zd_gap_rate_next"] >= q).astype("float")

    # Merge UC & ICM measures
    df = zd.copy()
    if not uc.empty:
        keep_uc = REQ_KEYS + [c for c in uc.columns if c not in REQ_KEYS]
        df = df.merge(uc[keep_uc], on=[k for k in REQ_KEYS if k in df.columns and k in uc.columns],
                      how="left", suffixes=("", "_uc"))
    if not icm.empty and all(k in icm.columns for k in REQ_KEYS):
        keep_icm = REQ_KEYS + [c for c in icm.columns if c not in REQ_KEYS]
        df = df.merge(icm[keep_icm], on=REQ_KEYS, how="left", suffixes=("", "_icm"))

    # Fallback: if town missing, backfill from uc by uc_code
    if ("town" not in df.columns or df["town"].isna().all()) and not uc.empty:
        if "uc_code" in uc.columns and "town" in uc.columns:
            df = df.drop(columns=["town"], errors="ignore").merge(
                uc[["uc_code","town"]].drop_duplicates(), on="uc_code", how="left"
            )

    # Derived rates
    if "hh_target" in df.columns and df["hh_target"].notna().any():
        df["refusal_rate"] = df.get("still_refusal", 0) / df["hh_target"]
        df["na_rate"]      = df.get("still_na", 0) / df["hh_target"]

    # Seasonality + baselines
    df["campaign_month"]   = month_dt(df["campaign_date"])
    df["campaign_quarter"] = quarter_dt(df["campaign_date"])
    for col in ["zd_gap_rate","refusal_rate","na_rate","hh_coverage_pct"]:
        if col in df.columns:
            df[f"{col}_uc_mean"] = df.groupby("uc_code")[col].transform("mean")

    # Lags & rolling/trend for key signals
    lag_cols = [
        "zd_gap_rate","hh_coverage_pct","admin_coverage_pct","same_day_pct",
        "refusal_rate","na_rate",
        "school_target","school_coverage","madrassa_target","madrassa_coverage",
        "afghan_target","afghan_coverage",
        "icm_recall_pct","icm_fm_pct","icm_ops_failures","icm_na","icm_refusal",
        "icm_guest_pct","clusters_sampled"
    ]
    present = [c for c in lag_cols if c in df.columns]
    df = add_lag(df, "uc_code", present, lag=1)
    df = add_lag(df, "uc_code", present, lag=2)
    df = add_rolling(df, "uc_code", [c for c in ["zd_gap_rate","hh_coverage_pct","refusal_rate","na_rate",
                                                 "school_coverage","madrassa_coverage"] if c in df.columns], win=2)
    df = add_rolling(df, "uc_code", [c for c in ["zd_gap_rate","hh_coverage_pct"] if c in df.columns], win=3)

    # Remove last row per UC (no next label to learn from)
    idx_last = df.groupby("uc_code").tail(1).index
    df = df.drop(index=idx_last)

    return df

# ====================== Modeling & evaluation ===================
def train_zd(df: pd.DataFrame, out_dir: Path, top_k: int | None):
    out_dir.mkdir(parents=True, exist_ok=True)

    target = "high_zd_next"
    rate_col = "zd_gap_rate"
    eda_pack(df, out_dir, target_col=target, rate_col=rate_col)

    cat_features = [c for c in ["town","campaign_month","campaign_quarter"] if c in df.columns]
    num_features = [c for c in df.columns if (
        c.endswith("_lag1") or c.endswith("_lag2") or
        c.endswith("_roll2") or c.endswith("_roll3") or
        c.endswith("_chg")  or c.endswith("_uc_mean")
    )]

    X = df[cat_features + num_features].copy()
    X = X.fillna(0).infer_objects(copy=False)  # avoid FutureWarning
    y = df[target].astype(int).copy()
    groups = df["uc_code"]

    # Group-aware holdout; try to get both classes on each side
    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups=groups))
    if not (_has_both_classes(y.iloc[tr_idx]) and _has_both_classes(y.iloc[te_idx])):
        for seed in range(1000, 1150):
            tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(X, y, groups=groups))
            if _has_both_classes(y.iloc[tr_idx]) and _has_both_classes(y.iloc[te_idx]):
                break

    Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
    ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]
    groups_tr = groups.iloc[tr_idx]

    pre = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features)],
        remainder="passthrough", verbose_feature_names_out=False
    )

    rf = RandomForestClassifier(
        n_estimators=900, max_depth=None, class_weight="balanced_subsample",
        n_jobs=-1, random_state=42
    )
    rf_pipe = Pipeline([("pre", pre), ("clf", rf)])

    # Imbalance ratio for XGB
    pos = int(ytr.sum()); neg = int((ytr==0).sum())
    spw = float(neg / max(1, pos)) if pos > 0 else 1.0
    if HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=1200, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            reg_lambda=1.0, scale_pos_weight=spw,
            eval_metric="logloss", tree_method="hist",
            n_jobs=-1, random_state=42
        )
        xgb_pipe = Pipeline([("pre", pre), ("clf", xgb)])
    else:
        xgb_pipe = None

    params_rf = {
        "clf__n_estimators": [900, 1200, 1500],
        "clf__max_depth": [None, 10, 16, 22],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", "log2", None],
    }
    cv_splits = make_group_stratified_cv(Xtr, ytr, groups_tr, n_splits=3, test_size=0.2)

    tuner_rf = RandomizedSearchCV(
        rf_pipe, param_distributions=params_rf, n_iter=30,
        scoring="average_precision", cv=cv_splits,
        n_jobs=-1, verbose=1, random_state=42, error_score="raise"
    )
    print("🧠 Tuning RandomForest (ZD)...")
    tuner_rf.fit(Xtr, ytr)
    best_rf = tuner_rf.best_estimator_

    if HAS_XGB and xgb_pipe is not None:
        params_xgb = {
            "clf__n_estimators": [800, 1200, 1600],
            "clf__max_depth": [4, 5, 6],
            "clf__learning_rate": [0.03, 0.05, 0.07],
            "clf__subsample": [0.8, 0.9, 1.0],
            "clf__colsample_bytree": [0.8, 0.9, 1.0],
            "clf__reg_lambda": [0.5, 1.0, 1.5],
            "clf__scale_pos_weight": [spw*0.8, spw, spw*1.2],
        }
        tuner_xgb = RandomizedSearchCV(
            xgb_pipe, param_distributions=params_xgb, n_iter=35,
            scoring="average_precision", cv=cv_splits,
            n_jobs=-1, verbose=1, random_state=42, error_score="raise"
        )
        print("🧠 Tuning XGBoost (ZD)...")
        tuner_xgb.fit(Xtr, ytr)
        best_xgb = tuner_xgb.best_estimator_
    else:
        best_xgb = None

    # --------- SAFE CALIBRATION SPLIT ----------
    cal_pair = make_group_cal_split(Xtr, ytr, groups_tr, test_size=0.2)
    use_calibration = cal_pair is not None
    if use_calibration:
        tr2_idx, cal_idx = cal_pair
        Xtr2, Xcal = Xtr.iloc[tr2_idx], Xtr.iloc[cal_idx]
        ytr2, ycal = ytr.iloc[tr2_idx], ytr.iloc[cal_idx]
    else:
        warnings.warn("No valid calibration split with both classes. Skipping calibration.")
        Xtr2, ytr2 = Xtr, ytr

    best_rf.fit(Xtr2, ytr2)
    if use_calibration:
        rf_cal = CalibratedClassifierCV(best_rf, method="isotonic")
        rf_cal.fit(Xcal, ycal)
        model = rf_cal
    else:
        model = best_rf

    pre_for_names = best_rf.named_steps["pre"]

    if best_xgb is not None:
        best_xgb.fit(Xtr2, ytr2)
        if use_calibration:
            xgb_cal = CalibratedClassifierCV(best_xgb, method="isotonic")
            xgb_cal.fit(Xcal, ycal)

            class CalibratedSoftVote:
                def __init__(self, models): self.models = models
                def predict_proba(self, X):
                    ps = [m.predict_proba(X)[:,1] for m in self.models]
                    avg = np.mean(ps, axis=0)
                    return np.vstack([1-avg, avg]).T
                def fit(self, X, y): return self

            model = CalibratedSoftVote([model, xgb_cal])
        else:
            # quick comparison on first CV split
            if cv_splits:
                tr_cv, te_cv = cv_splits[0]
                X_val = Xtr.iloc[te_cv]; y_val = ytr.iloc[te_cv]
                proba_rf  = (best_rf.predict_proba(X_val)[:,1]  if hasattr(best_rf, "predict_proba") else np.zeros(len(y_val)))
                proba_xgb = (best_xgb.predict_proba(X_val)[:,1] if hasattr(best_xgb,"predict_proba") else np.zeros(len(y_val)))
                ap_rf  = average_precision_score(y_val, proba_rf)  if (y_val==1).any() else -1
                ap_xgb = average_precision_score(y_val, proba_xgb) if (y_val==1).any() else -1
                model = best_xgb if ap_xgb >= ap_rf else best_rf

    # Evaluate on holdout
    y_proba = model.predict_proba(Xte)[:,1]

    # Choose threshold:
    if top_k is not None and top_k > 0:
        # top-k by probability on the holdout set (deterministic threshold from kth largest)
        k = min(top_k, len(y_proba))
        thr = float(np.partition(y_proba, -k)[-k]) if k > 0 else 0.5
    else:
        thr = auto_best_threshold_combo(yte.to_numpy(), y_proba)

    y_pred = (y_proba >= thr).astype(int)
    if y_pred.sum()==0 and len(y_proba)>0:
        thr = float(np.percentile(y_proba, 85)); y_pred = (y_proba >= thr).astype(int)

    roc = roc_auc_score(yte, y_proba) if _has_both_classes(yte.to_numpy()) else float("nan")
    ap  = average_precision_score(yte, y_proba) if (yte==1).any() else float("nan")
    print(f"✅ ZD: PR-AUC={ap if not np.isnan(ap) else 'N/A'}, ROC-AUC={roc if not np.isnan(roc) else 'N/A'}, thr={thr:.3f}")

    (out_dir / "metrics_zd.txt").write_text(
        f"Average Precision (PR-AUC): {ap}\nROC-AUC: {roc}\nBest threshold: {thr:.3f}\n\n"
        + classification_report(yte, y_pred, digits=3, zero_division=0),
        encoding="utf-8"
    )

    # Plots
    def plot_roc_png(y_true, y_p, out_file: Path):
        if not _has_both_classes(y_true): return
        fpr, tpr, _ = roc_curve(y_true, y_p)
        fig, ax = plt.subplots(); ax.plot(fpr, tpr, label="ROC"); ax.plot([0,1],[0,1],"--", label="Chance")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC Curve"); ax.legend()
        fig.savefig(out_file, dpi=170, bbox_inches="tight"); plt.close(fig)
    def plot_pr_png(y_true, y_p, out_file: Path):
        if not (y_true==1).any(): return
        prec, rec, _ = precision_recall_curve(y_true, y_p)
        fig, ax = plt.subplots(); ax.plot(rec, prec, label="PR")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision–Recall Curve"); ax.legend()
        fig.savefig(out_file, dpi=170, bbox_inches="tight"); plt.close(fig)
    def plot_cm(y_true, y_hat, out_file: Path):
        cm = confusion_matrix(y_true, y_hat, labels=[0,1])
        fig, ax = plt.subplots(); im = ax.imshow(cm, interpolation="nearest"); ax.figure.colorbar(im, ax=ax)
        ax.set(xticks=np.arange(2), yticks=np.arange(2),
               xticklabels=["Pred 0","Pred 1"], yticklabels=["True 0","True 1"],
               ylabel="True", xlabel="Predicted", title="Confusion Matrix")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i,j]), ha="center", va="center")
        fig.tight_layout(); fig.savefig(out_file, dpi=170, bbox_inches="tight"); plt.close(fig)
    def plot_cal(y_true, y_p, out_file: Path, n_bins=10):
        if not _has_both_classes(y_true): return
        prob_true, prob_pred = calibration_curve(y_true, y_p, n_bins=n_bins, strategy="quantile")
        fig, ax = plt.subplots(); ax.plot(prob_pred, prob_true, marker="o", label="Model"); ax.plot([0,1],[0,1],"--", label="Perfect")
        ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency"); ax.set_title("Calibration Curve"); ax.legend()
        fig.savefig(out_file, dpi=170, bbox_inches="tight"); plt.close(fig)

    plot_roc_png(yte.to_numpy(), y_proba, out_dir / "roc_zd.png")
    plot_pr_png(yte.to_numpy(), y_proba, out_dir / "pr_zd.png")
    plot_cm(yte.to_numpy(), y_pred, out_dir / "cm_zd.png")
    plot_cal(yte.to_numpy(), y_proba, out_dir / "calibration_zd.png")
    plot_risk_hist(y_proba, out_dir / "risk_hist_zd.png")

    # Feature importances (RF path)
    try:
        ohe = pre_for_names.named_transformers_["cat"]
        all_names = list(ohe.get_feature_names_out(cat_features)) + num_features
        base_rf = best_rf.named_steps["clf"]
        if hasattr(base_rf, "feature_importances_"):
            importances = base_rf.feature_importances_
            if len(importances) == len(all_names):
                pd.DataFrame({"feature": all_names, "importance": importances}) \
                  .sort_values("importance", ascending=False) \
                  .to_csv(out_dir / "feature_importance_zd.csv", index=False)
                order = np.argsort(importances)[::-1][:20]
                names_top = np.array(all_names)[order]; vals_top = np.array(importances)[order]
                fig, ax = plt.subplots(figsize=(10, max(4, 0.35*len(names_top))))
                ax.barh(range(len(names_top))[::-1], vals_top[::-1])
                ax.set_yticks(range(len(names_top))[::-1]); ax.set_yticklabels(names_top[::-1])
                ax.set_xlabel("Importance"); ax.set_title("Top Feature Importances — ZD")
                fig.tight_layout(); fig.savefig(out_dir / "feature_importance_zd.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    except Exception as e:
        warnings.warn(f"Feature importance export failed: {e}")

    # Latest per-UC predictions
    latest = df.sort_values("campaign_date").groupby("uc_code", as_index=False).tail(1)
    latest_X = latest[cat_features + num_features].fillna(0).infer_objects(copy=False)
    latest_proba = model.predict_proba(latest_X)[:,1]
    latest["risk_score"] = latest_proba

    # Apply top_k to latest if requested (overrides learned threshold for flagging)
    if top_k is not None and top_k > 0 and len(latest) > 0:
        k = min(top_k, len(latest))
        thr_latest = float(np.partition(latest_proba, -k)[-k])
        latest["pred_high"] = (latest_proba >= thr_latest).astype(int)
    else:
        latest["pred_high"]  = (latest_proba >= thr).astype(int)

    latest_cols = ["campaign","town","uc_name","uc_code","risk_score","pred_high"]
    latest[[c for c in latest_cols if c in latest.columns]] \
        .sort_values("risk_score", ascending=False) \
        .to_csv(out_dir / "predictions_zd.csv", index=False)

    # Within-UC shortlists (if available)
    site_rows = []
    site_cols = {"school":("school_target","school_coverage"),
                 "madrassa":("madrassa_target","madrassa_coverage")}
    for kind, (t_col, c_col) in site_cols.items():
        if t_col in df.columns and c_col in df.columns:
            snap = latest.copy()
            snap[f"{kind}_gap"]  = (snap[t_col] - snap[c_col]).clip(lower=0)
            snap[f"{kind}_rate"] = snap[f"{kind}_gap"] / np.where(snap[t_col].fillna(0)>0, snap[t_col], 1)
            snap["target_kind"]  = kind
            keep = snap[snap["pred_high"]==1].copy()
            if not keep.empty:
                for _, r in keep.iterrows():
                    site_rows.append({
                        "uc_code": r.get("uc_code",""),
                        "uc_name": r.get("uc_name",""),
                        "town":    r.get("town",""),
                        "target_kind": kind,
                        "site_gap":  r[f"{kind}_gap"],
                        "site_gap_rate": r[f"{kind}_rate"],
                        "uc_risk_score": r["risk_score"]
                    })
    if site_rows:
        pd.DataFrame(site_rows) \
          .sort_values(["uc_risk_score","site_gap_rate","site_gap"], ascending=[False, False, False]) \
          .to_csv(out_dir / "shortlist_within_uc.csv", index=False)

    # Save model
    joblib.dump(model, out_dir / "model_zd.pkl")

# ============================== Main ===========================
def main(data_dir: Path, out_dir: Path, label_mode: str, gap_rate_high: float, quantile: float, top_k: int | None):
    print(f"🔍 Data dir: {data_dir}")
    print(f"📂 Out dir : {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_table(data_dir, label_mode=label_mode, gap_rate_high=gap_rate_high, quantile=quantile)
    print("Rows after build_table:", df.shape[0])
    if "town" in df.columns:
        print("Non-null towns:", df["town"].notna().sum(), "Unique towns:", df["town"].nunique())
    if "high_zd_next" in df.columns:
        print("Label counts:", df["high_zd_next"].value_counts(dropna=False).to_dict())
    if "uc_code" in df.columns:
        print("UCs with >=2 campaigns:", (df.groupby("uc_code")["campaign_date"].nunique()>=2).sum())
    train_zd(df, out_dir, top_k=top_k)
    print("📦 Done. See outputs in:", out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR), help="Folder with CSVs")
    parser.add_argument("--out_dir",  type=str, default=str(DEFAULT_OUT_DIR),  help="Folder for outputs")
    parser.add_argument("--label_mode", type=str, choices=LABEL_MODES, default="threshold",
                        help="'threshold' uses --gap_rate_high; 'quantile' uses --quantile")
    parser.add_argument("--gap_rate_high", type=float, default=GAP_RATE_HIGH_DEFAULT, help="Threshold for high ZD next")
    parser.add_argument("--quantile", type=float, default=0.75, help="Quantile for label if label_mode=quantile")
    parser.add_argument("--top_k", type=int, default=None, help="Flag top-K UCs as high-risk on outputs (optional)")
    args = parser.parse_args()

    main(Path(args.data_dir), Path(args.out_dir),
         label_mode=args.label_mode,
         gap_rate_high=float(args.gap_rate_high),
         quantile=float(args.quantile),
         top_k=(None if args.top_k in (None, 0) else int(args.top_k)))
