# pyright: reportMissingImports=false
"""
Module A — UC-Level Performance Prediction (Step-by-step, robust)
-----------------------------------------------------------------
Goal
  Predict if a UC will be UNDERPERFORMING in the NEXT round.

Inputs (in --data_dir):
  - uc_history.csv  (REQUIRED)
      Must include at least:
        uc_code, campaign_date, hh_target, hh_coverage, hh_coverage_pct
      Optional but helpful:
        admin_coverage_pct, same_day_pct, still_na, still_refusal,
        lock_houses, o_o_houses, school_target/coverage,
        madrassa_target/coverage, afghan_target/coverage, town, uc_name
  - icm_clusters.csv (OPTIONAL)
  - zd_summary.csv   (OPTIONAL; not required for Module A)

Outputs (in --out_dir):
  - metrics.txt
  - predictions.csv  (latest per-UC prediction)
  - feature_importance.{csv,png}
  - model.pkl
  - EDA images:
      eda_bar_underperf_by_{geo}.png
      eda_pie_underperform_share.png
      eda_box_coverage_by_class.png
      eda_line_cov_trend.png
      eda_corr_heatmap.png
      roc_curve.png / pr_curve.png (if valid)
      confusion_matrix.png
      calibration_curve.png (if valid)
      risk_histogram.png

Run examples
------------
python module_a_uc_performance_step_by_step.py ^
  --data_dir "C://Users//WHO-SINDH//Downloads//ml//data_dir" ^
  --out_dir  "C://Users//WHO-SINDH//Downloads//ml//reports" ^
  --underperf_threshold 90

# Use top-25% worst coverage (quantile fallback) automatically if label has no 1s.
"""

from __future__ import annotations
import argparse, warnings
from pathlib import Path

# --- Headless plotting (avoid Tk errors on Windows/VS Code) ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve, confusion_matrix
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
import joblib

# Optional XGBoost
try:
    from xgboost import XGBClassifier  # type: ignore
    HAS_XGB = True
except Exception:
    HAS_XGB = False
    XGBClassifier = None  # type: ignore


# ============================ I/O Utils ============================

def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    head = pd.read_csv(path, nrows=0)
    parse_dates = ["campaign_date"] if "campaign_date" in head.columns else None
    return pd.read_csv(path, parse_dates=parse_dates, dayfirst=True)

def ensure_numeric(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    def coerce_numeric(x):
        if pd.isna(x): return np.nan
        if isinstance(x, (int, float)): return float(x)
        s = str(x).replace("%","").replace(",","").strip()
        if s == "": return np.nan
        try: return float(s)
        except: return np.nan
    for c in df.columns:
        if (c.endswith("_pct")
            or c.startswith(("hh_","still_","icm_","afghan_","madrassa_","school_","lock_","o_o_"))):
            df[c] = df[c].apply(coerce_numeric)
    return df


# =================== Vectorized FE (no groupby.apply) ===================

def add_lag(df: pd.DataFrame, group_col: str, cols, lag: int = 1) -> pd.DataFrame:
    df = df.sort_values([group_col, "campaign_date"]).copy()
    g = df.groupby(group_col, sort=False)
    for c in cols:
        if c in df.columns:
            df[f"{c}_lag{lag}"] = g[c].shift(lag)
    return df

def add_rolling(df: pd.DataFrame, group_col: str, cols, win: int = 2) -> pd.DataFrame:
    df = df.sort_values([group_col, "campaign_date"]).copy()
    g = df.groupby(group_col, sort=False)
    for c in cols:
        if c in df.columns:
            r = g[c].rolling(win, min_periods=1).mean()
            df[f"{c}_roll{win}"] = r.reset_index(level=0, drop=True)
            df[f"{c}_chg"] = g[c].diff(1)
    return df

def drop_first_row_per_uc(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["uc_code", "campaign_date"]).copy()
    mask = df.groupby("uc_code", sort=False).cumcount() > 0
    return df.loc[mask].copy()


# ============================ Helpers ============================

def _has_both_classes(y) -> bool:
    y = np.asarray(y)
    return (y == 0).any() and (y == 1).any()

def safe_holdout_split(X, y, groups, test_size=0.2):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    tr_idx, te_idx = next(gss.split(X, y, groups=groups))
    if not (_has_both_classes(y.iloc[tr_idx]) and _has_both_classes(y.iloc[te_idx])):
        for seed in range(1000, 1150):
            tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(X, y, groups=groups))
            if _has_both_classes(y.iloc[tr_idx]) and _has_both_classes(y.iloc[te_idx]):
                break
    return tr_idx, te_idx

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

def auto_best_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    # Median of Youden/f1/f2 thresholds; fallbacks for single-class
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


# ================== Data Build & Labeling ==================

def build_table(data_dir: Path, underperf_threshold: float) -> pd.DataFrame:
    uc = read_csv_if_exists(data_dir / "uc_history.csv")
    icm = read_csv_if_exists(data_dir / "icm_clusters.csv")  # optional

    if uc.empty:
        raise FileNotFoundError("uc_history.csv not found or empty in --data_dir")

    # Dates & numerics
    if "campaign_date" in uc.columns:
        uc["campaign_date"] = pd.to_datetime(uc["campaign_date"], errors="coerce")
    uc = ensure_numeric(uc)
    if not icm.empty and "campaign_date" in icm.columns:
        icm["campaign_date"] = pd.to_datetime(icm["campaign_date"], errors="coerce")
        icm = ensure_numeric(icm)

    # Compute coverage% if missing
    if "hh_coverage_pct" not in uc.columns and {"hh_target","hh_coverage"}.issubset(uc.columns):
        uc["hh_coverage_pct"] = (uc["hh_coverage"] / uc["hh_target"].replace(0, np.nan))*100

    # Sort & build NEXT label: underperform next if next hh_coverage_pct < threshold
    uc = uc.sort_values(["uc_code","campaign_date"]).copy()
    uc["coverage_next"] = uc.groupby("uc_code")["hh_coverage_pct"].shift(-1)
    uc["underperform_next"] = (uc["coverage_next"] < underperf_threshold).astype(float)

    # Merge ICM if available on best-effort keys
    if not icm.empty:
        keys = [k for k in ["campaign","campaign_date","town","uc_name","uc_code"] if k in uc.columns and k in icm.columns]
        if keys:
            uc = uc.merge(icm.drop_duplicates(subset=keys), on=keys, how="left", suffixes=("", "_icm"))

    # Derived rates
    if "hh_target" in uc.columns and uc["hh_target"].notna().any():
        uc["refusal_rate"] = uc.get("still_refusal", 0) / uc["hh_target"]
        uc["na_rate"]      = uc.get("still_na", 0) / uc["hh_target"]

    # Seasonality
    if "campaign_date" in uc.columns:
        uc["campaign_month"]   = uc["campaign_date"].dt.month
        uc["campaign_quarter"] = uc["campaign_date"].dt.quarter

    # Baselines per UC
    for col in ["hh_coverage_pct","refusal_rate","na_rate"]:
        if col in uc.columns:
            uc[f"{col}_uc_mean"] = uc.groupby("uc_code")[col].transform("mean")

    # Lags & rolling
    lag_cols = [
        "hh_coverage_pct","admin_coverage_pct","same_day_pct",
        "refusal_rate","na_rate",
        "school_target","school_coverage","madrassa_target","madrassa_coverage",
        "afghan_target","afghan_coverage",
        "icm_recall_pct","icm_fm_pct","icm_ops_failures","icm_na","icm_refusal",
        "icm_guest_pct","clusters_sampled"
    ]
    present = [c for c in lag_cols if c in uc.columns]
    uc = add_lag(uc, "uc_code", present, lag=1)
    uc = add_lag(uc, "uc_code", present, lag=2)
    uc = add_rolling(uc, "uc_code",
                     [c for c in ["hh_coverage_pct","refusal_rate","na_rate",
                                  "school_coverage","madrassa_coverage"] if c in uc.columns],
                     win=2)
    uc = add_rolling(uc, "uc_code",
                     [c for c in ["hh_coverage_pct"] if c in uc.columns],
                     win=3)

    # Drop the last row per UC (no “next” label to learn from)
    uc = uc.groupby("uc_code", sort=False, group_keys=False).apply(lambda g: g.iloc[:-1] if len(g)>1 else g)

    return uc


# ============================ EDA ============================

def eda_pack(df: pd.DataFrame, out_dir: Path, target_col: str, cov_col: str):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Geo selection
    geo_col = "town" if "town" in df.columns and df["town"].notna().any() else (
              "uc_name" if "uc_name" in df.columns else None)

    # BAR: share underperforming by geo
    if geo_col is not None and target_col in df.columns and df.shape[0] > 0:
        grp = df.groupby(geo_col)[target_col].mean().sort_values(ascending=False)
        if len(grp) > 0:
            top = grp.head(20)
            fig, ax = plt.subplots(figsize=(10, max(4, 0.35*len(top))))
            ax.barh(range(len(top))[::-1], top.values[::-1])
            ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels(top.index[::-1])
            ax.set_xlabel(f"Share of {target_col}=1"); ax.set_title(f"{target_col} by {geo_col} (Top {min(20,len(top))})")
            fig.tight_layout(); fig.savefig(out_dir / f"eda_bar_underperf_by_{geo_col}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # PIE: class balance
    if target_col in df.columns:
        counts = df[target_col].value_counts().reindex([0,1]).fillna(0).astype(int)
        fig, ax = plt.subplots(); ax.pie(counts, labels=["No","Yes"], autopct="%1.1f%%")
        ax.set_title("Underperforming (next) share")
        fig.savefig(out_dir / "eda_pie_underperform_share.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # BOX: coverage by class
    if cov_col in df.columns and target_col in df.columns:
        fig, ax = plt.subplots()
        data = [df.loc[df[target_col]==0, cov_col].dropna(), df.loc[df[target_col]==1, cov_col].dropna()]
        ax.boxplot(data, positions=[1,2], widths=0.6)
        ax.set_xticks([1,2]); ax.set_xticklabels(["No","Yes"])
        ax.set_ylabel(cov_col); ax.set_title(f"{cov_col} by {target_col}")
        fig.savefig(out_dir / "eda_box_coverage_by_class.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # LINE: average coverage trend
    if "campaign_date" in df.columns and cov_col in df.columns and df["campaign_date"].notna().any():
        tmp = df.groupby("campaign_date")[cov_col].mean().sort_index()
        if len(tmp) > 0:
            fig, ax = plt.subplots(); ax.plot(tmp.index, tmp.values, marker="o")
            ax.set_xlabel("Campaign Date"); ax.set_ylabel(f"Avg {cov_col}")
            ax.set_title(f"Trend of {cov_col}"); ax.grid(True); fig.autofmt_xdate()
            fig.savefig(out_dir / "eda_line_cov_trend.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # HEATMAP: correlations of engineered numerics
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
        ax.set_title("Correlation Heatmap")
        fig.tight_layout(); fig.savefig(out_dir / "eda_corr_heatmap.png", dpi=170, bbox_inches="tight"); plt.close(fig)

def plot_risk_hist(y_proba, out_file: Path):
    fig, ax = plt.subplots(); ax.hist(y_proba, bins=20)
    ax.set_xlabel("Predicted risk"); ax.set_ylabel("Count"); ax.set_title("Risk Score Distribution")
    fig.savefig(out_file, dpi=170, bbox_inches="tight"); plt.close(fig)


# ============================ Train/Eval ============================

def train_uc_underperf(df: pd.DataFrame, out_dir: Path, underperf_threshold: float, top_k: int | None):
    out_dir.mkdir(parents=True, exist_ok=True)

    target = "underperform_next"
    cov_col = "hh_coverage_pct"

    # If all zeros, fallback to quantile-based positives (top 25% worst coverage_next)
    y = df[target].astype(int)
    if y.sum() == 0 and "coverage_next" in df.columns:
        # Worst coverage_next → positive
        q = df["coverage_next"].quantile(0.25)  # bottom quartile coverage_next
        df[target] = (df["coverage_next"] <= q).astype(int)
        y = df[target].astype(int)
        print("⚠️ No positives at fixed threshold; switched to quantile-based label (bottom 25% coverage_next).")

    # EDA
    eda_pack(df, out_dir, target_col=target, cov_col=cov_col)

    cat_features = [c for c in ["town","campaign_month","campaign_quarter"] if c in df.columns]
    num_features = [c for c in df.columns if (
        c.endswith("_lag1") or c.endswith("_lag2") or
        c.endswith("_roll2") or c.endswith("_roll3") or
        c.endswith("_chg")  or c.endswith("_uc_mean") or
        c in ["hh_coverage_pct","admin_coverage_pct","same_day_pct","refusal_rate","na_rate"]
    )]

    X = df[cat_features + num_features].copy().fillna(0).infer_objects(copy=False)
    y = df[target].astype(int).copy()
    groups = df["uc_code"]

    tr_idx, te_idx = safe_holdout_split(X, y, groups, test_size=0.2)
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

    # Optional XGB path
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

    # Hyperparam tuning with group-aware CV
    params_rf = {
        "clf__n_estimators": [900, 1200, 1500],
        "clf__max_depth": [None, 10, 16, 22],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", "log2", None],
    }
    cv_splits = make_group_stratified_cv(Xtr, ytr, groups_tr, n_splits=3, test_size=0.2)

    print("🧠 Tuning & training (grouped CV)...")
    tuner_rf = RandomizedSearchCV(
        rf_pipe, param_distributions=params_rf, n_iter=25,
        scoring="average_precision", cv=cv_splits,
        n_jobs=-1, verbose=1, random_state=42, error_score="raise"
    )
    tuner_rf.fit(Xtr, ytr)
    best_rf = tuner_rf.best_estimator_
    pre_for_names = best_rf.named_steps["pre"]

    model = best_rf  # default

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
            xgb_pipe, param_distributions=params_xgb, n_iter=30,
            scoring="average_precision", cv=cv_splits,
            n_jobs=-1, verbose=1, random_state=42, error_score="raise"
        )
        tuner_xgb.fit(Xtr, ytr)
        # Choose the one with higher AP on a quick validation split
        tr_cv, te_cv = cv_splits[0]
        Xv, yv = Xtr.iloc[te_cv], ytr.iloc[te_cv]
        pr_rf  = (best_rf.predict_proba(Xv)[:,1]  if hasattr(best_rf,"predict_proba") else np.zeros(len(yv)))
        pr_xgb = (tuner_xgb.best_estimator_.predict_proba(Xv)[:,1] if hasattr(tuner_xgb.best_estimator_,"predict_proba") else np.zeros(len(yv)))
        ap_rf  = average_precision_score(yv, pr_rf)  if (yv==1).any() else -1
        ap_xgb = average_precision_score(yv, pr_xgb) if (yv==1).any() else -1
        model = tuner_xgb.best_estimator_ if ap_xgb >= ap_rf else best_rf

    # Calibration (only if both classes on cal split)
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

    cal_pair = make_group_cal_split(Xtr, ytr, groups_tr, test_size=0.2)
    if cal_pair is not None:
        tr2_idx, cal_idx = cal_pair
        model.fit(Xtr.iloc[tr2_idx], ytr.iloc[tr2_idx])
        cal = CalibratedClassifierCV(model, method="isotonic")
        cal.fit(Xtr.iloc[cal_idx], ytr.iloc[cal_idx])
        model = cal
    else:
        model.fit(Xtr, ytr)

    # ---- Evaluation on holdout ----
    y_proba = model.predict_proba(Xte)[:,1]
    thr = auto_best_threshold(yte.to_numpy(), y_proba)
    y_pred = (y_proba >= thr).astype(int)
    if y_pred.sum() == 0 and len(y_pred) > 0:
        thr = float(np.percentile(y_proba, 85))
        y_pred = (y_proba >= thr).astype(int)

    roc = roc_auc_score(yte, y_proba) if _has_both_classes(yte.to_numpy()) else float("nan")
    ap  = average_precision_score(yte, y_proba) if (yte==1).any() else float("nan")
    print(f"✅ Metrics → PR-AUC={ap}, ROC-AUC={roc}, best_thr={thr:.3f}")

    # Save metrics
    (out_dir / "metrics.txt").write_text(
        f"Underperform threshold (%): {underperf_threshold}\n"
        f"Average Precision (PR-AUC): {ap}\nROC-AUC: {roc}\nBest threshold: {thr:.3f}\n\n"
        + classification_report(yte, y_pred, digits=3, zero_division=0),
        encoding="utf-8"
    )

    # Plots (guarded)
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

    plot_roc_png(yte.to_numpy(), y_proba, out_dir / "roc_curve.png")
    plot_pr_png(yte.to_numpy(), y_proba, out_dir / "pr_curve.png")
    plot_cm(yte.to_numpy(), y_pred, out_dir / "confusion_matrix.png")
    plot_cal(yte.to_numpy(), y_proba, out_dir / "calibration_curve.png")
    plot_risk_hist(y_proba, out_dir / "risk_histogram.png")

    # Feature importances (RF path if available)
    try:
        # Try to pull names from the RF path regardless of XGB usage
        base = model
        if isinstance(model, CalibratedClassifierCV):
            base = model.base_estimator
        if hasattr(base, "named_steps"):  # Pipeline
            pre = base.named_steps.get("pre")
            clf = base.named_steps.get("clf")
        else:
            pre = best_rf.named_steps["pre"]
            clf = best_rf.named_steps["clf"]

        if isinstance(pre, ColumnTransformer):
            cat_names = list(pre.named_transformers_["cat"].get_feature_names_out([*cat_features])) if cat_features else []
            all_names = cat_names + num_features
        else:
            all_names = cat_features + num_features

        if hasattr(clf, "feature_importances_"):
            fi = pd.DataFrame({"feature": all_names, "importance": clf.feature_importances_}) \
                    .sort_values("importance", ascending=False)
            fi.to_csv(out_dir / "feature_importance.csv", index=False)
            top = fi.head(20)
            fig, ax = plt.subplots(figsize=(10, max(4, 0.35*len(top))))
            ax.barh(range(len(top))[::-1], top["importance"].values[::-1])
            ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels(top["feature"].values[::-1])
            ax.set_xlabel("Importance"); ax.set_title("Top Feature Importances")
            fig.tight_layout(); fig.savefig(out_dir / "feature_importance.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    except Exception as e:
        warnings.warn(f"Feature importance export failed: {e}")

    # Latest per-UC predictions
    latest = df.sort_values("campaign_date").groupby("uc_code", as_index=False).tail(1)
    latest_X = latest[cat_features + num_features].fillna(0).infer_objects(copy=False)
    latest_proba = model.predict_proba(latest_X)[:,1]
    latest["risk_score"] = latest_proba

    if top_k is not None and top_k > 0 and len(latest) > 0:
        k = min(top_k, len(latest))
        thr_latest = float(np.partition(latest_proba, -k)[-k])
        latest["pred_underperform"] = (latest_proba >= thr_latest).astype(int)
    else:
        latest["pred_underperform"] = (latest_proba >= thr).astype(int)

    cols_out = ["campaign","town","uc_name","uc_code","hh_coverage_pct","risk_score","pred_underperform"]
    latest[[c for c in cols_out if c in latest.columns]] \
        .sort_values("risk_score", ascending=False) \
        .to_csv(out_dir / "predictions.csv", index=False)


# =============================== Main ===============================

def main(data_dir: Path, out_dir: Path, underperf_threshold: float, top_k: int | None):
    print(f"🔍 Data dir: {data_dir}")
    print(f"📂 Out dir : {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_table(data_dir, underperf_threshold=underperf_threshold)
    print("Rows after build_table:", df.shape[0])
    if "town" in df.columns:
        print("Non-null towns:", df["town"].notna().sum(), "Unique towns:", df["town"].nunique())
    if "underperform_next" in df.columns:
        print("Label counts:", df["underperform_next"].value_counts(dropna=False).to_dict())
    if "uc_code" in df.columns:
        print("UCs with >=2 campaigns:", (df.groupby("uc_code")["campaign_date"].nunique()>=2).sum())

    train_uc_underperf(df, out_dir, underperf_threshold=underperf_threshold, top_k=top_k)
    print("📦 Outputs written to:", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=r"C:\Users\WHO-SINDH\Downloads\ml\data_dir", help="Folder with CSVs")
    parser.add_argument("--out_dir",  type=str, default=r"C:\Users\WHO-SINDH\Downloads\ml\reports",  help="Folder for outputs")
    parser.add_argument("--underperf_threshold", type=float, default=90.0,
                        help="Underperformance if NEXT hh_coverage_pct < this value (percentage)")
    parser.add_argument("--top_k", type=int, default=None,
                        help="Optional: always flag the top-K highest risk UCs in predictions.csv")
    args = parser.parse_args()

    main(Path(args.data_dir), Path(args.out_dir),
         underperf_threshold=float(args.underperf_threshold),
         top_k=(None if args.top_k in (None, 0) else int(args.top_k)))
