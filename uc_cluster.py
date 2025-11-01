# pyright: reportMissingImports=false
"""
Module B — Refusal & NA Risk Model (UC / Cluster)
-------------------------------------------------
Goals:
  - Predict high refusal (next round)
  - Predict high NA/missed (next round)

Inputs (in --data_dir):
  - uc_history.csv        (REQUIRED)  keys: uc_code, campaign_date, hh_target, still_refusal, still_na, hh_coverage_pct, ...
  - icm_clusters.csv      (OPTIONAL)  keys (best effort): uc_code, campaign_date, icm_* columns

Outputs (in --out_dir):
  - refusal_metrics.txt, na_metrics.txt
  - predictions_refusal.csv, predictions_na.csv (latest per UC)
  - feature_importance_{tag}.csv/png  (RF or permutation fallback)
  - model_{tag}.pkl
  - EDA PNGs per tag:
      eda_bar_{tag}_by_town.png
      eda_pie_{tag}_share.png
      eda_box_cov_by_{tag}.png
      eda_line_cov_trend_{tag}.png
      eda_corr_heatmap_{tag}.png
      roc_curve_{tag}.png / pr_curve_{tag}.png (if valid)
      confusion_matrix_{tag}.png
      calibration_curve_{tag}.png (if valid)
      risk_histogram_{tag}.png

Run example
-----------
python uc_cluster.py ^
  --data_dir "C:\\Users\\WHO-SINDH\\Downloads\\ml\\data_dir" ^
  --out_dir  "C:\\Users\\WHO-SINDH\\Downloads\\ml\\reports" ^
  --refusal_high 0.03 ^
  --na_high 0.05 ^
  --top_k 10
"""

from __future__ import annotations
import argparse, warnings
from pathlib import Path

# Headless plotting for Windows/VS Code
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve, confusion_matrix
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.inspection import permutation_importance
import joblib

# Optional XGBoost
try:
    from xgboost import XGBClassifier  # type: ignore
    HAS_XGB = True
except Exception:
    HAS_XGB = False
    XGBClassifier = None  # type: ignore


# ============================ I/O ============================

def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    head = pd.read_csv(path, nrows=0)
    parse_dates = ["campaign_date"] if "campaign_date" in head.columns else None
    return pd.read_csv(path, parse_dates=parse_dates, dayfirst=True)

def ensure_numeric(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty: return df
    def coerce(x):
        if pd.isna(x): return np.nan
        if isinstance(x, (int, float)): return float(x)
        s = str(x).replace("%","").replace(",","").strip()
        if s=="": return np.nan
        try: return float(s)
        except: return np.nan
    for c in df.columns:
        if (c.endswith("_pct")
            or c.startswith(("hh_","still_","icm_","afghan_","madrassa_","school_","lock_","o_o_"))):
            df[c] = df[c].apply(coerce)
    return df


# =================== Vectorized Feature Eng ===================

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

def drop_last_row_per_uc(df: pd.DataFrame) -> pd.DataFrame:
    # remove last row per UC (no next-round label)
    return df.sort_values(["uc_code","campaign_date"]).groupby("uc_code", as_index=False, sort=False).apply(
        lambda g: g.iloc[:-1] if len(g)>1 else g.iloc[0:0]
    ).reset_index(drop=True)


# ============================ Helpers ============================

def _has_both_classes(y) -> bool:
    y = np.asarray(y)
    return (y == 0).any() and (y == 1).any()

def safe_holdout_split(X, y, groups, test_size=0.2):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    tr_idx, te_idx = next(gss.split(X, y, groups=groups))
    if not (_has_both_classes(y.iloc[tr_idx]) and _has_both_classes(y.iloc[te_idx])):
        for seed in range(1000, 1200):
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
        if _has_both_classes(y.iloc[tr]) and _has_both_classes(y.iloc[te]):
            splits.append((tr, te))
        tries += 1
    if len(splits) < n_splits:
        warnings.warn(f"Could only build {len(splits)} valid CV split(s). Proceeding with fewer folds.")
        if not splits:
            splits = [next(GroupShuffleSplit(1, test_size=test_size, random_state=42).split(X, y, groups))]
    return splits

def auto_best_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    def best_thr_f1(y_t, y_p):
        if y_t.sum() == 0: return float(np.percentile(y_p, 80))
        p, r, t = precision_recall_curve(y_t, y_p)
        if len(t) == 0: return 0.5
        f1 = (2*p[:-1]*r[:-1])/(p[:-1]+r[:-1]+1e-12)
        return float(t[int(np.argmax(f1))])
    def best_thr_youden(y_t, y_p):
        if not _has_both_classes(y_t): return 0.5
        fpr, tpr, t = roc_curve(y_t, y_p); j = tpr - fpr
        return float(t[int(np.argmax(j))]) if len(t) else 0.5
    return float(np.median([best_thr_f1(y_true, y_proba), best_thr_youden(y_true, y_proba)]))

def unwrap_estimator(model):
    """
    Robustly unwraps calibrated models → voting → pipeline → classifier,
    compatible with newer sklearn where CalibratedClassifierCV lacks base_estimator.
    """
    # CalibratedClassifierCV
    if isinstance(model, CalibratedClassifierCV):
        inner = getattr(model, "base_estimator", None)
        if inner is None:
            ccls = getattr(model, "calibrated_classifiers_", [])
            if ccls:
                inner = getattr(ccls[0], "estimator", None)
        return unwrap_estimator(inner) if inner is not None else None
    return model


# ================== Dataset Build & Labels ==================

def build_table(data_dir: Path, refusal_high: float, na_high: float) -> pd.DataFrame:
    uc  = read_csv_if_exists(data_dir / "uc_history.csv")
    icm = read_csv_if_exists(data_dir / "icm_clusters.csv")

    if uc.empty:
        raise FileNotFoundError("uc_history.csv not found or empty in --data_dir")

    # Dates & numerics
    if "campaign_date" in uc.columns:
        uc["campaign_date"] = pd.to_datetime(uc["campaign_date"], errors="coerce")
    uc = ensure_numeric(uc)
    if not icm.empty and "campaign_date" in icm.columns:
        icm["campaign_date"] = pd.to_datetime(icm["campaign_date"], errors="coerce")
        icm = ensure_numeric(icm)

    # Base rates
    if "hh_target" in uc.columns and uc["hh_target"].notna().any():
        uc["refusal_rate"] = uc.get("still_refusal", 0) / uc["hh_target"].replace(0, np.nan)
        uc["na_rate"]      = uc.get("still_na", 0)      / uc["hh_target"].replace(0, np.nan)

    # Sort + NEXT targets
    uc = uc.sort_values(["uc_code","campaign_date"]).copy()
    uc["refusal_rate_next"] = uc.groupby("uc_code")["refusal_rate"].shift(-1)
    uc["na_rate_next"]      = uc.groupby("uc_code")["na_rate"].shift(-1)

    uc["high_refusal_next"] = (uc["refusal_rate_next"] >= refusal_high).astype(float)
    uc["high_na_next"]      = (uc["na_rate_next"]      >= na_high).astype(float)

    # Merge ICM (best-effort keys)
    if not icm.empty:
        keys = [k for k in ["campaign","campaign_date","town","uc_name","uc_code"] if k in uc.columns and k in icm.columns]
        if keys:
            uc = uc.merge(icm.drop_duplicates(subset=keys), on=keys, how="left", suffixes=("", "_icm"))

    # Seasonality
    if "campaign_date" in uc.columns:
        uc["campaign_month"]   = uc["campaign_date"].dt.month
        uc["campaign_quarter"] = uc["campaign_date"].dt.quarter

    # Per-UC baselines
    for col in ["refusal_rate","na_rate","hh_coverage_pct"]:
        if col in uc.columns:
            uc[f"{col}_uc_mean"] = uc.groupby("uc_code")[col].transform("mean")

    # Lags & rolling
    lag_cols = [
        "hh_coverage_pct", "refusal_rate", "na_rate",
        "admin_coverage_pct", "same_day_pct",
        "school_target","school_coverage","madrassa_target","madrassa_coverage",
        "afghan_target","afghan_coverage",
        "clusters_sampled","icm_recall_pct","icm_fm_pct","icm_ops_failures","icm_na","icm_refusal","icm_guest_pct"
    ]
    present = [c for c in lag_cols if c in uc.columns]
    uc = add_lag(uc, "uc_code", present, lag=1)
    uc = add_lag(uc, "uc_code", present, lag=2)
    uc = add_rolling(uc, "uc_code",
                     [c for c in ["refusal_rate","na_rate","hh_coverage_pct"] if c in uc.columns], win=2)
    uc = add_rolling(uc, "uc_code",
                     [c for c in ["refusal_rate","na_rate"] if c in uc.columns], win=3)

    # Drop last row per UC (no next label to learn)
    uc = drop_last_row_per_uc(uc)

    return uc


# ============================ EDA ============================

def eda_pack(df: pd.DataFrame, out_dir: Path, tag: str, target_col: str, cov_col: str = "hh_coverage_pct"):
    out_dir.mkdir(parents=True, exist_ok=True)
    geo_col = "town" if "town" in df.columns and df["town"].notna().any() else ("uc_name" if "uc_name" in df.columns else None)

    # BAR by geo
    if geo_col and target_col in df.columns and df.shape[0] > 0:
        grp = df.groupby(geo_col)[target_col].mean().sort_values(ascending=False)
        if len(grp) > 0:
            top = grp.head(20)
            fig, ax = plt.subplots(figsize=(10, max(4, 0.35*len(top))))
            ax.barh(range(len(top))[::-1], top.values[::-1])
            ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels(top.index[::-1])
            ax.set_xlabel(f"Share of {target_col}=1"); ax.set_title(f"{tag.upper()}: {target_col} by {geo_col}")
            fig.tight_layout(); fig.savefig(out_dir / f"eda_bar_{tag}_by_{geo_col}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # PIE class balance
    if target_col in df.columns:
        counts = df[target_col].value_counts().reindex([0,1]).fillna(0).astype(int)
        fig, ax = plt.subplots(); ax.pie(counts, labels=["No","Yes"], autopct="%1.1f%%")
        ax.set_title(f"{tag.upper()}: Class share"); fig.savefig(out_dir / f"eda_pie_{tag}_share.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # BOX coverage by class
    if cov_col in df.columns and target_col in df.columns:
        fig, ax = plt.subplots()
        data = [df.loc[df[target_col]==0, cov_col].dropna(), df.loc[df[target_col]==1, cov_col].dropna()]
        ax.boxplot(data, positions=[1,2], widths=0.6)
        ax.set_xticks([1,2]); ax.set_xticklabels(["No","Yes"])
        ax.set_ylabel(cov_col); ax.set_title(f"{tag.upper()}: {cov_col} by {target_col}")
        fig.savefig(out_dir / f"eda_box_cov_by_{tag}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # LINE avg coverage trend
    if "campaign_date" in df.columns and cov_col in df.columns and df["campaign_date"].notna().any():
        tmp = df.groupby("campaign_date")[cov_col].mean().sort_index()
        if len(tmp) > 0:
            fig, ax = plt.subplots(); ax.plot(tmp.index, tmp.values, marker="o")
            ax.set_xlabel("Campaign Date"); ax.set_ylabel(f"Avg {cov_col}")
            ax.set_title(f"{tag.upper()}: Trend of {cov_col}"); ax.grid(True); fig.autofmt_xdate()
            fig.savefig(out_dir / f"eda_line_cov_trend_{tag}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # HEATMAP engineered numerics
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
        ax.set_title(f"{tag.upper()}: Correlation Heatmap")
        fig.tight_layout(); fig.savefig(out_dir / f"eda_corr_heatmap_{tag}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

def plot_risk_hist(y_proba, out_file: Path, title: str):
    fig, ax = plt.subplots(); ax.hist(y_proba, bins=20)
    ax.set_xlabel("Predicted risk"); ax.set_ylabel("Count"); ax.set_title(title)
    fig.savefig(out_file, dpi=170, bbox_inches="tight"); plt.close(fig)


# ============================ Train/Eval ============================

def train_task(df: pd.DataFrame, target: str, rate_col: str, out_dir: Path, model_tag: str, top_k: int | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Label fallback if no positives
    y = df[target].astype(int)
    if y.sum() == 0 and f"{rate_col}_next" in df.columns:
        q = df[f"{rate_col}_next"].quantile(0.75)
        df[target] = (df[f"{rate_col}_next"] >= q).astype(int)
        y = df[target].astype(int)
        print(f"⚠️ No positives for {model_tag}; switched to quantile-based label (top 25% worst next {rate_col}).")

    # EDA
    eda_pack(df, out_dir, tag=model_tag, target_col=target, cov_col="hh_coverage_pct" if "hh_coverage_pct" in df.columns else rate_col)

    # Features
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

    # Base models
    rf = RandomForestClassifier(
        n_estimators=900, max_depth=None,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42
    )
    rf_pipe = Pipeline([("pre", pre), ("clf", rf)])

    estimators = [("rf", rf_pipe)]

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
        estimators.append(("xgb", xgb_pipe))
    else:
        xgb_pipe = None

    # Tune RF (group-aware CV)
    params_rf = {
        "clf__n_estimators": [900, 1200, 1500],
        "clf__max_depth": [None, 10, 16, 22],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", "log2", None],
    }
    cv_splits = make_group_stratified_cv(Xtr, ytr, groups_tr, n_splits=3, test_size=0.2)

    print(f"🧠 Tuning {model_tag} (RF, grouped CV)...")
    tuner_rf = RandomizedSearchCV(
        rf_pipe, param_distributions=params_rf, n_iter=25,
        scoring="average_precision", cv=cv_splits,
        n_jobs=-1, verbose=1, random_state=42, error_score="raise"
    )
    tuner_rf.fit(Xtr, ytr)
    best_rf = tuner_rf.best_estimator_

    # Optional XGB tune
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
        print(f"🧠 Tuning {model_tag} (XGB, grouped CV)...")
        tuner_xgb = RandomizedSearchCV(
            xgb_pipe, param_distributions=params_xgb, n_iter=30,
            scoring="average_precision", cv=cv_splits,
            n_jobs=-1, verbose=1, random_state=42, error_score="raise"
        )
        tuner_xgb.fit(Xtr, ytr)
        best_xgb = tuner_xgb.best_estimator_
        estimators = [("rf", best_rf), ("xgb", best_xgb)]
    else:
        estimators = [("rf", best_rf)]

    # Soft-voting (picklable)
    model = VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1, flatten_transform=True)

    # Optional: calibrate if we can get both classes on a cal split
    def make_group_cal_split(X, y, groups, max_tries=300, test_size=0.2, seed0=9876):
        rng = np.random.RandomState(seed0)
        tries = 0
        if not _has_both_classes(y): return None
        while tries < max_tries:
            seed = int(rng.randint(0, 10_000_000))
            gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            tr, cal = next(gss.split(X, y, groups=groups))
            if _has_both_classes(y.iloc[tr]) and _has_both_classes(y.iloc[cal]):
                return tr, cal
            tries += 1
        return None

    cal_pair = make_group_cal_split(Xtr, ytr, groups_tr, test_size=0.2)
    if cal_pair is not None:
        tr2_idx, cal_idx = cal_pair
        model.fit(Xtr.iloc[tr2_idx], ytr.iloc[tr2_idx])
        model = CalibratedClassifierCV(model, method="isotonic", cv="prefit")
        model.fit(Xtr.iloc[cal_idx], ytr.iloc[cal_idx])
    else:
        model.fit(Xtr, ytr)

    # ---- Evaluation ----
    y_proba = model.predict_proba(Xte)[:,1]
    thr = auto_best_threshold(yte.to_numpy(), y_proba)
    y_pred = (y_proba >= thr).astype(int)
    if y_pred.sum() == 0 and len(y_pred) > 0:
        thr = float(np.percentile(y_proba, 85))
        y_pred = (y_proba >= thr).astype(int)

    roc = roc_auc_score(yte, y_proba) if _has_both_classes(yte.to_numpy()) else float("nan")
    ap  = average_precision_score(yte, y_proba) if (yte==1).any() else float("nan")
    print(f"✅ {model_tag} → PR-AUC={ap}, ROC-AUC={roc}, thr={thr:.3f}")

    # Save metrics
    (out_dir / f"{model_tag}_metrics.txt").write_text(
        f"Task: {model_tag}\n"
        f"PR-AUC: {ap}\nROC-AUC: {roc}\nBest thr: {thr:.3f}\n\n"
        + classification_report(yte, y_pred, digits=3, zero_division=0),
        encoding="utf-8"
    )

    # Plots (guards)
    def plot_roc_png(y_true, y_p, out_file: Path):
        if not _has_both_classes(y_true): return
        fpr, tpr, _ = roc_curve(y_true, y_p)
        fig, ax = plt.subplots()
        ax.plot(fpr, tpr, label="ROC")
        ax.plot([0,1],[0,1],"--", label="Chance")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(f"ROC - {model_tag}"); ax.legend()
        fig.savefig(out_file, dpi=170, bbox_inches="tight"); plt.close(fig)

    def plot_pr_png(y_true, y_p, out_file: Path):
        if not (y_true==1).any(): return
        prec, rec, _ = precision_recall_curve(y_true, y_p)
        fig, ax = plt.subplots(); ax.plot(rec, prec, label="PR")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(f"PR - {model_tag}"); ax.legend()
        fig.savefig(out_file, dpi=170, bbox_inches="tight"); plt.close(fig)

    def plot_cm(y_true, y_hat, out_file: Path):
        cm = confusion_matrix(y_true, y_hat, labels=[0,1])
        fig, ax = plt.subplots(); im = ax.imshow(cm, interpolation="nearest"); ax.figure.colorbar(im, ax=ax)
        ax.set(xticks=np.arange(2), yticks=np.arange(2),
               xticklabels=["Pred 0","Pred 1"], yticklabels=["True 0","True 1"],
               ylabel="True", xlabel="Predicted", title=f"Confusion Matrix - {model_tag}")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i,j]), ha="center", va="center")
        fig.tight_layout(); fig.savefig(out_file, dpi=170, bbox_inches="tight"); plt.close(fig)

    def plot_cal(y_true, y_p, out_file: Path, n_bins=10):
        if not _has_both_classes(y_true): return
        prob_true, prob_pred = calibration_curve(y_true, y_p, n_bins=n_bins, strategy="quantile")
        fig, ax = plt.subplots()
        ax.plot(prob_pred, prob_true, marker="o", label="Model")
        ax.plot([0,1],[0,1],"--", label="Perfect")
        ax.set_xlabel("Pred prob"); ax.set_ylabel("Observed freq"); ax.set_title(f"Calibration - {model_tag}"); ax.legend()
        fig.savefig(out_file, dpi=170, bbox_inches="tight"); plt.close(fig)

    plot_roc_png(yte.to_numpy(), y_proba, out_dir / f"roc_curve_{model_tag}.png")
    plot_pr_png(yte.to_numpy(), y_proba, out_dir / f"pr_curve_{model_tag}.png")
    plot_cm(yte.to_numpy(), y_pred, out_dir / f"confusion_matrix_{model_tag}.png")
    plot_cal(yte.to_numpy(), y_proba, out_dir / f"calibration_curve_{model_tag}.png")
    plot_risk_hist(y_proba, out_dir / f"risk_histogram_{model_tag}.png", title=f"Risk Distribution - {model_tag}")

    # ====== Feature importance: RF first, permutation fallback ======
    try:
        # Unwrap potential calibrator
        inner = unwrap_estimator(model)

        rf_clf = None
        pre_for_names = None

        # inner could be VotingClassifier, Pipeline, or the RF itself
        if isinstance(inner, VotingClassifier):
            for name, est in inner.estimators:
                if isinstance(est, Pipeline) and "clf" in est.named_steps and isinstance(est.named_steps["clf"], RandomForestClassifier):
                    rf_clf = est.named_steps["clf"]; pre_for_names = est.named_steps["pre"]; break
                if isinstance(est, RandomForestClassifier):
                    rf_clf = est; pre_for_names = None; break
        elif isinstance(inner, Pipeline) and "clf" in inner.named_steps and isinstance(inner.named_steps["clf"], RandomForestClassifier):
            rf_clf = inner.named_steps["clf"]; pre_for_names = inner.named_steps["pre"]
        elif isinstance(inner, RandomForestClassifier):
            rf_clf = inner; pre_for_names = None

        if rf_clf is not None:
            # Build feature names
            if pre_for_names is not None:
                cat_feats = pre_for_names.transformers_[0][2] if pre_for_names.transformers_ else []
                cat_names = list(pre_for_names.named_transformers_["cat"].get_feature_names_out(cat_feats)) if cat_feats else []
                num_names = [c for c in Xtr.columns if c not in cat_feats]
                all_names = cat_names + num_names
            else:
                all_names = list(Xtr.columns)

            importances = getattr(rf_clf, "feature_importances_", None)
            if importances is not None:
                k = min(len(importances), len(all_names))
                fi = pd.DataFrame({"feature": all_names[:k], "importance": importances[:k]}) \
                        .sort_values("importance", ascending=False)
                fi.to_csv(out_dir / f"feature_importance_{model_tag}.csv", index=False)

                top = fi.head(20)
                fig, ax = plt.subplots(figsize=(10, max(4, 0.35*len(top))))
                ax.barh(range(len(top))[::-1], top["importance"].values[::-1])
                ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels(top["feature"].values[::-1])
                ax.set_xlabel("Importance"); ax.set_title(f"Top Feature Importances - {model_tag}")
                fig.tight_layout(); fig.savefig(out_dir / f"feature_importance_{model_tag}.png", dpi=170, bbox_inches="tight"); plt.close(fig)
            else:
                raise RuntimeError("RF has no feature_importances_")
        else:
            raise RuntimeError("RF estimator not found in ensemble; switching to permutation importance.")
    except Exception as e:
        warnings.warn(f"[{model_tag}] RF importance unavailable ({e}); computing permutation importances on test split.")
        # Permutation importance on test set (model-agnostic)
        r = permutation_importance(model, Xte, yte, n_repeats=10, random_state=42, n_jobs=-1)
        fi = pd.DataFrame({"feature": Xte.columns, "importance": r.importances_mean}) \
                .sort_values("importance", ascending=False)
        fi.to_csv(out_dir / f"feature_importance_{model_tag}.csv", index=False)

        top = fi.head(20)
        fig, ax = plt.subplots(figsize=(10, max(4, 0.35*len(top))))
        ax.barh(range(len(top))[::-1], top["importance"].values[::-1])
        ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels(top["feature"].values[::-1])
        ax.set_xlabel("Permutation importance (Δscore)"); ax.set_title(f"Top Feature Importances - {model_tag}")
        fig.tight_layout(); fig.savefig(out_dir / f"feature_importance_{model_tag}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # Latest per-UC predictions
    latest = df.sort_values("campaign_date").groupby("uc_code", as_index=False).tail(1)
    use_cols = [c for c in X.columns]  # same feature set/order
    latest_X = latest[use_cols].fillna(0).infer_objects(copy=False)
    latest_proba = model.predict_proba(latest_X)[:,1]
    latest["risk_score"] = latest_proba

    if top_k is not None and top_k > 0 and len(latest) > 0:
        k = min(top_k, len(latest))
        thr_latest = float(np.partition(latest_proba, -k)[-k])
        latest["pred_high"] = (latest_proba >= thr_latest).astype(int)
    else:
        latest["pred_high"] = (latest_proba >= thr).astype(int)

    cols_out = ["campaign","town","uc_name","uc_code",
                "hh_coverage_pct","refusal_rate","na_rate","risk_score","pred_high"]
    latest[[c for c in cols_out if c in latest.columns]] \
        .sort_values("risk_score", ascending=False) \
        .to_csv(out_dir / f"predictions_{model_tag}.csv", index=False)

    # Save model (picklable)
    joblib.dump(model, out_dir / f"model_{model_tag}.pkl")


# =============================== Main ===============================

def main(data_dir: Path, out_dir: Path, refusal_high: float, na_high: float, top_k: int | None = None):
    print(f"🔍 Data dir: {data_dir}")
    print(f"📂 Out dir : {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_table(data_dir, refusal_high=refusal_high, na_high=na_high)
    print("Rows:", df.shape[0])
    if "high_refusal_next" in df.columns:
        print("Refusal label counts:", df["high_refusal_next"].value_counts(dropna=False).to_dict())
    if "high_na_next" in df.columns:
        print("NA label counts:", df["high_na_next"].value_counts(dropna=False).to_dict())

    # Train two tasks
    train_task(df, target="high_refusal_next", rate_col="refusal_rate",
               out_dir=out_dir, model_tag="refusal", top_k=top_k)

    train_task(df, target="high_na_next", rate_col="na_rate",
               out_dir=out_dir, model_tag="na", top_k=top_k)

    print("📦 Outputs written to:", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=r"C:\Users\WHO-SINDH\Downloads\ml\data_dir", help="Folder with CSVs")
    parser.add_argument("--out_dir",  type=str, default=r"C:\Users\WHO-SINDH\Downloads\ml\reports",  help="Folder for outputs")
    parser.add_argument("--refusal_high", type=float, default=0.03, help="Refusal rate threshold for 'high'")
    parser.add_argument("--na_high",      type=float, default=0.05, help="NA rate threshold for 'high'")
    parser.add_argument("--top_k", type=int, default=None, help="Always flag top-K highest risk UCs in predictions")
    args = parser.parse_args()

    main(Path(args.data_dir), Path(args.out_dir),
         float(args.refusal_high), float(args.na_high),
         (None if args.top_k in (None, 0) else int(args.top_k)))
