import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TUNING_METRIC = "f1"          # F1 of the positive (churn) class

ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "n_addons"]
EXCLUDED_SENSITIVE = ["gender"]
AUDIT_COLS = ["gender", "SeniorCitizen"]


def load_and_clean(path):
    raw = pd.read_csv(path)
    log = {"n_rows_raw": int(raw.shape[0]), "n_cols_raw": int(raw.shape[1])}
    df = raw.copy()

    assert df["customerID"].is_unique, "customerID is not unique"
    assert set(df["Churn"].unique()) <= {"Yes", "No"}, "Churn must only contain Yes/No"

    for c in df.select_dtypes(exclude="number").columns:
        df[c] = df[c].str.strip()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    log["total_charges_missing"] = int(df["TotalCharges"].isna().sum())
    log["total_charges_missing_all_tenure0"] = bool(
        (df.loc[df["TotalCharges"].isna(), "tenure"] == 0).all())
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)   # not yet billed
    log["missing_after_cleaning"] = int(df.isna().sum().sum())

    log["duplicate_rows_excl_id"] = int(
        df.drop(columns=["customerID"]).duplicated().sum())

    for c in ADDON_COLS + ["MultipleLines"]:
        df[c] = df[c].replace({"No internet service": "No",
                               "No phone service": "No"})

    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    df["n_addons"] = (df[ADDON_COLS] == "Yes").sum(axis=1)
    df["autopay"] = df["PaymentMethod"].str.contains("automatic").map(
        {True: "Yes", False: "No"})

    out = {}
    for c in ["tenure", "MonthlyCharges", "TotalCharges"]:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        out[c] = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    log["iqr_outliers"] = out
    return df, log


def churn_rate_by(df, col):
    return {str(k): float(v) for k, v in
            (df.groupby(col)["Churn"].mean() * 100).sort_values(ascending=False).items()}


def run_eda(df, fig_dir):
    d = df.copy()
    d["tenure_band"] = pd.cut(d["tenure"], bins=[-1, 12, 24, 48, 72],
                              labels=["0-12 m", "13-24 m", "25-48 m", "49-72 m"])
    eda = {
        "churn_rate": float(d["Churn"].mean() * 100),
        "n_churn": int(d["Churn"].sum()),
        "n_stay": int((1 - d["Churn"]).sum()),
        "majority_baseline_acc": float(max(d["Churn"].mean(), 1 - d["Churn"].mean()) * 100),
        "by_contract": churn_rate_by(d, "Contract"),
        "by_internet": churn_rate_by(d, "InternetService"),
        "by_payment": churn_rate_by(d, "PaymentMethod"),
        "by_tenure_band": {str(k): float(v) for k, v in
                           (d.groupby("tenure_band")["Churn"].mean() * 100).items()},
        "by_techsupport": churn_rate_by(d, "TechSupport"),
        "by_senior": churn_rate_by(d, "SeniorCitizen"),
        "by_gender": churn_rate_by(d, "gender"),
        "by_paperless": churn_rate_by(d, "PaperlessBilling"),
        "by_autopay": churn_rate_by(d, "autopay"),
        "median_tenure": {"churn": float(d[d.Churn == 1].tenure.median()),
                          "stay": float(d[d.Churn == 0].tenure.median())},
        "median_monthly": {"churn": float(d[d.Churn == 1].MonthlyCharges.median()),
                           "stay": float(d[d.Churn == 0].MonthlyCharges.median())},
        "corr_tenure_total": float(d["tenure"].corr(d["TotalCharges"])),
        "corr_tenure_monthly": float(d["tenure"].corr(d["MonthlyCharges"])),
        "corr_monthly_total": float(d["MonthlyCharges"].corr(d["TotalCharges"])),
    }

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    counts = d["Churn"].map({0: "Retained", 1: "Churned"}).value_counts()
    bars = ax.bar(counts.index, counts.values, color=["#4C72B0", "#C44E52"])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / len(d) * 100:.1f}%)",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Customers")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_title("Class distribution")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_class_distribution.png", dpi=170)
    plt.close(fig)

    panels = [("Contract", "Contract"), ("InternetService", "Internet service"),
              ("PaymentMethod", "Payment method"), ("tenure_band", "Tenure band"),
              ("TechSupport", "Tech support"), ("SeniorCitizen", "Senior citizen")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, (col, title) in zip(axes.ravel(), panels):
        rates = (d.groupby(col)["Churn"].mean() * 100)
        labels = [str(i).replace(" (automatic)", "\n(auto)") for i in rates.index]
        bars = ax.bar(labels, rates.values, color="#4C72B0")
        for b, v in zip(bars, rates.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.0f}%",
                    ha="center", fontsize=8)
        ax.axhline(eda["churn_rate"], color="#C44E52", ls="--", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Churn rate (%)", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_ylim(0, max(rates.values) * 1.2)
    fig.suptitle("Churn rate by customer attribute (dashed = overall churn rate)", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_churn_by_category.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
        for lab, colr, name in [(0, "#4C72B0", "Retained"), (1, "#C44E52", "Churned")]:
            ax.hist(d.loc[d.Churn == lab, col], bins=30, alpha=0.6, color=colr,
                    label=name, density=True)
        ax.set_title(col, fontsize=10)
        ax.set_ylabel("Density", fontsize=8)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_numeric_distributions.png", dpi=170)
    plt.close(fig)

    cm = d[["tenure", "MonthlyCharges", "TotalCharges", "n_addons", "Churn"]].corr()
    fig, ax = plt.subplots(figsize=(4.8, 4))
    im = ax.imshow(cm.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cm)))
    ax.set_yticks(range(len(cm)))
    ax.set_xticklabels(cm.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(cm.columns, fontsize=8)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Correlation matrix", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_correlation.png", dpi=170)
    plt.close(fig)
    return eda


def build_pipeline(clf, categorical_cols, scale):
    """Preprocessing lives inside the pipeline so it is refitted on each
    training fold only (no leakage from validation/test data)."""
    num = StandardScaler() if scale else "passthrough"
    prep = ColumnTransformer([
        ("num", num, NUMERIC_COLS),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), categorical_cols),
    ])
    return Pipeline([("prep", prep), ("clf", clf)])


_SK = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
LR_PENALTY_GRID = ({"clf__l1_ratio": [1, 0]} if _SK >= (1, 8)
                   else {"clf__penalty": ["l1", "l2"]})


def model_specs(fast=False):
    specs = {
        "KNN": {
            "clf": KNeighborsClassifier(),
            "scale": True,    # distance based -> needs comparable scales
            "grid": {"clf__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31],
                     "clf__weights": ["uniform", "distance"],
                     "clf__metric": ["euclidean", "manhattan"]},
        },
        "Logistic Regression": {
            "clf": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "scale": True,    # regularisation is scale sensitive
            "grid": {**LR_PENALTY_GRID,
                     "clf__C": [0.01, 0.1, 1, 10, 100],
                     "clf__class_weight": [None, "balanced"],
                     "clf__solver": ["liblinear"]},
        },
        "Random Forest": {
            "clf": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            "scale": False,   # trees are invariant to monotonic scaling
            "grid": {"clf__n_estimators": [200, 400],
                     "clf__max_depth": [None, 8, 12],
                     "clf__min_samples_leaf": [1, 3, 5],
                     "clf__max_features": ["sqrt", "log2"],
                     "clf__class_weight": [None, "balanced"]},
        },
    }
    if fast:   # tiny grids, only for a quick smoke test of the code
        specs["KNN"]["grid"] = {"clf__n_neighbors": [5, 11, 21]}
        specs["Logistic Regression"]["grid"] = {"clf__C": [0.1, 1], "clf__class_weight": [None, "balanced"],
                                                "clf__solver": ["liblinear"]}
        specs["Random Forest"]["grid"] = {"clf__n_estimators": [100], "clf__max_depth": [8, None],
                                          "clf__class_weight": [None, "balanced"]}
    return specs


def evaluate(model, X, y):
    t0 = time.perf_counter()
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    pred_ms = (time.perf_counter() - t0) * 1000
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
        "recall": recall_score(y, pred), "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predict_ms": pred_ms,
    }, pred, proba


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="WA_Fn-UseC_-Telco-Customer-Churn/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--fast", action="store_true", help="tiny grids for a quick smoke test only")
    args = ap.parse_args()

    out = Path(args.out)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df, clean_log = load_and_clean(args.data)
    print(f"Loaded {clean_log['n_rows_raw']} rows")

    meta = df[AUDIT_COLS].copy()
    drop = ["customerID", "Churn"] + EXCLUDED_SENSITIVE
    X = df.drop(columns=drop)
    y = df["Churn"]
    categorical_cols = [c for c in X.columns if c not in NUMERIC_COLS]

    X_tr, X_te, y_tr, y_te, meta_tr, meta_te = train_test_split(
        X, y, meta, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    eda = run_eda(df.loc[X_tr.index], fig_dir)
    print(f"EDA on training split: churn rate {eda['churn_rate']:.1f}%")
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    print(f"Train {len(X_tr)} | Test {len(X_te)} | features: "
          f"{len(NUMERIC_COLS)} numeric + {len(categorical_cols)} categorical")

    results = {"data": {**clean_log, "n_features_model": X.shape[1],
                        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
                        "train_churn_rate": float(y_tr.mean() * 100),
                        "test_churn_rate": float(y_te.mean() * 100),
                        "excluded_sensitive": EXCLUDED_SENSITIVE,
                        "numeric_cols": NUMERIC_COLS,
                        "categorical_cols": categorical_cols},
               "eda": eda, "models": {}}

    fitted, probas, preds = {}, {}, {}
    for name, spec in model_specs(args.fast).items():
        print(f"\n=== {name} ===")
        base = build_pipeline(spec["clf"], categorical_cols, spec["scale"]).fit(X_tr, y_tr)
        base_cv = cross_val_score(base, X_tr, y_tr, cv=cv, scoring=TUNING_METRIC, n_jobs=-1)
        base_m, _, _ = evaluate(base, X_te, y_te)

        t0 = time.perf_counter()
        gs = GridSearchCV(build_pipeline(spec["clf"], categorical_cols, spec["scale"]),
                          spec["grid"], scoring=TUNING_METRIC, cv=cv, n_jobs=-1, refit=True)
        gs.fit(X_tr, y_tr)
        tune_s = time.perf_counter() - t0
        tuned_m, pred, proba = evaluate(gs.best_estimator_, X_te, y_te)
        best_idx = gs.best_index_
        n_combo = len(gs.cv_results_["params"])

        results["models"][name] = {
            "baseline": {**base_m, "cv_f1_mean": float(base_cv.mean()),
                         "cv_f1_std": float(base_cv.std())},
            "tuned": {**tuned_m,
                      "cv_f1_mean": float(gs.cv_results_["mean_test_score"][best_idx]),
                      "cv_f1_std": float(gs.cv_results_["std_test_score"][best_idx])},
            "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
            "n_combinations": int(n_combo),
            "tuning_seconds": float(tune_s),
        }
        fitted[name], probas[name], preds[name] = gs.best_estimator_, proba, pred
        print(f"  baseline F1={base_m['f1']:.3f} | tuned F1={tuned_m['f1']:.3f} "
              f"AUC={tuned_m['roc_auc']:.3f} | best={gs.best_params_}")

    best_name = max(results["models"], key=lambda n: results["models"][n]["tuned"]["cv_f1_mean"])
    results["best_model"] = best_name

    rng = np.random.default_rng(RANDOM_STATE)
    yt = y_te.values
    f1s, aucs = [], []
    for _ in range(1000):
        idx = rng.integers(0, len(yt), len(yt))
        if yt[idx].min() == yt[idx].max():
            continue
        f1s.append(f1_score(yt[idx], preds[best_name][idx]))
        aucs.append(roc_auc_score(yt[idx], probas[best_name][idx]))
    results["bootstrap"] = {"f1_ci": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
                            "auc_ci": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]}

    fair = {}
    for col in AUDIT_COLS:
        fair[col] = {}
        for grp in sorted(meta_te[col].unique()):
            m = (meta_te[col] == grp).values
            yt_g, yp_g = yt[m], preds[best_name][m]
            fair[col][str(grp)] = {
                "n": int(m.sum()),
                "actual_churn_rate": float(yt_g.mean() * 100),
                "predicted_positive_rate": float(yp_g.mean() * 100),
                "recall": float(recall_score(yt_g, yp_g)) if yt_g.sum() else None,
                "precision": float(precision_score(yt_g, yp_g)) if yp_g.sum() else None,
                "false_positive_rate": float(((yp_g == 1) & (yt_g == 0)).sum() / max((yt_g == 0).sum(), 1)),
            }
    results["fairness"] = fair

    def feat_names(pipe):
        return [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]

    rf = fitted["Random Forest"]
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=feat_names(rf)
                    ).sort_values(ascending=False)
    lr = fitted["Logistic Regression"]
    coef = pd.Series(lr.named_steps["clf"].coef_[0], index=feat_names(lr)).sort_values()
    results["top_features"] = {
        "rf_importance": {k: float(v) for k, v in imp.head(10).items()},
        "lr_positive": {k: float(v) for k, v in coef.tail(5)[::-1].items()},
        "lr_negative": {k: float(v) for k, v in coef.head(5).items()},
    }

    colors = {"KNN": "#55A868", "Logistic Regression": "#4C72B0", "Random Forest": "#C44E52"}
    fig, ax = plt.subplots(figsize=(5, 4.2))
    for n, p in probas.items():
        fpr, tpr, _ = roc_curve(yt, p)
        ax.plot(fpr, tpr, color=colors[n],
                label=f"{n} (AUC={results['models'][n]['tuned']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves - tuned models (test set)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_roc.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, n in zip(axes, preds):
        cmx = confusion_matrix(yt, preds[n])
        ax.imshow(cmx, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cmx[i, j], ha="center", va="center", fontsize=12,
                        color="white" if cmx[i, j] > cmx.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Retained", "Churned"]); ax.set_yticklabels(["Retained", "Churned"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(n, fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_confusion.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    top = imp.head(10)[::-1]
    axes[0].barh(top.index, top.values, color="#C44E52")
    axes[0].set_title("Random Forest - top 10 importances", fontsize=10)
    lr_plot = pd.concat([coef.head(5), coef.tail(5)])
    axes[1].barh(lr_plot.index, lr_plot.values,
                 color=["#4C72B0" if v < 0 else "#C44E52" for v in lr_plot.values])
    axes[1].set_title("Logistic Regression - largest coefficients", fontsize=10)
    axes[1].axvline(0, color="k", lw=0.8)
    for ax in axes:
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig7_features.png", dpi=170)
    plt.close(fig)

    (out / "results.json").write_text(json.dumps(jsonable(results), indent=2))
    print(f"\nBest model by cross-validated F1: {best_name}")
    print(f"Saved results and figures to {out.resolve()}")


if __name__ == "__main__":
    main()
