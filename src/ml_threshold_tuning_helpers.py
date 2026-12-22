"""Select PCC decision thresholds and evaluate saved modeling pipelines.

Start with run_threshold_tuning_workflow:
    saved models -> training OOF probabilities -> threshold selection
    -> held-out test evaluation -> exports.

The default strategy maximizes precision with OOF recall >= 0.80.

Sections follow the flow from data access and metrics through threshold
selection, evaluation, plotting, output preparation, and the main workflow.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ml_shared_helpers import make_safe_filename_text


# Data access
# -----------

def get_period_specific_pcc_name(pcc_name_or_base, period_name):
    """Convert base PCC names into period-specific PCC label names.

    Called throughout threshold tuning to match train/test dict keys.
    """
    return f"{pcc_name_or_base.split('_period_')[0]}_{period_name}"


def get_xy_for_pcc_period(pcc_name_or_base, period_name, modeling_train_test_dict_all_periods):
    """Retrieve saved train/test data for one PCC-period.

    Called by individual-model and workflow functions before OOF/test evaluation.
    """
    pcc_period_name = get_period_specific_pcc_name(pcc_name_or_base, period_name)
    pcc_datasets = modeling_train_test_dict_all_periods[period_name][pcc_period_name]
    return (
        pcc_period_name,
        pcc_datasets["X_train"],
        pd.Series(pcc_datasets["y_train"]),
        pcc_datasets["X_test"],
        pd.Series(pcc_datasets["y_test"]),
    )


# Metric calculations
# -------------------

def safe_divide(a, b):
    """Divide safely when denominators may be zero.

    Used by metric and threshold-curve calculations.
    """
    return a / b if b > 0 else np.nan


def confusion_counts(y_true, y_pred):
    """Calculate confusion matrix counts with fixed class labels.

    Used by threshold-dependent metrics, including one-class edge cases.
    """
    return [int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]


def probability_metrics(y_true, y_score):
    # Step 1. Standardize inputs and calculate test/train prevalence.
    """Calculate threshold-independent probability metrics.

    Used for final held-out test AUPRC/AUROC/lift/Brier score.
    """
    y_true = pd.Series(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    prevalence = float(y_true.mean())
    out = {"AUROC": np.nan, "AUPRC": np.nan, "AUPRC_lift": np.nan, "normalized_AUPRC": np.nan, "Brier_score": np.nan}
    # Step 2. Calculate threshold-independent metrics only when both classes exist.
    if len(np.unique(y_true)) == 2:
        out["AUROC"] = roc_auc_score(y_true, y_score)
        out["AUPRC"] = average_precision_score(y_true, y_score)
        out["AUPRC_lift"] = out["AUPRC"] / prevalence if prevalence > 0 else np.nan
        out["normalized_AUPRC"] = (out["AUPRC"] - prevalence) / (1 - prevalence) if prevalence < 1 else np.nan
        out["Brier_score"] = brier_score_loss(y_true, y_score)
    return out


def threshold_metrics(y_true, y_score, threshold):
    # Step 1. Apply the frozen threshold to convert probabilities into class predictions.
    """Calculate threshold-dependent metrics for one frozen threshold.

    Used for OOF threshold curves, tuned test metrics, and 0.5 comparisons.
    """
    y_true = pd.Series(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    # Step 2. Calculate confusion-matrix counts and threshold-dependent metrics.
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    n = len(y_true)
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_ppv": precision_score(y_true, y_pred, zero_division=0),
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": safe_divide(tn, tn + fp),
        "npv": safe_divide(tn, tn + fn),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "predicted_positive_n": int(y_pred.sum()),
        "predicted_positive_rate": float(y_pred.mean()) if n else np.nan,
    }


# Confidence intervals
# --------------------

def wilson_ci(successes, total, confidence_level=0.95):
    """Calculate a Wilson confidence interval for a binomial proportion.

    Called by final_test_metric_ci for recall and precision intervals.
    """
    if total <= 0:
        return np.nan, np.nan
    z = 1.959963984540054 if confidence_level == 0.95 else 1.959963984540054
    p_hat = successes / total
    denom = 1 + z ** 2 / total
    center = (p_hat + z ** 2 / (2 * total)) / denom
    half_width = z * np.sqrt((p_hat * (1 - p_hat) / total) + (z ** 2 / (4 * total ** 2))) / denom
    return max(0, center - half_width), min(1, center + half_width)


def final_test_metric_ci(y_test, y_score, threshold, n_bootstrap=1000, random_state=42, confidence_level=0.95):
    """Calculate final held-out test metric confidence intervals.

    Called by add_final_test_metric_ci; uses Wilson intervals for recall/precision and bootstrap intervals for AUROC/AUPRC.
    """
    y_test = np.asarray(y_test).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)

    tn, fp, fn, tp = confusion_counts(y_test, y_pred)
    recall_lower, recall_upper = wilson_ci(tp, tp + fn, confidence_level)
    precision_lower, precision_upper = wilson_ci(tp, tp + fp, confidence_level)

    ci = {
        "recall_sensitivity_ci_lower": recall_lower,
        "recall_sensitivity_ci_upper": recall_upper,
        "precision_ppv_ci_lower": precision_lower,
        "precision_ppv_ci_upper": precision_upper,
        "AUROC_ci_lower": np.nan,
        "AUROC_ci_upper": np.nan,
        "AUPRC_ci_lower": np.nan,
        "AUPRC_ci_upper": np.nan,
    }

    if n_bootstrap is None or n_bootstrap <= 0:
        return ci

    rng = np.random.default_rng(random_state)
    alpha = 1 - confidence_level
    auroc_values = []
    auprc_values = []
    n = len(y_test)

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        y_b = y_test[idx]
        score_b = y_score[idx]
        if len(np.unique(y_b)) == 2:
            auroc_values.append(roc_auc_score(y_b, score_b))
            auprc_values.append(average_precision_score(y_b, score_b))

    if len(auroc_values) > 0:
        ci["AUROC_ci_lower"] = float(np.quantile(auroc_values, alpha / 2))
        ci["AUROC_ci_upper"] = float(np.quantile(auroc_values, 1 - alpha / 2))
    if len(auprc_values) > 0:
        ci["AUPRC_ci_lower"] = float(np.quantile(auprc_values, alpha / 2))
        ci["AUPRC_ci_upper"] = float(np.quantile(auprc_values, 1 - alpha / 2))

    return ci


def add_final_test_metric_ci(metrics, y_test, test_prob, threshold, n_bootstrap=1000, random_state=42):
    """Add confidence interval columns to final held-out test metrics.

    Called after individual-model and soft-voting test evaluation.
    """
    ci = final_test_metric_ci(
        y_test=y_test,
        y_score=test_prob,
        threshold=threshold,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    metrics = metrics.copy()
    for key, value in ci.items():
        metrics[key] = value
    return metrics


# Threshold selection
# -------------------

def calculate_threshold_curve(y_true, y_score, pcc_name, period_name, model_name):
    # Step 1. Generate the precision-recall curve from OOF training probabilities only.
    """Calculate OOF metrics at each candidate decision threshold.

    Supplies both recall-constrained and maximum-F2 threshold selection.
    """
    y_true = pd.Series(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    rows = []
    # Step 2. For each candidate threshold, calculate operating characteristics.
    for t, p, r in zip(thresholds, precision[:-1], recall[:-1]):
        y_pred = (y_score >= t).astype(int)
        tn, fp, fn, tp = confusion_counts(y_true, y_pred)
        rows.append({
            "pcc_name": pcc_name, "period": period_name, "model_name": model_name,
            "threshold": float(t), "precision": float(p), "recall": float(r),
            "specificity": safe_divide(tn, tn + fp),
            "f1": safe_divide(2 * p * r, p + r),
            "f2": safe_divide(5 * p * r, 4 * p + r),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "predicted_positive_n": int(y_pred.sum()),
            "predicted_positive_rate": float(y_pred.mean()),
        })
    return pd.DataFrame(rows)


def find_max_f2_threshold(curve):
    """Return the maximum-F2 candidate, or None if unavailable.

    Used for the max_f2 strategy and as the recall-constrained fallback.
    """
    if curve.empty or curve["f2"].isna().all():
        return None
    return curve.loc[curve["f2"].astype(float).idxmax()].to_dict()


def find_recall_constrained_threshold(curve, target_recall=0.80):
    """Return the highest-precision candidate with recall >= target_recall.

    Returns None when no eligible candidate is available.
    """
    if curve.empty:
        return None
    eligible = curve[curve["recall"] >= target_recall].copy()
    if eligible.empty:
        return None
    return eligible.loc[eligible["precision"].astype(float).idxmax()].to_dict()


def make_threshold_summary(pcc_name, period_name, model_name, y_train, curve, splits_used, threshold_strategy="recall_constrained", target_recall=0.80):
    # Step 1. Calculate both candidate thresholds from OOF training predictions.
    """Report both threshold strategies and select the frozen OOF threshold.

    By default, maximize precision with recall >= target_recall. The max_f2
    strategy maximizes F2 and also provides the recall-constrained fallback.
    """
    max_f2 = find_max_f2_threshold(curve)
    recall_constrained = find_recall_constrained_threshold(curve, target_recall)

    row = {
        "pcc_name": pcc_name,
        "period": period_name,
        "model_name": model_name,
        "threshold_strategy": threshold_strategy,
        "threshold_cv_splits_used": splits_used,
        "target_recall": target_recall,
        "oof_prevalence": float(pd.Series(y_train).mean()),
    }

    # Step 2. Store max-F2 threshold values for reporting.
    if max_f2 is None:
        row.update({"max_f2_threshold": np.nan, "max_f2_precision": np.nan, "max_f2_recall": np.nan, "max_f2_f2": np.nan})
    else:
        row.update({
            "max_f2_threshold": max_f2["threshold"],
            "max_f2_precision": max_f2["precision"],
            "max_f2_recall": max_f2["recall"],
            "max_f2_f2": max_f2["f2"],
        })

    # Step 3. Store recall-constrained threshold values for reporting.
    if recall_constrained is None:
        row.update({
            "recall_constraint_threshold": np.nan,
            "recall_constraint_precision": np.nan,
            "recall_constraint_recall": np.nan,
            "recall_constraint_f2": np.nan,
        })
    else:
        row.update({
            "recall_constraint_threshold": recall_constrained["threshold"],
            "recall_constraint_precision": recall_constrained["precision"],
            "recall_constraint_recall": recall_constrained["recall"],
            "recall_constraint_f2": recall_constrained["f2"],
        })

    # Step 4. Choose the final frozen threshold.
    if threshold_strategy == "max_f2":
        selected = max_f2
    else:
        selected = recall_constrained if recall_constrained is not None else max_f2

    if selected is None:
        row.update({"threshold_status": "no valid threshold", "best_threshold": np.nan, "oof_precision": np.nan, "oof_recall": np.nan, "oof_specificity": np.nan, "oof_f1": np.nan, "oof_f2": np.nan, "oof_tp": np.nan, "oof_fp": np.nan, "oof_tn": np.nan, "oof_fn": np.nan})
    else:
        status = "ok" if not (threshold_strategy != "max_f2" and recall_constrained is None) else "recall constraint unavailable; used max_f2"
        row.update({
            "threshold_status": status,
            "best_threshold": selected["threshold"],
            "oof_precision": selected["precision"],
            "oof_recall": selected["recall"],
            "oof_specificity": selected["specificity"],
            "oof_f1": selected["f1"],
            "oof_f2": selected["f2"],
            "oof_tp": selected["tp"],
            "oof_fp": selected["fp"],
            "oof_tn": selected["tn"],
            "oof_fn": selected["fn"],
        })

    return row


# Model evaluation
# ----------------

def get_threshold_cv(y_train, threshold_cv_splits=5, threshold_random_state=42):
    """Create threshold-tuning StratifiedKFold safely.

    Called before generating OOF probabilities.
    """
    y_train = pd.Series(y_train).astype(int)
    counts = y_train.value_counts()
    if len(counts) < 2:
        return None, 0, "one-class training data"
    splits = min(threshold_cv_splits, int(counts.min()))
    if splits < 2:
        return None, splits, "insufficient class count for CV"
    return StratifiedKFold(n_splits=splits, shuffle=True, random_state=threshold_random_state), splits, "ok"


def generate_oof_probabilities(best_pipeline, X_train, y_train, model_name, threshold_cv_splits=5, threshold_random_state=42, threshold_n_jobs=1):
    # Step 1. Create a safe stratified CV splitter for threshold tuning.
    """Generate OOF probabilities using the frozen best pipeline specification.

    Core training-only threshold tuning step; does not rerun search.
    """
    cv, splits, status = get_threshold_cv(y_train, threshold_cv_splits, threshold_random_state)
    if cv is None:
        return None, splits, status
    if not hasattr(best_pipeline.named_steps["model"], "predict_proba"):
        return None, splits, f"{model_name} lacks predict_proba"
    # Step 2. Generate out-of-fold probabilities from cloned fixed best pipelines.
    print(f"Generating {splits}-fold OOF probabilities for {model_name}...")
    oof = cross_val_predict(clone(best_pipeline), X_train, y_train, cv=cv, method="predict_proba", n_jobs=threshold_n_jobs)[:, 1]
    # Step 3. Run QC checks to verify OOF probabilities are complete and valid.
    assert len(oof) == len(y_train)
    assert np.isfinite(oof).all()
    assert np.all((oof >= 0) & (oof <= 1))
    return oof, splits, status


def predict_test_probability(best_pipeline, X_test, model_name):
    """Predict held-out test probabilities from the saved best pipeline.

    Called during final held-out test evaluation for each model.
    """
    if not hasattr(best_pipeline.named_steps["model"], "predict_proba"):
        raise AttributeError(f"{model_name} does not expose predict_proba.")
    return best_pipeline.predict_proba(X_test)[:, 1]


def evaluate_test_probabilities(y_test, test_prob, threshold, pcc_name, period_name, model_name, reused_test_probability=False):
    """Evaluate held-out test probabilities at the frozen threshold.

    Exported as test_metrics_tuned.
    """
    y_test = pd.Series(y_test).astype(int)
    row = {"pcc_name": pcc_name, "period": period_name, "model_name": model_name, "threshold": threshold, "n_test": int(len(y_test)), "n_positive": int(y_test.sum()), "prevalence": float(y_test.mean()), "reused_test_probability": reused_test_probability}
    row.update(probability_metrics(y_test, test_prob))
    row.update(threshold_metrics(y_test, test_prob, threshold))
    return pd.DataFrame([row])


def make_test_predictions_df(y_test, test_prob, threshold, pcc_name, period_name, model_name):
    """Create patient/sample-level tuned predictions.

    Exported as test_predictions_tuned.
    """
    row_id = y_test.index if hasattr(y_test, "index") else np.arange(len(y_test))
    y_score = np.asarray(test_prob, dtype=float)
    return pd.DataFrame({"row_id": row_id, "pcc_name": pcc_name, "period": period_name, "model_name": model_name, "y_true": np.asarray(y_test), "y_score": y_score, "threshold": threshold, "y_pred_0_5": (y_score >= 0.5).astype(int), "y_pred_tuned": (y_score >= threshold).astype(int)})


def get_old_threshold_metrics(random_search_results_by_pcc, pcc_name_or_base, period_name, model_name):
    """Retrieve original threshold-0.5 metrics.

    Used by threshold_comparison output.
    """
    tm = random_search_results_by_pcc.get(pcc_name_or_base, {}).get(period_name, {}).get("test_metrics")
    if tm is None or tm.empty:
        return None
    rows = tm[tm["model_name"] == model_name]
    return None if rows.empty else rows.iloc[0].to_dict()


def compare_thresholds(random_search_results_by_pcc, pcc_name_or_base, pcc_name, period_name, model_name, y_test, test_prob, new_threshold, new_metrics):
    """Compare original 0.5 threshold with tuned threshold.

    Exported as threshold_comparison.
    """
    old = get_old_threshold_metrics(random_search_results_by_pcc, pcc_name_or_base, period_name, model_name)
    old_calc = threshold_metrics(y_test, test_prob, 0.5)
    prob = probability_metrics(y_test, test_prob)

    def old_or_calc(key):
        return old.get(key, old_calc[key]) if old is not None else old_calc[key]

    old_recall = old_or_calc("recall_sensitivity")
    old_precision = old_or_calc("precision_ppv")
    old_specificity = old_or_calc("specificity")
    old_f2 = old_or_calc("f2")

    return pd.DataFrame([{
        "pcc_name": pcc_name,
        "period": period_name,
        "model_name": model_name,
        "old_threshold": 0.5,
        "new_threshold": new_threshold,
        "old_recall": old_recall,
        "new_recall": new_metrics["recall_sensitivity"],
        "delta_recall": new_metrics["recall_sensitivity"] - old_recall,
        "old_precision": old_precision,
        "new_precision": new_metrics["precision_ppv"],
        "delta_precision": new_metrics["precision_ppv"] - old_precision,
        "old_specificity": old_specificity,
        "new_specificity": new_metrics["specificity"],
        "delta_specificity": new_metrics["specificity"] - old_specificity,
        "old_f2": old_f2,
        "new_f2": new_metrics["f2"],
        "delta_f2": new_metrics["f2"] - old_f2,
        "AUROC": prob["AUROC"],
        "AUPRC": prob["AUPRC"],
        "AUPRC_lift": prob["AUPRC_lift"],
        "Brier_score": prob["Brier_score"],
    }])


def make_calibration_data(y_true, y_score, pcc_name, period_name, model_name, n_bins=10):
    """Create calibration-bin data for later plotting.

    Exported as calibration_data without generating figures.
    """
    df = pd.DataFrame({"y_true": np.asarray(y_true).astype(int), "y_score": np.asarray(y_score, dtype=float)})
    df = df[np.isfinite(df["y_score"])].copy()
    if df.empty:
        return pd.DataFrame()
    bins = min(n_bins, df["y_score"].nunique())
    df["calibration_bin"] = 0 if bins < 2 else pd.qcut(df["y_score"], q=bins, labels=False, duplicates="drop")
    out = df.groupby("calibration_bin", dropna=False).agg(mean_predicted_probability=("y_score", "mean"), observed_event_rate=("y_true", "mean"), bin_count=("y_true", "size"), min_predicted_probability=("y_score", "min"), max_predicted_probability=("y_score", "max")).reset_index()
    out.insert(0, "model_name", model_name)
    out.insert(0, "period", period_name)
    out.insert(0, "pcc_name", pcc_name)
    return out


# Plotting and reporting
# ----------------------

def make_pr_curve_filename(pcc_name, period, model_name):
    """Create a safe PNG filename for a precision-recall curve.

    Called when saving and later displaying PR curve plots.
    """
    safe_pcc_name = make_safe_filename_text(str(pcc_name).replace("_period_", "_"))
    safe_period = make_safe_filename_text(str(period))
    safe_model_name = make_safe_filename_text(str(model_name))
    return f"PR_curve_{safe_pcc_name}_{safe_period}_{safe_model_name}.png"


def plot_precision_recall_thresholds(y_true,
                                     y_score,
                                     pcc_name,
                                     period,
                                     model_name,
                                     best_threshold,
                                     max_f2_threshold=None,
                                     recall_constraint_threshold=None,
                                     target_recall=0.80,
                                     save_path=None,
                                     show=False):
    # Step 1. Recreate PR curve values from OOF training predictions.
    """Plot the OOF precision-recall curve and selected operating threshold.

    Called during threshold tuning to save publication-quality PR curve PNG files.
    """
    y_true = pd.Series(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    curve_df = calculate_threshold_curve(y_true, y_score, pcc_name, period, model_name)
    prevalence = float(y_true.mean())

    # Step 2. Plot the full OOF PR curve and reference lines.
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot(recall, precision, color="#1f77b4", linewidth=2.0, label="OOF PR curve")
    ax.axhline(prevalence, color="#8c564b", linestyle=":", linewidth=1.4, label=f"Baseline precision = {prevalence:.3f}")
    ax.axvline(target_recall, color="#6c757d", linestyle="--", linewidth=1.2, label=f"Target recall = {target_recall:.2f}")

    # Step 3. Highlight the max-F2 threshold.
    threshold_to_plot = max_f2_threshold if max_f2_threshold is not None else best_threshold
    if pd.notna(threshold_to_plot) and not curve_df.empty:
        idx = (curve_df["threshold"].astype(float) - float(threshold_to_plot)).abs().idxmin()
        row = curve_df.loc[idx]
        ax.scatter(row["recall"], row["precision"], s=70, color="#d62728", zorder=4, label="Max F2")
        ax.annotate(
            "Max F2\n"
            f"Threshold = {row['threshold']:.3f}\n"
            f"Recall = {row['recall']:.2f}\n"
            f"Precision = {row['precision']:.2f}\n"
            f"F2 = {row['f2']:.2f}",
            xy=(row["recall"], row["precision"]),
            xytext=(12, 12),
            textcoords="offset points",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#d62728", "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.0},
        )

    # Step 4. Highlight the recall-constrained threshold.
    if recall_constraint_threshold is not None and pd.notna(recall_constraint_threshold) and not curve_df.empty:
        idx = (curve_df["threshold"].astype(float) - float(recall_constraint_threshold)).abs().idxmin()
        row = curve_df.loc[idx]
        ax.scatter(row["recall"], row["precision"], s=70, color="#2ca02c", zorder=4, label=f"Recall >= {target_recall:.2f}")
        ax.annotate(
            f"Recall >= {target_recall:.2f}\n"
            f"Threshold = {row['threshold']:.3f}\n"
            f"Recall = {row['recall']:.2f}\n"
            f"Precision = {row['precision']:.2f}",
            xy=(row["recall"], row["precision"]),
            xytext=(12, -58),
            textcoords="offset points",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#2ca02c", "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": "#2ca02c", "lw": 1.0},
        )

    title_pcc = str(pcc_name).split("_period_")[0].replace("pcc_", "")
    period_value = str(period).replace("period_", "")
    if "_to_" in period_value:
        period_start, period_end = period_value.split("_to_", 1)
        title_period = f"{period_start}-{period_end} Days"
    else:
        title_period = period_value
    ax.set_title(f"Precision-Recall Curve\n{title_pcc} | {title_period} | {model_name}", fontsize=12, pad=12)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, min(1.02, max(precision.max() * 1.08, prevalence * 3, 0.12)))
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.legend(loc="best", frameon=True, fontsize=8)
    fig.tight_layout()

    # Step 5. Save the figure and close it unless interactive display is requested.
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=500, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return str(save_path) if save_path is not None else None


def print_final_test_metrics(metrics, threshold):
    """Print the key final held-out test metrics for progress monitoring.

    Called after each individual model and soft-voting evaluation.
    """
    row = metrics.iloc[0]
    print(
        f"Selected threshold: {threshold:.6f}. "
        f"Final test recall: {row['recall_sensitivity']:.4f}. "
        f"Final test precision: {row['precision_ppv']:.4f}. "
        f"Final test AUPRC: {row['AUPRC']:.4f} "
        f"({row['AUPRC_ci_lower']:.4f} - {row['AUPRC_ci_upper']:.4f}). "
        f"Final test AUPRC lift: {row['AUPRC_lift']:.4f}. "
        f"Final test AUROC: {row['AUROC']:.4f} "
        f"({row['AUROC_ci_lower']:.4f} - {row['AUROC_ci_upper']:.4f})."
    )


# Output preparation
# ------------------

def combine_period_outputs(period_outputs):
    """Stack period/model outputs into workbook sheets for one PCC.

    Called before exporting each PCC threshold workbook.
    """
    sheets = ["threshold_summary", "threshold_curve", "test_metrics_tuned", "test_predictions_tuned", "threshold_comparison", "soft_voting_threshold", "calibration_data"]
    combined = {}
    for sheet in sheets:
        dfs = []
        for period_dict in period_outputs.values():
            for result in period_dict.values():
                df = result.get(sheet)
                if df is not None and len(df) > 0:
                    dfs.append(df.copy())
        combined[sheet] = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    return combined


def export_threshold_results(output_dfs, output_excel):
    """Export threshold outputs to one workbook per PCC.

    Called after each PCC is processed.
    """
    output_excel = Path(output_excel)
    output_excel.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_excel, engine="xlsxwriter") as writer:
        for sheet_name, df in output_dfs.items():
            if df is not None and len(df) > 0:
                df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
    print(f"Exported: {output_excel}")


# Workflow
# --------

def tune_threshold_for_model(pcc_name_or_base, period_name, model_name, model_result, modeling_train_test_dict_all_periods, random_search_results_by_pcc, threshold_cv_splits=5, threshold_random_state=42, threshold_n_jobs=1, threshold_strategy="recall_constrained", target_recall=0.80, calibration_n_bins=10, threshold_plot_dir=None, save_pr_plots=True, show_pr_plots=False, final_ci_bootstrap_iterations=1000, final_ci_random_state=42):
    # Step 1. Load the saved train/test split and fixed best pipeline for this PCC-period-model.
    """Tune threshold for one already-selected model.

    Called by the main workflow for each PCC-period-model.
    """
    pcc_period_name, X_train, y_train, X_test, y_test = get_xy_for_pcc_period(pcc_name_or_base, period_name, modeling_train_test_dict_all_periods)
    best_pipeline = model_result["best_pipeline"]
    # Step 2. Generate OOF training probabilities for threshold selection.
    oof, splits, status = generate_oof_probabilities(best_pipeline, X_train, y_train, model_name, threshold_cv_splits, threshold_random_state, threshold_n_jobs)
    if oof is None:
        row = {"pcc_name": pcc_period_name, "period": period_name, "model_name": model_name, "threshold_status": status, "threshold_cv_splits_used": splits}
        return {"status": status, "threshold_summary": pd.DataFrame([row]), "threshold_curve": pd.DataFrame(), "test_metrics_tuned": pd.DataFrame(), "test_predictions_tuned": pd.DataFrame(), "threshold_comparison": pd.DataFrame(), "calibration_data": pd.DataFrame(), "oof_prob": None, "test_prob": None, "best_threshold": np.nan, "pr_curve_path": None}
    # Step 3. Build the OOF threshold curve and select the frozen threshold.
    curve = calculate_threshold_curve(y_train, oof, pcc_period_name, period_name, model_name)
    summary = make_threshold_summary(pcc_period_name, period_name, model_name, y_train, curve, splits, threshold_strategy, target_recall)
    threshold = summary["best_threshold"]
    # Step 4. Predict held-out test probabilities, then evaluate the frozen threshold.
    test_prob = predict_test_probability(best_pipeline, X_test, model_name)
    metrics = evaluate_test_probabilities(y_test, test_prob, threshold, pcc_period_name, period_name, model_name, False)
    metrics = add_final_test_metric_ci(metrics, y_test, test_prob, threshold, final_ci_bootstrap_iterations, final_ci_random_state)
    comparison = compare_thresholds(random_search_results_by_pcc, pcc_name_or_base, pcc_period_name, period_name, model_name, y_test, test_prob, threshold, metrics.iloc[0].to_dict())
    # Step 5. Create comparison, calibration, and optional PR-curve plot outputs.
    calibration = make_calibration_data(y_test, test_prob, pcc_period_name, period_name, model_name, calibration_n_bins)
    pr_curve_path = None
    if save_pr_plots and threshold_plot_dir is not None:
        pr_curve_path = plot_precision_recall_thresholds(
            y_true=y_train,
            y_score=oof,
            pcc_name=pcc_period_name,
            period=period_name,
            model_name=model_name,
            best_threshold=threshold,
            max_f2_threshold=summary.get("max_f2_threshold"),
            recall_constraint_threshold=summary.get("recall_constraint_threshold"),
            target_recall=target_recall,
            save_path=Path(threshold_plot_dir) / make_pr_curve_filename(pcc_period_name, period_name, model_name),
            show=show_pr_plots,
        )
        summary["pr_curve_path"] = pr_curve_path
    print_final_test_metrics(metrics, threshold)
    return {"status": "ok", "threshold_summary": pd.DataFrame([summary]), "threshold_curve": curve, "test_metrics_tuned": metrics, "test_predictions_tuned": make_test_predictions_df(y_test, test_prob, threshold, pcc_period_name, period_name, model_name), "threshold_comparison": comparison, "calibration_data": calibration, "oof_prob": oof, "test_prob": test_prob, "best_threshold": threshold, "pr_curve_path": pr_curve_path}


def tune_soft_voting_threshold(pcc_name_or_base, period_name, y_train, y_test, model_oof, model_test, random_search_results_by_pcc, soft_voting_model_names=None, threshold_strategy="recall_constrained", target_recall=0.80, calibration_n_bins=10, threshold_plot_dir=None, save_pr_plots=True, show_pr_plots=False, final_ci_bootstrap_iterations=1000, final_ci_random_state=42):
    # Step 1. Identify component models with both OOF and held-out test probabilities.
    """Tune a separate threshold for soft voting using OOF ensemble scores.

    Called once per PCC-period after individual model OOF scores are generated.
    """
    if soft_voting_model_names is None:
        soft_voting_model_names = ["Elastic Logistic Regression", "XGBoost", "HistGradientBoosting"]
    available = {m: p for m, p in model_oof.items() if p is not None and m in model_test}
    members = [m for m in soft_voting_model_names if m in available] or list(available.keys())
    if len(members) == 0:
        return None
    # Step 2. Average component probabilities to create OOF and test soft-voting scores.
    oof = np.mean(np.vstack([available[m] for m in members]), axis=0)
    test_prob = np.mean(np.vstack([model_test[m] for m in members]), axis=0)
    pcc_period_name = get_period_specific_pcc_name(pcc_name_or_base, period_name)
    model_name = "Soft Voting Ensemble"
    # Step 3. Select a separate soft-voting threshold using only OOF soft-voting scores.
    curve = calculate_threshold_curve(y_train, oof, pcc_period_name, period_name, model_name)
    summary = make_threshold_summary(pcc_period_name, period_name, model_name, y_train, curve, np.nan, threshold_strategy, target_recall)
    summary["ensemble_members"] = ", ".join(members)
    threshold = summary["best_threshold"]
    # Step 4. Apply the frozen soft-voting threshold to the held-out test probabilities.
    metrics = evaluate_test_probabilities(y_test, test_prob, threshold, pcc_period_name, period_name, model_name, False)
    metrics = add_final_test_metric_ci(metrics, y_test, test_prob, threshold, final_ci_bootstrap_iterations, final_ci_random_state)
    metrics["ensemble_members"] = ", ".join(members)
    comparison = compare_thresholds(random_search_results_by_pcc, pcc_name_or_base, pcc_period_name, period_name, model_name, y_test, test_prob, threshold, metrics.iloc[0].to_dict())
    calibration = make_calibration_data(y_test, test_prob, pcc_period_name, period_name, model_name, calibration_n_bins)
    pr_curve_path = None
    if save_pr_plots and threshold_plot_dir is not None:
        pr_curve_path = plot_precision_recall_thresholds(
            y_true=y_train,
            y_score=oof,
            pcc_name=pcc_period_name,
            period=period_name,
            model_name=model_name,
            best_threshold=threshold,
            max_f2_threshold=summary.get("max_f2_threshold"),
            recall_constraint_threshold=summary.get("recall_constraint_threshold"),
            target_recall=target_recall,
            save_path=Path(threshold_plot_dir) / make_pr_curve_filename(pcc_period_name, period_name, model_name),
            show=show_pr_plots,
        )
        summary["pr_curve_path"] = pr_curve_path
    print_final_test_metrics(metrics, threshold)
    return {"status": "ok", "threshold_summary": pd.DataFrame([summary]), "threshold_curve": curve, "test_metrics_tuned": metrics, "test_predictions_tuned": make_test_predictions_df(y_test, test_prob, threshold, pcc_period_name, period_name, model_name), "threshold_comparison": comparison, "soft_voting_threshold": pd.DataFrame([summary]), "calibration_data": calibration, "oof_prob": oof, "test_prob": test_prob, "best_threshold": threshold, "ensemble_members": members, "pr_curve_path": pr_curve_path}


def run_threshold_tuning_workflow(random_search_best_fitted_per_model_by_pcc, random_search_results_by_pcc, modeling_train_test_dict_all_periods, output_dir, threshold_output_pickle, pcc_subset=None, threshold_cv_splits=5, threshold_random_state=42, threshold_n_jobs=1, threshold_strategy="recall_constrained", target_recall=0.80, calibration_n_bins=10, soft_voting_model_names=None, threshold_plot_dir=None, save_pr_plots=True, show_pr_plots=False, final_ci_bootstrap_iterations=1000, final_ci_random_state=42):
    # Step 1. Set run options and output locations.
    """Tune decision thresholds and evaluate saved models across PCCs and periods.

    Generate out-of-fold (OOF) training probabilities from each saved pipeline
    specification, select a threshold, then evaluate held-out test probabilities
    at that frozen threshold. Also tune a soft-voting ensemble independently.
    Hyperparameter search is not repeated.

    Parameters
    ----------
    random_search_best_fitted_per_model_by_pcc : dict
        Saved model results indexed by PCC, period, and model name, containing
        the fitted pipelines consumed by tune_threshold_for_model.
    random_search_results_by_pcc : dict
        Original modeling results for comparison against threshold 0.5.
    modeling_train_test_dict_all_periods : dict
        Saved train/test data resolved by get_xy_for_pcc_period.
    output_dir : path-like
        Destination for one Excel workbook per PCC.
    threshold_output_pickle : path-like
        Checkpoint file overwritten after each completed PCC.
    pcc_subset : iterable, optional
        PCC keys to process; defaults to all saved PCCs.
    threshold_cv_splits, threshold_random_state, threshold_n_jobs : int
        OOF cross-validation options. Splits are reduced for rare classes.
    threshold_strategy : str, default="recall_constrained"
        Maximize precision subject to OOF recall >= target_recall. Set to
        "max_f2" to maximize F2 instead. Maximum F2 is also the fallback
        when no candidate meets the recall constraint.
    target_recall : float, default=0.80
        Minimum OOF recall for recall-constrained threshold selection.
    calibration_n_bins : int, default=10
        Number of bins for exported calibration data.
    soft_voting_model_names : sequence of str, optional
        Models eligible for soft voting; the helper supplies defaults.
    threshold_plot_dir : path-like, optional
        Plot destination; defaults to output_dir / "Threshold Plots".
    save_pr_plots, show_pr_plots : bool
        Control saving and displaying OOF precision-recall plots.
    final_ci_bootstrap_iterations, final_ci_random_state : int
        Bootstrap options for final test AUROC/AUPRC confidence intervals.

    Returns
    -------
    dict
        "threshold_results_by_pcc": nested PCC/period/model results.
        "threshold_curves_by_pcc": per-PCC threshold-curve DataFrames.
        "threshold_test_metrics_by_pcc": per-PCC test-metric DataFrames.
        "threshold_test_predictions_by_pcc": per-PCC prediction DataFrames.
        "threshold_qc": DataFrame of per-model processing statuses.

    Notes
    -----
    Threshold selection uses training OOF predictions, not held-out labels.
    Writes Excel workbooks, optional PNG plots, and a pickle checkpoint.
    """
    if soft_voting_model_names is None:
        soft_voting_model_names = ["Elastic Logistic Regression", "XGBoost", "HistGradientBoosting"]
    if pcc_subset is None:
        pcc_subset = list(random_search_best_fitted_per_model_by_pcc.keys())

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    threshold_plot_dir = Path(threshold_plot_dir) if threshold_plot_dir is not None else output_dir / "Threshold Plots"
    if save_pr_plots:
        threshold_plot_dir.mkdir(parents=True, exist_ok=True)

    threshold_results_by_pcc = {}
    threshold_curves_by_pcc = {}
    threshold_test_metrics_by_pcc = {}
    threshold_test_predictions_by_pcc = {}
    threshold_qc_rows = []
    print("Complete step 1: set run options and output locations.")

    # Step 2. Process each PCC across its available periods.
    for pcc_i, pcc_name_or_base in enumerate(pcc_subset, start=1):
        print(f"\n========== PCC {pcc_i}/{len(pcc_subset)}: {pcc_name_or_base} ==========")
        pcc_results = {}

        for period_name, model_results in random_search_best_fitted_per_model_by_pcc[pcc_name_or_base].items():
            print(f"\nPeriod: {period_name}")
            pcc_period_name, X_train, y_train, X_test, y_test = get_xy_for_pcc_period(pcc_name_or_base, period_name, modeling_train_test_dict_all_periods)
            print("Complete step 2: loaded train/test data for this PCC-period.")
            pcc_results[period_name] = {}
            model_oof = {}
            model_test = {}

            # Step 3. Tune each selected model separately.
            for model_name, model_result in model_results.items():
                print(f"\nModel: {model_name}")
                result = tune_threshold_for_model(
                    pcc_name_or_base=pcc_name_or_base,
                    period_name=period_name,
                    model_name=model_name,
                    model_result=model_result,
                    modeling_train_test_dict_all_periods=modeling_train_test_dict_all_periods,
                    random_search_results_by_pcc=random_search_results_by_pcc,
                    threshold_cv_splits=threshold_cv_splits,
                    threshold_random_state=threshold_random_state,
                    threshold_n_jobs=threshold_n_jobs,
                    threshold_strategy=threshold_strategy,
                    target_recall=target_recall,
                    calibration_n_bins=calibration_n_bins,
                    threshold_plot_dir=threshold_plot_dir,
                    save_pr_plots=save_pr_plots,
                    show_pr_plots=show_pr_plots,
                    final_ci_bootstrap_iterations=final_ci_bootstrap_iterations,
                    final_ci_random_state=final_ci_random_state,
                )
                pcc_results[period_name][model_name] = result
                model_oof[model_name] = result.get("oof_prob")
                if result.get("test_prob") is not None:
                    model_test[model_name] = result.get("test_prob")
                threshold_qc_rows.append({"pcc_name": pcc_period_name, "period": period_name, "model_name": model_name, "status": result.get("status")})
                print(f"Complete step 3: tuned threshold and evaluated {model_name}.")

            # Step 4. Tune soft voting from the available individual-model probabilities.
            print("\nModel: Soft Voting Ensemble")
            soft = tune_soft_voting_threshold(
                pcc_name_or_base=pcc_name_or_base,
                period_name=period_name,
                y_train=y_train,
                y_test=y_test,
                model_oof=model_oof,
                model_test=model_test,
                random_search_results_by_pcc=random_search_results_by_pcc,
                soft_voting_model_names=soft_voting_model_names,
                threshold_strategy=threshold_strategy,
                target_recall=target_recall,
                calibration_n_bins=calibration_n_bins,
                threshold_plot_dir=threshold_plot_dir,
                save_pr_plots=save_pr_plots,
                show_pr_plots=show_pr_plots,
                final_ci_bootstrap_iterations=final_ci_bootstrap_iterations,
                final_ci_random_state=final_ci_random_state,
            )
            if soft is not None:
                pcc_results[period_name]["Soft Voting Ensemble"] = soft
                threshold_qc_rows.append({"pcc_name": pcc_period_name, "period": period_name, "model_name": "Soft Voting Ensemble", "status": soft.get("status")})
            print("Complete step 4: tuned threshold and evaluated soft voting ensemble.")

        # Step 5. Export and checkpoint after each PCC.
        combined = combine_period_outputs(pcc_results)
        threshold_results_by_pcc[pcc_name_or_base] = pcc_results
        threshold_curves_by_pcc[pcc_name_or_base] = combined["threshold_curve"]
        threshold_test_metrics_by_pcc[pcc_name_or_base] = combined["test_metrics_tuned"]
        threshold_test_predictions_by_pcc[pcc_name_or_base] = combined["test_predictions_tuned"]

        output_excel = output_dir / f"ML Threshold Tuning across periods_{make_safe_filename_text(pcc_name_or_base)}.xlsx"
        export_threshold_results(combined, output_excel)

        with open(threshold_output_pickle, "wb") as f:
            pickle.dump({
                "threshold_results_by_pcc": threshold_results_by_pcc,
                "threshold_curves_by_pcc": threshold_curves_by_pcc,
                "threshold_test_metrics_by_pcc": threshold_test_metrics_by_pcc,
                "threshold_test_predictions_by_pcc": threshold_test_predictions_by_pcc,
                "threshold_qc": pd.DataFrame(threshold_qc_rows),
            }, f)
        print("Complete step 5: exported workbook and checkpointed threshold output pickle for this PCC.")

    return {
        "threshold_results_by_pcc": threshold_results_by_pcc,
        "threshold_curves_by_pcc": threshold_curves_by_pcc,
        "threshold_test_metrics_by_pcc": threshold_test_metrics_by_pcc,
        "threshold_test_predictions_by_pcc": threshold_test_predictions_by_pcc,
        "threshold_qc": pd.DataFrame(threshold_qc_rows),
    }
