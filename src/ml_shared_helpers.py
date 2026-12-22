"""Shared feature-selection, model-search, and evaluation helpers for PCC machine-learning workflow.

Wworkflow: run_boruta -> run_randomized_search_for_models ->
evaluate_saved_best_models_on_test -> add_identifiers_to_output_dfs ->
export_pipeline_output.

Boruta rankings are computed before search and supplied to FixedTopKSelector.
Search tunes the retained feature count and model parameters using stratified
cross-validation, with average precision as the default scoring objective.
Decision-threshold tuning is implemented in ml_threshold_tuning_helpers.

Sections cover general utilities, feature selection, model search, held-out
test evaluation, and output preparation.
"""

import copy
import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from boruta import BorutaPy
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from IPython.display import display
except Exception:
    display = print


# General utilities
# -----------------

def format_elapsed_time(elapsed_seconds):
    """Format elapsed seconds into a readable time string.

    Called when printing model-search progress and runtime summaries.
    """
    elapsed_seconds = int(round(elapsed_seconds))
    hours = elapsed_seconds // 3600
    minutes = (elapsed_seconds % 3600) // 60
    seconds = elapsed_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def make_safe_filename_text(text):
    """Convert PCC or period text into a Windows-safe filename component.

    Called when automatically naming per-outcome Excel output files.
    """
    invalid_chars = '<>:"/\\|?*'
    safe_text = str(text)
    for invalid_char in invalid_chars:
        safe_text = safe_text.replace(invalid_char, '-')
    safe_text = safe_text.strip().rstrip('.')
    return safe_text



# Feature selection
# -----------------

def run_boruta(X_train, y_train, random_state=42):
    """Rank training features with Boruta and a balanced random forest.

    X_train must be a DataFrame; y_train supplies its training labels.
    Returns a DataFrame with feature names, Boruta ranks, confirmed/tentative
    flags, and a deterministic order sorted by rank and feature name.
    The resulting ranking is fixed before cross-validation model search.
    """
    rf_for_boruta = RandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state
    )
    boruta = BorutaPy(
        estimator=rf_for_boruta, 
        n_estimators='auto',  # Boruta can auto-tune the number of estimators
        max_iter=30,
        random_state= random_state,
    )

    boruta.fit(X_train.values, np.asarray(y_train))

    ranking_df = pd.DataFrame({
        "feature": X_train.columns,
        "boruta_ranking": boruta.ranking_,
        "boruta_confirmed": boruta.support_,
        "boruta_tentative": boruta.support_weak_
    })

    ranking_df = ranking_df.sort_values(
        by=["boruta_ranking", "feature"],
        ascending=[True, True]
    ).reset_index(drop=True)

    ranking_df["boruta_order"] = np.arange(1, len(ranking_df) + 1)

    return ranking_df


class FixedTopKSelector(BaseEstimator, TransformerMixin):
    """Select the top k features from a fixed Boruta ranking.

    Scikit-learn transformer used as the selector step in search pipelines.
    fit expects a DataFrame with feature names and stores selected column
    positions; transform accepts either a DataFrame or an array.
    The ranking is supplied externally rather than recomputed during fit.
    """
    def __init__(self, ranking_df, k=20):
        self.ranking_df = ranking_df
        self.k = k

    def fit(self, X, y=None):
        # Store feature positions for the selected top k features.
        
        self.feature_names_in_ = np.array(X.columns)

        self.selected_features_ = (
            self.ranking_df
            .sort_values(
                by=["boruta_ranking", "feature"],
                ascending=[True, True]
            )
            .head(self.k)["feature"]
            .tolist()
        )
        # Convert selected feature names into column positions. This allows the selector to work after sklearn passes arrays through the pipeline.
        self.selected_idx_ = [list(self.feature_names_in_).index(feature)
                              for feature in self.selected_features_]
        return self

    def transform(self, X):
        # Return only the selected top k columns
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, self.selected_idx_]
        return X[:, self.selected_idx_]

    def get_feature_names_out(self, input_features=None):
        # Return selected feature names for export and interpretation
        return np.array(self.selected_features_)


# Model search
# ------------

def extract_cv_performance_by_k(grid_search, model_name):
    """Summarize the best cross-validation score for each tested K value.

    Called after each model search to create the CV performance by K output sheet.
    """
    cv_results_df = pd.DataFrame(grid_search.cv_results_)

    idx_best_per_k = (
        cv_results_df
        .groupby("param_selector__k")["mean_test_score"]
        .idxmax()
    )

    cv_k_df = (
        cv_results_df
        .loc[idx_best_per_k, [
            "param_selector__k",
            "mean_test_score",
            "std_test_score",
            "rank_test_score",
            "params"
        ]]
        .copy()
        .rename(columns={
            "param_selector__k": "K",
            "mean_test_score": "best_cv_score",
            "std_test_score": "sd_cv_score",
            "rank_test_score": "rank_cv_score",
            "params": "best_params_for_k"
        })
        .sort_values("K")
        .reset_index(drop=True)
    )

    cv_k_df["model_name"] = model_name

    return cv_k_df


def run_randomized_search_for_models(X_train, y_train,
                                     model_dict,
                                     param_distributions_dict,
                                     ranking_df,
                                     k_values,
                                     grid_n_jobs,
                                     scoring="average_precision",
                                     cv_splits=3,
                                     n_iter=30,
                                     random_state=42,
                                     verbose=3,
                                     stage_name="randomized_search"):
    # Step 1. Define stratified CV for randomized model search.
    # This keeps class balance similar across folds, which is important for rare PCC outcomes.
    """Search candidate model pipelines using fixed Boruta feature rankings.

    Each pipeline selects the top k ranked features, applies StandardScaler,
    and fits a candidate estimator. The ranking is supplied before search;
    selector__k is tuned alongside the model hyperparameters.

    Parameters
    ----------
    X_train, y_train : DataFrame and array-like
        Training features and labels. Feature names must match ranking_df.
    model_dict : dict
        Estimators keyed by model name.
    param_distributions_dict : dict
        Model-specific search spaces keyed by the same model names.
    ranking_df : DataFrame
        Fixed feature rankings produced by run_boruta.
    k_values : sequence of int
        Candidate numbers of ranked features to retain.
    grid_n_jobs : int
        Parallel worker setting passed to the search object.
    scoring : str or callable, default="average_precision"
        Cross-validation objective used to select the best pipeline.
    cv_splits : int
        Number of shuffled stratified cross-validation folds.
    random_state : int
        Random seed for reproducible cross-validation and sampling.
    n_iter : int, default=30
        Number of sampled parameter combinations per model.
    verbose : int
        Search progress verbosity.
    stage_name : str
        Label included in progress messages and output tables.

    Returns
    -------
    dict
        "all_results" maps model names to fitted pipelines and search results.
        "grid_summary" summarizes selected parameters and CV scores.
        "cv_results_full" stores all candidate results; "cv_by_k" summarizes
        performance by feature count. "computational_time" records runtimes.

    Notes
    -----
    Fits models using training data only. Held-out evaluation is performed
    separately by evaluate_saved_best_models_on_test.
    """
    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=random_state
    )

    # Step 2. Create empty lists/dicts to collect all model-level outputs from this stage.
    grid_summary_rows = []
    cv_results_full_list = []
    cv_performance_by_k_list = []
    computational_time_rows = []
    all_results = {}

    # Step 3. Loop through each model and run a separate RandomizedSearchCV.
    for model_name, model in model_dict.items():
        print(f"{stage_name}: Running {model_name}...")
        start_time = time.time()

        # Step 3a. Build the modeling pipeline using the fixed Boruta ranking.
        # Boruta is run outside RandomizedSearchCV, while selector__k is sampled inside RandomizedSearchCV.
        model_pipeline = Pipeline([
            ("selector", FixedTopKSelector(ranking_df=ranking_df)),
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        # Step 3b. Copy the model-specific parameter distributions.
        # Use a copy so adding selector__k does not modify the global distributions.
        param_distributions = copy.deepcopy(param_distributions_dict[model_name])

        # Step 3c. Add common K values to every model search space.
        param_distributions["selector__k"] = list(k_values)

        # Step 3d. Run RandomizedSearchCV for the current model.
        random_search = RandomizedSearchCV(
            estimator=model_pipeline,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            n_jobs=grid_n_jobs,
            refit=True,
            return_train_score=True,
            error_score="raise",
            random_state=random_state,
            verbose=verbose
        )


        random_search.fit(X_train, y_train)

        # Step 3e. Extract the best fitted pipeline, best K, and best CV score.
        best_pipeline = random_search.best_estimator_
        best_k = random_search.best_params_["selector__k"]
        best_cv_score = random_search.best_score_

        # Step 3f. Print the model-level best result after this model finishes.
        print(f"{stage_name}: Best result for {model_name}")
        print(f"Best CV {scoring}: {best_cv_score:.6f}")
        print(f"Best K: {best_k}")
        print(f"Best params: {random_search.best_params_}")

        # Step 3g. Save the full RandomizedSearchCV result table for detailed review/export.
        cv_results_model_df = pd.DataFrame(random_search.cv_results_)
        cv_results_model_df.insert(0, "stage", stage_name)
        cv_results_model_df.insert(1, "model_name", model_name)
        cv_results_full_list.append(cv_results_model_df)

        # Step 3h. Extract the best CV performance at each K value.
        cv_k_df = extract_cv_performance_by_k(
            grid_search=random_search,
            model_name=model_name
        )
        cv_k_df.insert(0, "stage", stage_name)
        cv_performance_by_k_list.append(cv_k_df)

        # Step 3i. Save one model-level summary row for easier model comparison.
        grid_summary_rows.append({
            "stage": stage_name,
            "model_name": model_name,
            "best_k_from_cv": best_k,
            "best_cv_score": best_cv_score,
            "best_params": random_search.best_params_,
            "n_iter_requested": n_iter,
        })

        # Step 3j. Save model-level timing.
        elapsed_time = time.time() - start_time
        elapsed_time_text = format_elapsed_time(elapsed_time)
        computational_time_rows.append({
            "stage": stage_name,
            "model_name": model_name,
            "elapsed_seconds": elapsed_time,
            "elapsed_time": elapsed_time_text,
            "n_iter_requested": n_iter,
        })
        print(f"{stage_name}: Done {model_name}. Time used: {elapsed_time_text}")

        # Step 3k. Save model objects and key results for later reuse in memory.
        all_results[model_name] = {
            "search_object": random_search,
            "grid_search": random_search,
            "best_pipeline": best_pipeline,
            "best_k": best_k,
            "best_cv_score": best_cv_score,
            "cv_results": cv_results_model_df,
            "cv_performance_by_k": cv_k_df,
        }

    # Step 4. Combine model-level outputs into final stage-level dataframes.
    output = {
        "all_results": all_results,
        "grid_summary": pd.DataFrame(grid_summary_rows),
        "cv_results_full": pd.concat(cv_results_full_list, ignore_index=True),
        "cv_by_k": pd.concat(cv_performance_by_k_list, ignore_index=True),
        "computational_time": pd.DataFrame(computational_time_rows),
    }

    return output



# Held-out test evaluation
# ------------------------

def calculate_metrics_from_predictions(y_true, y_pred, y_score=None, has_probability_score=False):
    """Calculate held-out test metrics from saved predictions and probability scores.

    Called by individual model testing and soft-voting ensemble evaluation.
    """
    y_true = pd.Series(y_true).astype(int)
    y_pred = pd.Series(y_pred).astype(int)
    prevalence = float(y_true.mean())

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_ppv": precision_score(y_true, y_pred, zero_division=0),
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else np.nan,
        "npv": tn / (tn + fn) if (tn + fn) > 0 else np.nan,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "test_prevalence": prevalence,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }

    if y_score is not None:
        y_score = pd.Series(y_score).astype(float)
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
        metrics["average_precision_auprc"] = average_precision_score(y_true, y_score)

        auprc = metrics["average_precision_auprc"]
        metrics["auprc_lift"] = auprc / prevalence if prevalence > 0 else np.nan
        metrics["normalized_auprc"] = (
            (auprc - prevalence) / (1 - prevalence)
            if prevalence < 1
            else np.nan
        )
        metrics["brier_score"] = brier_score_loss(y_true, y_score) if has_probability_score else np.nan
    else:
        metrics["roc_auc"] = np.nan
        metrics["average_precision_auprc"] = np.nan
        metrics["auprc_lift"] = np.nan
        metrics["normalized_auprc"] = np.nan
        metrics["brier_score"] = np.nan

    return metrics


def predict_scores_from_pipeline(best_pipeline, X_test, threshold=0.5):
    """Generate test-set predicted classes and scores from one fitted pipeline.

    Called by evaluate_saved_best_models_on_test for each best fitted model.
    """
    model = best_pipeline.named_steps["model"]

    if hasattr(model, "predict_proba"):
        y_score = best_pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_score >= threshold).astype(int)
        has_probability_score = True
    elif hasattr(model, "decision_function"):
        y_score = best_pipeline.decision_function(X_test)
        y_pred = best_pipeline.predict(X_test)
        has_probability_score = False
    else:
        y_score = None
        y_pred = best_pipeline.predict(X_test)
        has_probability_score = False

    return y_pred, y_score, has_probability_score




def evaluate_saved_best_models_on_test(model_results,
                                       X_test,
                                       y_test,
                                       pcc_name=None,
                                       period_name=None,
                                       threshold=0.5,
                                       include_soft_voting=True,
                                       soft_voting_model_names=None):
    """Evaluate saved fitted models and optionally a soft-voting ensemble.

    Called after model search to obtain held-out predictions and metrics.
    Uses the supplied decision threshold; threshold optimization is handled
    separately by ml_threshold_tuning_helpers.
    """
    if soft_voting_model_names is None:
        soft_voting_model_names = [
            "Elastic Logistic Regression",
            "XGBoost",
            "HistGradientBoosting",
        ]

    metric_rows = []
    prediction_rows = []

    for model_name, model_result in model_results.items():
        best_pipeline = model_result["best_pipeline"]
        y_pred, y_score, has_probability_score = predict_scores_from_pipeline(
            best_pipeline=best_pipeline,
            X_test=X_test,
            threshold=threshold
        )

        metrics = calculate_metrics_from_predictions(
            y_true=y_test,
            y_pred=y_pred,
            y_score=y_score,
            has_probability_score=has_probability_score
        )
        metrics.update({
            "model_name": model_name,
            "best_k_from_cv": model_result.get("best_k", np.nan),
            "best_cv_score": model_result.get("best_cv_score", np.nan),
            "is_soft_voting": False,
        })
        metric_rows.append(metrics)

        prediction_rows.append(pd.DataFrame({
            "model_name": model_name,
            "row_id": X_test.index if hasattr(X_test, "index") else np.arange(len(y_test)),
            "y_true": np.asarray(y_test),
            "y_pred": np.asarray(y_pred),
            "y_score": np.asarray(y_score) if y_score is not None else np.nan,
            "has_probability_score": has_probability_score,
            "is_soft_voting": False,
        }))

    if include_soft_voting:
        ensemble_scores = []
        ensemble_members = []

        for model_name in soft_voting_model_names:
            if model_name not in model_results:
                continue

            best_pipeline = model_results[model_name]["best_pipeline"]
            model = best_pipeline.named_steps["model"]
            if hasattr(model, "predict_proba"):
                ensemble_scores.append(best_pipeline.predict_proba(X_test)[:, 1])
                ensemble_members.append(model_name)

        if len(ensemble_scores) == len(soft_voting_model_names):
            ensemble_y_score = np.mean(np.vstack(ensemble_scores), axis=0)
            ensemble_y_pred = (ensemble_y_score >= threshold).astype(int)
            ensemble_members_text = ", ".join(ensemble_members)

            metrics = calculate_metrics_from_predictions(
                y_true=y_test,
                y_pred=ensemble_y_pred,
                y_score=ensemble_y_score,
                has_probability_score=True
            )
            metrics.update({
                "model_name": "Soft Voting Ensemble",
                "best_k_from_cv": "ensemble",
                "best_cv_score": np.nan,
                "is_soft_voting": True,
                "ensemble_members": ensemble_members_text,
            })
            metric_rows.append(metrics)

            prediction_rows.append(pd.DataFrame({
                "model_name": "Soft Voting Ensemble",
                "row_id": X_test.index if hasattr(X_test, "index") else np.arange(len(y_test)),
                "y_true": np.asarray(y_test),
                "y_pred": np.asarray(ensemble_y_pred),
                "y_score": np.asarray(ensemble_y_score),
                "has_probability_score": True,
                "is_soft_voting": True,
                "ensemble_members": ensemble_members_text,
            }))

    output_dfs = {
        "test_metrics": pd.DataFrame(metric_rows),
        "test_predictions": pd.concat(prediction_rows, ignore_index=True),
    }

    if pcc_name is not None or period_name is not None:
        output_dfs = add_identifiers_to_output_dfs(
            output_dfs=output_dfs,
            pcc_name=pcc_name,
            period_name=period_name
        )

    return output_dfs


# Output preparation
# ------------------

def add_identifiers_to_output_dfs(output_dfs, pcc_name, period_name=None):
    # Step 1. Add PCC name to every output dataframe.
    # This makes output tables easy to combine across outcomes later.
    """Add PCC and period identifiers to every output dataframe.

    Called before exporting results so combined Excel sheets remain traceable.
    """
    output_dfs = {
        sheet_name: df.copy()
        for sheet_name, df in output_dfs.items()
    }

    for df in output_dfs.values():
        df.insert(0, "pcc_name", pcc_name)

    # Step 2. Add period name when the function is called from a period-level loop.
    if period_name is not None:
        for df in output_dfs.values():
            df.insert(0, "period_name", period_name)

    return output_dfs


def export_pipeline_output(output_dfs, output_excel):
    # Step 1. Create the output folder if needed.
    """Export pipeline output dataframes into one Excel workbook.

    Called after each PCC-period run to save CV results, test metrics, and predictions.
    """
    output_folder = os.path.dirname(output_excel)
    if output_folder != "":
        os.makedirs(output_folder, exist_ok=True)

    # Step 2. Export each output dataframe to one sheet in the Excel workbook.
    # Sheet names are limited to 31 characters by Excel.
    with pd.ExcelWriter(output_excel, engine="xlsxwriter") as writer:
        for sheet_name, df in output_dfs.items():
            df.to_excel(writer, sheet_name=sheet_name[:31], index=False)

    print(f"Done exporting output excel in {output_excel}")
