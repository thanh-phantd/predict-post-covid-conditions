"""Shared feature-selection, model-search, and evaluation helpers for the PCC workflow.

The main entry point, run_randomized_search_for_one_pcc_across_periods, combines
multiple workflow steps for one PCC outcome across the requested periods.
For each period, it calls run_randomized_search_for_one_pcc_period to run Boruta,
search candidate models, optionally evaluate the best fitted pipelines and a
soft-voting ensemble on the held-out test set, and add PCC/period identifiers
to the output tables. It then combines tables across periods, adds the top
random-search rows for review, and optionally exports a single Excel workbook.
It returns fitted-model results and output tables by period, plus combined tables.

Within each period, Boruta ranks training features once before model search.
FixedTopKSelector uses this fixed ranking while RandomizedSearchCV jointly tunes
the retained feature count and model parameters using stratified cross-validation,
with average precision as the default scoring objective. Test evaluation is
controlled by evaluate_test; soft voting is controlled by include_soft_voting.
Decision-threshold tuning is implemented in ml_threshold_tuning_helpers.

The lower-level helpers remain available for running individual steps separately.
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


def get_period_specific_pcc_name(pcc_name_or_base, period_name):
    """
    Convert either a base PCC name or a period-specific PCC name into the key used by a period train/test dict.

    Example:
    pcc_any -> pcc_any_period_31_to_90
    pcc_any_period_31_to_90 -> pcc_any_period_91_to_180
    """
    base_pcc_name = pcc_name_or_base.split("_period_")[0]
    return f"{base_pcc_name}_{period_name}"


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



def run_randomized_search_for_one_pcc_period(pcc_name,
                          pcc_datasets,
                          model_dict,
                          param_distributions_dict,
                          k_values,
                          grid_n_jobs,
                          period_name=None,
                          output_excel=None,
                          scoring="average_precision",
                          cv_splits=3,
                          random_state=42,
                          threshold=0.5,
                          verbose=3,
                          n_iter=30,
                          evaluate_test=True,
                          include_soft_voting=True,
                          soft_voting_model_names=None):
    """
    Run randomized model search and final held-out test evaluation for one PCC-period combination.

    Boruta and RandomizedSearchCV use X_train/y_train only. The best fitted model
    pipelines and optional soft-voting ensemble are then evaluated once on X_test/y_test.
    """
    # Step 1. Extract train/test data for this selected PCC outcome.
    X_train = pcc_datasets["X_train"]
    y_train = pcc_datasets["y_train"]
    X_test = pcc_datasets["X_test"]
    y_test = pcc_datasets["y_test"]

    # Step 2. Run Boruta once on training data and save the feature ranking.
    ranking_df = run_boruta(
        X_train=X_train,
        y_train=y_train,
        random_state=random_state
    )
    print("Done Boruta feature selection.")

    # Step 3. Calculate outcome rates for logging only.
    train_positive_rate = float(pd.Series(y_train).mean())
    test_positive_rate = float(pd.Series(y_test).mean())
    print(
        f"Randomized-search PCC: {pcc_name}\n"
        f"Train positive rate: {train_positive_rate:.4%}. "
        f"Test positive rate: {test_positive_rate:.4%}. "
        f"Using K search values: {list(k_values)}. Random iterations per model: {n_iter}"
    )

    # Step 4. Run RandomizedSearchCV across all candidate models using training data only.
    random_search_output = run_randomized_search_for_models(
        X_train=X_train,
        y_train=y_train,
        model_dict=model_dict,
        param_distributions_dict=param_distributions_dict,
        ranking_df=ranking_df,
        k_values=k_values,
        scoring=scoring,
        cv_splits=cv_splits,
        random_state=random_state,
        grid_n_jobs=grid_n_jobs,
        verbose=verbose,
        stage_name="randomized_search",
        n_iter=n_iter
    )

    # Step 5. Sort and print the randomized-search model summary for review.
    grid_summary_df = (
        random_search_output["grid_summary"]
        .sort_values("best_cv_score", ascending=False)
        .reset_index(drop=True)
    )

    print("Randomized-search model summary:")
    display(grid_summary_df)

    # Step 6. Create output dataframes for optional export.
    output_dfs = {
        "boruta_ranking": ranking_df,
        "grid_summary": grid_summary_df,
        "cv_results_full": random_search_output["cv_results_full"],
        "cv_by_k": random_search_output["cv_by_k"],
        "computational_time": random_search_output["computational_time"],
    }

    # Step 7. Evaluate best fitted model pipelines and optional soft voting on the held-out test set.
    if evaluate_test:
        test_output_dfs = evaluate_saved_best_models_on_test(
            model_results=random_search_output["all_results"],
            X_test=X_test,
            y_test=y_test,
            threshold=threshold,
            include_soft_voting=include_soft_voting,
            soft_voting_model_names=soft_voting_model_names
        )
        output_dfs.update(test_output_dfs)

        print("Held-out test metrics:")
        display(test_output_dfs["test_metrics"].sort_values("average_precision_auprc", ascending=False))

    # Step 8. Add PCC and period identifiers to every exported dataframe.
    output_dfs = add_identifiers_to_output_dfs(
        output_dfs=output_dfs,
        pcc_name=pcc_name,
        period_name=period_name
    )

    # Step 9. Export randomized-search and held-out test output when an output path is provided.
    if output_excel is not None:
        export_pipeline_output(
            output_dfs=output_dfs,
            output_excel=output_excel
        )

    return random_search_output["all_results"], output_dfs



def get_top_random_search_rows(random_search_output_dfs_by_period, top_n=10):
    """
    Collect the top RandomizedSearchCV rows across periods for manual review.

    Use this table to review promising model and parameter regions.
    """
    top_rows = []

    for period_name, output_dfs in random_search_output_dfs_by_period.items():
        cv_results_df = output_dfs["cv_results_full"].copy()
        cv_results_df = cv_results_df.sort_values("mean_test_score", ascending=False).head(top_n)
        cv_results_df.insert(0, "review_period_name", period_name)
        top_rows.append(cv_results_df)

    if len(top_rows) == 0:
        return pd.DataFrame()

    return pd.concat(top_rows, ignore_index=True)



def run_randomized_search_for_one_pcc_across_periods(pcc_name_or_base,
                                                  train_test_dict_all_periods,
                                                  model_dict,
                                                  param_distributions_dict,
                                                  k_values,
                                                  grid_n_jobs,
                                                  output_excel=None,
                                                  scoring="average_precision",
                                                  cv_splits=3,
                                                  random_state=42,
                                                  threshold=0.5,
                                                  verbose=3,
                                                  n_iter=40,
                                                  evaluate_test=True,
                                                  include_soft_voting=True,
                                                  soft_voting_model_names=None,
                                                  periods_to_run=None,
                                                  top_n_random_rows=10):
    """
    Run randomized model search for the same PCC across multiple periods.
    """
    # Step 1. Use all available periods unless a smaller period list is provided.
    if periods_to_run is None:
        periods_to_run = list(train_test_dict_all_periods.keys())

    random_search_results_by_period = {}
    random_search_output_dfs_by_period = {}

    # Step 2. Run the same randomized model search for this PCC in each requested period.
    for period_name in periods_to_run:
        pcc_name = get_period_specific_pcc_name(
            pcc_name_or_base=pcc_name_or_base,
            period_name=period_name
        )

        if pcc_name not in train_test_dict_all_periods[period_name]:
            print(f"Skipping {pcc_name}: not found in {period_name} train/test dict.")
            continue

        print(f"\n===== Randomized model search: {pcc_name} =====")
        outcome_results, outcome_output_dfs = run_randomized_search_for_one_pcc_period(
            pcc_name=pcc_name,
            pcc_datasets=train_test_dict_all_periods[period_name][pcc_name],
            model_dict=model_dict,
            param_distributions_dict=param_distributions_dict,
            k_values=k_values,
            period_name=period_name,
            output_excel=None,
            scoring=scoring,
            cv_splits=cv_splits,
            random_state=random_state,
            threshold=threshold,
            grid_n_jobs=grid_n_jobs,
            verbose=verbose,
            n_iter=n_iter,
            evaluate_test=evaluate_test,
            include_soft_voting=include_soft_voting,
            soft_voting_model_names=soft_voting_model_names
        )

        random_search_results_by_period[period_name] = outcome_results
        random_search_output_dfs_by_period[period_name] = outcome_output_dfs

    # Step 3. Combine the same output sheet across periods for this PCC.
    combined_output_dfs = {}
    if len(random_search_output_dfs_by_period) > 0:
        sheet_names = list(next(iter(random_search_output_dfs_by_period.values())).keys())
        for sheet_name in sheet_names:
            combined_output_dfs[sheet_name] = pd.concat(
                [output_dfs[sheet_name].copy() for output_dfs in random_search_output_dfs_by_period.values()],
                ignore_index=True
            )

        # Step 4. Add top random-search rows across periods for easier review.
        combined_output_dfs["top_random_rows"] = get_top_random_search_rows(
            random_search_output_dfs_by_period=random_search_output_dfs_by_period,
            top_n=top_n_random_rows
        )

    # Step 5. Export one workbook for this PCC across all periods when requested.
    if output_excel is not None and len(combined_output_dfs) > 0:
        with pd.ExcelWriter(output_excel, engine="xlsxwriter") as writer:
            for sheet_name, df in combined_output_dfs.items():
                df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
        print(f"Done exporting randomized-search across-period workbook: {output_excel}")

    return random_search_results_by_period, random_search_output_dfs_by_period, combined_output_dfs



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
