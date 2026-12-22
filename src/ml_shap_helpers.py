"""Explain retained PCC models with SHAP using their saved fitted pipelines.

Typical workflow: normalize PCC and period keys -> retain a fitted model for
each PCC-period -> apply fitted feature selection and preprocessing ->
calculate SHAP values -> save feature-importance tables and summary plots.

Model selection uses a supplied performance-ranking table. If soft voting
ranks highest, the fitted XGBoost pipeline is explained instead; these SHAP
values describe XGBoost rather than the ensemble. Pipelines are reused
without retraining or repeating feature selection and hyperparameter search.

run_shap_analysis_for_all_retained_models is the batch entry point. By default,
it explains a sample of up to 1,000 training rows per model; sample_size=None
uses all rows. Outputs include SHAP explanations, mean absolute feature
importance, bar/beeswarm PNG plots, and CSV tables of importance and failures.

Sections cover name normalization, model selection, display utilities,
pipeline transformation, SHAP calculation, and batch analysis with exports.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import shap


# Name normalization
# ------------------

def clean_pcc_name_key(pcc_label):
    pcc_name = str(pcc_label).strip()
    pcc_name = pcc_name.replace("pcc_", "", 1) if pcc_name.startswith("pcc_") else pcc_name
    pcc_name = pcc_name.replace("_period_31_to_90", "")
    pcc_name = pcc_name.replace("_period_91_to_180", "")
    pcc_name = pcc_name.replace("_period_181_to_365", "")
    pcc_name = pcc_name.replace("_period_31_to_365", "")

    if pcc_name == "any":
        pcc_name = "Any PCC"

    if pcc_name == "Symptoms and signs involving cognition, perception, emotional state and behavior":
        pcc_name = "Cognition, perception, emotional state and behavior symptoms"

    return pcc_name


def clean_period_name_key(period_label):
    period_name = str(period_label).strip()

    period_name_map = {
        "period_31_to_90": "Period 31 to 90 days",
        "period_91_to_180": "Period 91 to 180 days",
        "period_181_to_365": "Period 181 to 365 days",
        "period_31_to_365": "Period 31 to 365 days"
    }

    if period_name in period_name_map:
        return period_name_map[period_name]

    if period_name.startswith("period_"):
        return period_name.replace("_", " ").capitalize() + " days"

    return period_name.replace(" - ", " to ")


def clean_modeling_train_test_dict_keys(modeling_train_test_dict_all_periods):
    cleaned_dict = {}

    for period_key, pcc_dict in modeling_train_test_dict_all_periods.items():
        clean_period = clean_period_name_key(period_key)
        cleaned_dict[clean_period] = {}

        for pcc_key, data_dict in pcc_dict.items():
            clean_pcc = clean_pcc_name_key(pcc_key)
            cleaned_dict[clean_period][clean_pcc] = data_dict

    return cleaned_dict


def clean_best_fitted_model_dict_keys(random_search_best_fitted_per_model_by_pcc):
    cleaned_dict = {}

    for pcc_key, period_dict in random_search_best_fitted_per_model_by_pcc.items():
        clean_pcc = clean_pcc_name_key(pcc_key)
        cleaned_dict[clean_pcc] = {}

        for period_key, model_dict in period_dict.items():
            clean_period = clean_period_name_key(period_key)
            cleaned_dict[clean_pcc][clean_period] = model_dict

    return cleaned_dict


# Model selection
# ---------------
# When soft voting ranks highest, explain its fitted XGBoost component.

def get_shap_model_name(best_model_name):
    if best_model_name == "Soft Voting Ensemble":
        return "XGBoost"
    return best_model_name


def get_retained_best_pipelines_for_shap(
        best_models_clean,
        random_search_best_fitted_per_model_clean):
    retained_models = {}
    missing_models = []

    for _, row in best_models_clean.iterrows():
        period_name = row["Period"]
        pcc_name = row["PCC"]
        best_model_name = row["Model"]
        shap_model_name = get_shap_model_name(best_model_name)

        try:
            best_pipeline = random_search_best_fitted_per_model_clean[pcc_name][period_name][shap_model_name]["best_pipeline"]
        except KeyError:
            missing_models.append({
                "period_name": period_name,
                "pcc_name": pcc_name,
                "best_model_from_ranking": best_model_name,
                "shap_model_used": shap_model_name
            })
            continue

        retained_models.setdefault(period_name, {})[pcc_name] = {
            "best_model_from_ranking": best_model_name,
            "shap_model_used": shap_model_name,
            "best_pipeline": best_pipeline
        }

    missing_models = pd.DataFrame(missing_models)
    return retained_models, missing_models


# Filename and display utilities
# ------------------------------

def safe_filename(text):
    text = str(text)
    for char in ['/', '\\', ':', '*', '?', '"', '<', '>', '|']:
        text = text.replace(char, '_')
    return text.replace(' ', '_')


def map_feature_names_for_display(feature_names, feature_name_map):
    display_names = []

    for feature_name in feature_names:
        raw_feature_name = str(feature_name)
        display_names.append(feature_name_map.get(raw_feature_name, raw_feature_name))

    return display_names


# Pipeline transformation
# -----------------------
# Apply fitted preprocessing and feature selection before the final estimator.

def get_final_model_step(best_pipeline):
    if hasattr(best_pipeline, "named_steps") and "model" in best_pipeline.named_steps:
        return "model", best_pipeline.named_steps["model"]

    if hasattr(best_pipeline, "steps"):
        return best_pipeline.steps[-1][0], best_pipeline.steps[-1][1]

    return "model", best_pipeline


def transform_data_before_final_model(best_pipeline, X):
    if not hasattr(best_pipeline, "steps"):
        return X.copy(), list(X.columns)

    final_step_name, _ = get_final_model_step(best_pipeline)
    X_transformed = X.copy()
    feature_names = np.array(X.columns.astype(str))

    for step_name, step in best_pipeline.steps:
        if step_name == final_step_name:
            break

        if hasattr(step, "transform"):
            X_transformed = step.transform(X_transformed)

        if hasattr(step, "get_support"):
            support = step.get_support()
            feature_names = feature_names[support]
        elif hasattr(step, "get_feature_names_out"):
            try:
                feature_names = step.get_feature_names_out(feature_names)
            except Exception:
                pass

    if not isinstance(X_transformed, pd.DataFrame):
        if len(feature_names) == X_transformed.shape[1]:
            X_transformed = pd.DataFrame(X_transformed, columns=feature_names, index=X.index)
        else:
            X_transformed = pd.DataFrame(X_transformed, index=X.index)

    return X_transformed, list(X_transformed.columns.astype(str))


# SHAP calculation
# ----------------

def calculate_shap_for_one_model(
        best_pipeline,
        X,
        feature_name_map=None,
        sample_size=1000,
        random_state=42):
    _, final_model = get_final_model_step(best_pipeline)

    if sample_size is not None and X.shape[0] > sample_size:
        X_for_shap = X.sample(n=sample_size, random_state=random_state)
    else:
        X_for_shap = X.copy()

    X_model, selected_feature_names = transform_data_before_final_model(
        best_pipeline=best_pipeline,
        X=X_for_shap
    )

    if feature_name_map is None:
        feature_name_map = {}

    display_feature_names = map_feature_names_for_display(
        feature_names=selected_feature_names,
        feature_name_map=feature_name_map
    )

    model_class_name = final_model.__class__.__name__

    # XGBoost is handled with native pred_contribs output.
    # This avoids SHAP expected_value conversion errors such as:
    # could not convert string to float: '[5.7684914E-3]'.
    if model_class_name == "XGBClassifier":
        booster = final_model.get_booster()
        dmatrix = xgb.DMatrix(
            X_model,
            feature_names=selected_feature_names,
            enable_categorical=True
        )

        shap_contribs = booster.predict(
            dmatrix,
            pred_contribs=True
        )

        # Native XGBoost returns one extra column: the bias/base value.
        shap_array = shap_contribs[:, :-1]
        base_values = shap_contribs[:, -1]

        shap_values = shap.Explanation(
            values=shap_array,
            base_values=base_values,
            data=X_model.to_numpy(),
            feature_names=display_feature_names
        )

    elif model_class_name == "HistGradientBoostingClassifier":
        # HGB can also trigger SHAP additivity-check failures.
        # We keep the transformed model matrix fixed and disable only that check.
        explainer = shap.TreeExplainer(final_model)
        shap_array = explainer.shap_values(
            X_model,
            check_additivity=False
        )

        expected_value = explainer.expected_value

        if isinstance(shap_array, list):
            shap_array = shap_array[1]
            if isinstance(expected_value, (list, np.ndarray)):
                expected_value = expected_value[1]

        if np.asarray(shap_array).ndim == 3:
            shap_array = shap_array[:, :, 1]
            if isinstance(expected_value, (list, np.ndarray)):
                expected_value = np.asarray(expected_value).ravel()[-1]

        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = np.asarray(expected_value).ravel()[0]

        shap_values = shap.Explanation(
            values=shap_array,
            base_values=np.repeat(expected_value, X_model.shape[0]),
            data=X_model.to_numpy(),
            feature_names=display_feature_names
        )

    else:
        explainer = shap.Explainer(final_model, X_model)
        shap_values_raw = explainer(X_model)
        shap_array = shap_values_raw.values
        base_values = shap_values_raw.base_values

        if np.asarray(shap_array).ndim == 3:
            shap_array = shap_array[:, :, 1]
            if np.asarray(base_values).ndim == 2:
                base_values = base_values[:, 1]

        # Rebuild the Explanation so SHAP plots use manuscript-ready feature names.
        shap_values = shap.Explanation(
            values=shap_array,
            base_values=base_values,
            data=X_model.to_numpy(),
            feature_names=display_feature_names
        )

    shap_array = np.asarray(shap_values.values)

    shap_importance = pd.DataFrame({
        "raw_feature": selected_feature_names,
        "feature": display_feature_names,
        "mean_abs_shap": np.abs(shap_array).mean(axis=0)
    }).sort_values("mean_abs_shap", ascending=False)

    return shap_values, X_model, shap_importance


# Batch analysis and exports
# --------------------------

def run_shap_analysis_for_all_retained_models(
        shap_best_pipeline_by_period,
        modeling_train_test_dict_clean,
        feature_name_map=None,
        output_dir=r"..\Results\SHAP Interpretability",
        dataset_name="X_train",
        sample_size=1000,
        random_state=42,
        save_summary_plot=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    shap_values_by_period = {}
    shap_importance_rows = []
    skipped_rows = []

    for period_name, pcc_models in shap_best_pipeline_by_period.items():
        shap_values_by_period.setdefault(period_name, {})

        for pcc_name, model_info in pcc_models.items():
            print(f"Running SHAP: {period_name} | {pcc_name} | {model_info['shap_model_used']}")

            try:
                X = modeling_train_test_dict_clean[period_name][pcc_name][dataset_name]
                best_pipeline = model_info["best_pipeline"]

                shap_values, X_model, shap_importance = calculate_shap_for_one_model(
                    best_pipeline=best_pipeline,
                    X=X,
                    feature_name_map=feature_name_map,
                    sample_size=sample_size,
                    random_state=random_state
                )

                shap_values_by_period[period_name][pcc_name] = {
                    "best_model_from_ranking": model_info["best_model_from_ranking"],
                    "shap_model_used": model_info["shap_model_used"],
                    "shap_values": shap_values,
                    "X_for_shap": X_model,
                    "shap_importance": shap_importance
                }

                temp_importance = shap_importance.copy()
                temp_importance.insert(0, "period_name", period_name)
                temp_importance.insert(1, "pcc_name", pcc_name)
                temp_importance.insert(2, "best_model_from_ranking", model_info["best_model_from_ranking"])
                temp_importance.insert(3, "shap_model_used", model_info["shap_model_used"])
                shap_importance_rows.append(temp_importance)

                if save_summary_plot:
                    plot_title = f"{pcc_name} - {period_name}"

                    # SHAP bar plot: global feature importance based on mean absolute SHAP values.
                    bar_plot_path = output_dir / f"SHAP_bar_{safe_filename(period_name)}_{safe_filename(pcc_name)}_{safe_filename(model_info['shap_model_used'])}.png"
                    shap.plots.bar(shap_values, show=False, max_display=20)
                    plt.gcf().suptitle(plot_title, fontsize=12, y=0.91)
                    plt.savefig(bar_plot_path, dpi=300, bbox_inches="tight")
                    plt.close()

                    # SHAP beeswarm plot: shows both feature importance and direction of feature impact.
                    beeswarm_plot_path = output_dir / f"SHAP_beeswarm_{safe_filename(period_name)}_{safe_filename(pcc_name)}_{safe_filename(model_info['shap_model_used'])}.png"
                    shap.plots.beeswarm(shap_values, show=False, max_display=20)
                    plt.gcf().suptitle(plot_title, fontsize=12, y=0.91)
                    plt.savefig(beeswarm_plot_path, dpi=300, bbox_inches="tight")
                    plt.close()

            except Exception as error:
                skipped_rows.append({
                    "period_name": period_name,
                    "pcc_name": pcc_name,
                    "shap_model_used": model_info.get("shap_model_used"),
                    "reason": str(error)
                })

    shap_importance_all = pd.concat(shap_importance_rows, ignore_index=True) if shap_importance_rows else pd.DataFrame()
    shap_skipped = pd.DataFrame(skipped_rows)

    shap_importance_all.to_csv(output_dir / "SHAP_feature_importance_all_pcc_periods.csv", index=False)
    shap_skipped.to_csv(output_dir / "SHAP_skipped_models.csv", index=False)

    return shap_values_by_period, shap_importance_all, shap_skipped
