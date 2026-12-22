title: "Are Post-COVID Conditions Equally Predictable? A Machine Learning Study Across Body Systems and Follow-up Periods (Predict PCC)"
author: "Thanh T.D. Phan, Bari J Dzomba"
output:
  github_document:
    html_preview: false

# Project overview

Post-COVID conditions (PCCs) are heterogeneous and include a wide range of health problems, but prediction studies on specific PCC outcomes remain limited. We aimed to assess the predictability of specific PCC across thirteen body systems and four follow-up periods after initial COVID-19 infection from 31 to 365 days, compare the composite ‘Any PCC’ outcome with specific outcomes, and examine important features by body system and period using SHapley Additive exPlanations (SHAP) analysis. We retrospectively analyzed 78,010 eligible patients in the Track PCC Temple EHR dataset, between March 01, 2020 and January 31, 2025. 

This repository contains the Python workflow for data preprocessing, modeling-data preparation, feature selection, model development, decision-threshold tuning, held-out evaluation, and SHAP interpretation.

Outcomes are organized into four follow-up windows after the initial COVID-19 infection: days 31?90, 91?180, 181?365, and 31?365. Models are developed separately for eligible PCC outcomes within each period.


# Repository structure

```text
.
??? README.md
??? LICENSE
??? requirements.txt
??? notebooks/
?   ??? 01_data preprocessing.ipynb
?   ??? 02_machine learning data preparation.ipynb
?   ??? 03_machine learning randomized search.ipynb
?   ??? 04_threshold tuning and model evaluation.ipynb
?   ??? 05_SHAP analysis.ipynb
??? src/
    ??? ml_model_config.py
    ??? ml_shared_helpers.py
    ??? ml_threshold_tuning_helpers.py
    ??? ml_shap_helpers.py
    ??? print_dict_structure.py
```

## Notebooks

Run notebooks in numerical order, using the output of each stage as input to the next.

| Notebook | Responsibility | Main handoff |
|:--|:--|:--|
| **01 ? Data preprocessing** | Load source tables, apply eligibility and follow-up rules, construct period-specific labels, encode features, and export processed datasets. | Processed feature and outcome CSV files. |
| **02 ? Machine learning data preparation** | Prepare features and labels, determine modeling eligibility, and create stratified training/test splits. | `ml_modeling_input_data.pkl`. |
| **03 ? Machine learning randomized search** | Rank training features using Boruta; tune feature counts and model hyperparameters; retain fitted pipelines and evaluate initial predictions. | `ml_modeling_output_data.pkl` and modeling workbooks. |
| **04 ? Threshold tuning and model evaluation** | Generate out-of-fold training probabilities, select decision thresholds, evaluate frozen thresholds on held-out data, and combine exported outputs. | Threshold summaries, predictions, evaluation tables, plots, and serialized output dictionaries. |
| **05 ? SHAP analysis** | Retain fitted models using an externally supplied ranking table, calculate SHAP explanations, and prepare feature-importance tables and plots. | SHAP explanations, importance tables, summary plots, and an interpretability workbook. |

## Python modules

| Module | Responsibility |
|:--|:--|
| `ml_model_config.py` | Estimator definitions, candidate feature counts, and randomized-search spaces. |
| `ml_shared_helpers.py` | Boruta ranking, fixed top-K feature selection, randomized search, prediction and evaluation utilities, and workbook export. |
| `ml_threshold_tuning_helpers.py` | Out-of-fold prediction, threshold selection, test metrics and confidence intervals, calibration data, precision-recall plots, and the batch threshold workflow. |
| `ml_shap_helpers.py` | PCC/period name normalization, model retention, fitted preprocessing, SHAP calculation, and batch plotting/export. |
| `print_dict_structure.py` | Utilities for inspecting nested data and model dictionaries. |

# Analysis workflow

## Feature selection and model development

Notebook 02 prepares stratified 80:20 training/test splits. Notebook 03 runs Boruta on training data and fixes the resulting feature ranking before randomized search. The search tunes the number of top-ranked features alongside model hyperparameters; scaling is included within the fitted pipeline.

Configured model families are elastic-net logistic regression, histogram-based gradient boosting, and XGBoost. Average precision is the default cross-validation search objective. The workflow also evaluates soft voting from configured constituent models.

Boruta rankings are computed before search rather than independently within each search fold. Thus, cross-validation scores reflect the supplied training-derived ranking; the held-out test data remain separate from feature ranking and hyperparameter fitting.

## Decision-threshold tuning

Notebook 03 uses a decision threshold of 0.5 for initial threshold-dependent metrics. Notebook 04 generates out-of-fold probabilities from the training data using the selected pipeline specifications. Pipelines are refitted within folds, while the saved feature ranking, selected feature count, and hyperparameters remain fixed.

The default selection rule maximizes precision subject to out-of-fold recall of at least 0.80. The helper implementation also supports maximum-F2 selection and uses it as a fallback if the recall constraint has no eligible candidate. Soft voting receives its own threshold based on ensemble out-of-fold probabilities.

Selected thresholds are frozen before held-out evaluation. Output tables include discrimination and threshold-dependent metrics, calibration data, and confidence intervals. Recall and precision intervals use the Wilson method; AUROC and AUPRC intervals use bootstrap resampling.

## Model interpretation

Notebook 05 reuses saved fitted pipelines without retraining. Model retention depends on the supplied performance-ranking workbook. If soft voting is ranked highest, the fitted XGBoost pipeline is interpreted instead; these explanations describe XGBoost, not the ensemble.

The notebook calculates SHAP values on training features after applying fitted feature selection and preprocessing. Global feature importance is summarized by mean absolute SHAP value. The helper supports optional row sampling, while the notebook configuration determines whether all available training rows are used. SHAP contributions describe model behavior and do not establish causal effects.

# Data and external inputs

Source patient data, fitted-model artifacts, and generated analysis outputs are not included in this repository. Running the workflow requires access to input tables with the schemas and column names expected by the notebooks.

Notebook 01 expects source tables covering case information, diagnoses, vaccination, testing, hospitalization, acute infection, geographic indices, immunosuppressive medications, comorbidities, and PCC incidence. It also reads a PCC-condition dictionary workbook.

Additional files required by notebook 05 are:

- A model-performance workbook with the sheet `Ranking by composite score PPS`, including the `PCC`, `Period`, and `Model` fields used for model retention.
- A feature-definition workbook with the sheet `Feature definition`, including `Feature in Modeling` and `Feature Name for SHAP` for readable feature labels.

These two workbooks must be supplied separately; notebook 05 does not create them. Intermediate pickle files are produced by earlier notebooks and must be available at the configured paths.

# Environment setup

The analysis runs in Python and Jupyter.

From the repository root, create an environment and install dependencies. For Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The current notebooks use `src.*` imports. Add the repository root and `src` directory to the Python module search path before launching Jupyter:

```powershell
$repoRoot = (Get-Location).Path
$env:PYTHONPATH = "$repoRoot;$repoRoot\src"
python -m jupyterlab
```

Choose the kernel associated with this environment. The requirements file specifies dependency ranges rather than a complete environment lock, so record the exact installed versions for each analysis run:

```powershell
python -m pip freeze > environment-freeze.txt
```

The XGBoost configuration currently requests CUDA. Use a compatible GPU environment, or change `device="cuda"` to `device="cpu"` in `src/ml_model_config.py` before a CPU-only run. Adjust estimator and search parallelism to the available hardware.

# Running the notebooks

1. Review input/output path variables before execution. Existing paths use Windows conventions and refer to external dataset, dictionary, results, and manuscript directories.
2. Make relative paths consistent with the kernel working directory. The paths written in the notebooks are generally relative to `notebooks/`; launching Jupyter from the repository root alone does not guarantee the kernel uses that directory.
3. Run notebooks 01 and 02 to create processed datasets and serialized modeling inputs.
4. Run notebook 03 to fit and save model pipelines. Start with a small outcome subset when checking a new environment.
5. Run notebook 04 using the saved inputs and fitted-model outputs. Review existing per-PCC exports and subset settings before resuming a partial run.
6. Supply the ranking and feature-definition workbooks, then run notebook 05 for SHAP interpretation.

Outputs include CSV and Excel tables, PNG plots, and pickle dictionaries containing data or fitted objects. Output directories are controlled by notebook and helper configuration. Pickle files should be loaded only from trusted sources, and reusing fitted objects may require the original package versions and module import paths.

The repository does not currently include an automated end-to-end test suite or a synthetic demonstration dataset. Successful execution therefore depends on supplying the expected external inputs and checking paths, schemas, package versions, and hardware configuration.

# License

The source code is distributed under the MIT License; see [LICENSE](LICENSE). The license does not grant access to the external study data.
