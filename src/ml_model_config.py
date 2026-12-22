"""Model definitions and search spaces shared by PCC modeling notebooks."""

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

model_dict = {
    "Elastic Logistic Regression": LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        max_iter=2000,
        tol=1e-4,
        random_state=42,
        n_jobs=4
    ),

    "HistGradientBoosting": HistGradientBoostingClassifier(
        loss="log_loss",
        early_stopping=True,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        objective="binary:logistic",
        device="cuda",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=42
    )
}

# Broad K values to sample during RandomizedSearchCV.
k_values_random_search = [40, 60, 80, 100, 140, 165]

# Broad parameter distributions for RandomizedSearchCV.
param_distributions_dict_random_search = {
    "Elastic Logistic Regression": {
        "model__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
        "model__l1_ratio": [0.25, 0.5, 0.75],
        "model__class_weight": [None, "balanced"],
    },

    "HistGradientBoosting": {
        "model__learning_rate": [0.01, 0.03, 0.07, 0.1],
        "model__max_leaf_nodes": [7, 15, 31],
        "model__min_samples_leaf": [20, 50, 100],
        "model__max_iter": [100, 200, 300],
        "model__l2_regularization": [0.0, 0.1, 1.0],
        "model__class_weight": [None, "balanced"],
    },

    "XGBoost": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [2, 3, 4, 5],
        "model__learning_rate": [0.01, 0.03, 0.07, 0.1],
        "model__min_child_weight": [10, 20, 50],
        "model__subsample": [0.7, 0.8, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 1.0],
        "model__reg_lambda": [1, 5, 10],
    }
}
