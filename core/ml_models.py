import numpy as np
import pandas as pd
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.exceptions import UndefinedMetricWarning



class MLNotApplicable(ValueError):
    """
    Raised when ML classification cannot be applied to the given dataset/target.
    """
    pass


def _prepare_classification_data(df: pd.DataFrame, target_col: str):
    """
    Prepare X, y, and train/test splits for a basic classification task.

    - Drops rows with missing target.
    - Treats target as categorical (uses LabelEncoder).
    - One-hot encodes categorical predictors.
    - Imputes remaining NaNs in features.
    """
    if target_col not in df.columns:
        raise MLNotApplicable(f"Target column '{target_col}' not found in DataFrame.")

    y = df[target_col]
    X = df.drop(columns=[target_col])

    mask = ~y.isna()
    y = y[mask]
    X = X.loc[mask]

    if len(y) < 30:
        raise MLNotApplicable("Need at least 30 rows with non-missing target for ML.")

    n_unique = y.nunique()
    if pd.api.types.is_numeric_dtype(y) and n_unique > 15:
        raise MLNotApplicable(
            f"Target '{target_col}' looks continuous (numeric with {n_unique} unique values).\n"
            "Please choose a categorical target column for classification."
        )

    if n_unique < 2:
        raise MLNotApplicable(
            f"Target '{target_col}' must have at least 2 different classes for "
            f"classification, but it has only {n_unique} unique value after "
            f"dropping missing rows."
        )

    y_str = y.astype(str)
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_str)
    class_names = label_encoder.classes_

    class_counts = pd.Series(y_encoded).value_counts()
    min_count = class_counts.min()
    if min_count < 2:
        rare_index = class_counts.idxmin()
        rare_label = class_names[rare_index]
        raise MLNotApplicable(
            f"Target '{target_col}' has a class ('{rare_label}') with only {min_count} sample.\n"
            "Stratified train/test split requires at least 2 samples per class.\n"
            "Consider removing that rare class, merging it, or choosing another target column."
        )

    cat_cols = X.select_dtypes(exclude=["number"]).columns
    X_processed = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    for col in X_processed.columns:
        if X_processed[col].isna().any():
            if pd.api.types.is_numeric_dtype(X_processed[col]):
                X_processed[col] = X_processed[col].fillna(X_processed[col].mean())
            else:
                X_processed[col] = X_processed[col].fillna(0)

    if X_processed.shape[1] == 0:
        raise MLNotApplicable(
            "After preprocessing, no valid predictor columns remain.\n"
            "Please make sure there are some non-constant features besides the target."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X_processed,
        y_encoded,
        test_size=0.25,
        random_state=42,
        stratify=y_encoded
    )

    return X_train, X_test, y_train, y_test, class_names, n_unique, y_encoded


def run_basic_classification(df: pd.DataFrame, target_col: str):
    """
    Clean ML pipeline that returns structured data for GUI:

    Returns:
        summary_dict
        report_table  (numpy array with: class, precision, recall, f1, support)
        confusion_matrix
        class_names
    """

    (
        X_train,
        X_test,
        y_train,
        y_test,
        class_names,
        n_unique,
        y_encoded
    ) = _prepare_classification_data(df, target_col)

    results = {}

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        lr = LogisticRegression(
            max_iter=5000,
            solver="lbfgs",
            class_weight="balanced"
        )

        lr.fit(X_train, y_train)

    preds_lr = lr.predict(X_test)
    acc_lr = accuracy_score(y_test, preds_lr)
    cm_lr = confusion_matrix(y_test, preds_lr)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
        report_lr = classification_report(
            y_test,
            preds_lr,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )

    results["Logistic Regression"] = {
        "accuracy": acc_lr,
        "cm": cm_lr,
        "report": report_lr,
    }

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    preds_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, preds_rf)
    cm_rf = confusion_matrix(y_test, preds_rf)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
        report_rf = classification_report(
            y_test,
            preds_rf,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )

    results["Random Forest"] = {
        "accuracy": acc_rf,
        "cm": cm_rf,
        "report": report_rf,
    }

    best_name = max(results, key=lambda m: results[m]["accuracy"])
    best = results[best_name]

    summary_dict = {
        "target": target_col,
        "num_classes": n_unique,
        "class_labels": list(class_names),
        "train_split": 0.75,
        "test_split": 0.25,
        "best_model": best_name,
        "model_accuracies": {m: info["accuracy"] for m, info in results.items()}
    }

    report_table = []

    for cls in class_names:
        r = best["report"][cls]
        report_table.append([
            cls,
            round(r["precision"], 3),
            round(r["recall"], 3),
            round(r["f1-score"], 3),
            int(r["support"])
        ])

    acc = best["report"]["accuracy"]
    total_support = sum(best["report"][c]["support"] for c in class_names)
    report_table.append(["accuracy", "", "", round(acc, 3), total_support])

    macro = best["report"]["macro avg"]
    report_table.append([
        "macro avg",
        round(macro["precision"], 3),
        round(macro["recall"], 3),
        round(macro["f1-score"], 3),
        int(macro["support"])
    ])

    weighted = best["report"]["weighted avg"]
    report_table.append([
        "weighted avg",
        round(weighted["precision"], 3),
        round(weighted["recall"], 3),
        round(weighted["f1-score"], 3),
        int(weighted["support"])
    ])

    return summary_dict, np.array(report_table), best["cm"], class_names
def compute_feature_importance_table(df, target_col):
    """Returns a table (as numpy array) for GUI display."""

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    y = df[target_col].astype(str)
    X = df.drop(columns=[target_col])

    X_proc = pd.get_dummies(X, drop_first=True)

    if len(X_proc) < 30:
        raise ValueError("Need at least 30 rows for feature importance.")

    if X_proc.shape[1] == 0:
        raise ValueError("No valid features remain after encoding.")

    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(X_proc, y)

    importances = rf.feature_importances_
    names = X_proc.columns

    table = []
    for f, imp in zip(names, importances):
        table.append([f, round(float(imp), 4)])

    table = sorted(table, key=lambda x: x[1], reverse=True)

    return np.array(table)
