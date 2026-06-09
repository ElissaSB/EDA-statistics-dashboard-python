import pandas as pd
import numpy as np

def clean_dataframe(df: pd.DataFrame):
    df = df.copy()
    lines = []

    df.columns = df.columns.astype(str).str.strip().str.lower().str.replace(" ", "_")
    lines.append("Column names cleaned.")

    before = df.shape[0]
    df.drop_duplicates(inplace=True)
    removed = before - df.shape[0]
    lines.append(f"Removed {removed} duplicate rows.")

    for col in df.select_dtypes(include="number"):
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mean())
            lines.append(f"Filled NaNs in numeric column '{col}' with mean.")

    for col in df.select_dtypes(exclude="number"):
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])
            lines.append(f"Filled NaNs in categorical column '{col}' with mode.")

    return df, "\n".join(lines)


def detect_outliers_iqr_text(df):
    lines = ["Outlier detection (IQR):"]
    for col in df.select_dtypes(include="number"):
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        mask = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
        lines.append(f"{col}: {mask.sum()} outliers")
    return "\n".join(lines)
