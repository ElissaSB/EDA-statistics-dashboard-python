import matplotlib.pyplot as plt
import pandas as pd
import tkinter as tk
from tkinter import ttk
import numpy as np

MINT = "#6AA89F"
MINT_LIGHT = "#D7EEEA"

def overview_info_table(df):
    info = [
        ["Rows", df.shape[0]],
        ["Columns", df.shape[1]],
        ["Missing values", df.isnull().sum().sum()]
    ]

    fig, ax = plt.subplots(figsize=(4, 1.3))
    ax.axis("off")

    table = ax.table(
        cellText=info,
        colLabels=["Metric", "Value"],
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)

    for key, cell in table.get_celld().items():
        cell.set_edgecolor(MINT)
        if key[0] == 0:
            cell.set_facecolor(MINT_LIGHT)
            cell.set_text_props(weight="bold")
    fig.tight_layout(pad=0.2)
    return fig


def overview_numeric_table(df):
    num_df = df.select_dtypes(include="number")

    if num_df.shape[1] == 0:
        fig, ax = plt.subplots(figsize=(4, 1.5))
        ax.axis("off")
        ax.text(0.5, 0.5, "No numeric columns", ha="center", va="center")
        fig.tight_layout(pad=0.3)
        return fig

    desc = num_df.describe().T
    order = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    desc = desc[order].round(2)

    desc.insert(0, "Column", desc.index)

    data = desc.to_numpy().tolist()

    headers = ["Column", "Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"]

    fig_h = 0.7 + 0.28 * len(data)

    fig, ax = plt.subplots(figsize=(9, fig_h))
    ax.axis("off")

    col_widths = [0.22] + [0.09] * (len(headers) - 1)

    table = ax.table(
        cellText=data,
        colLabels=headers,
        loc="center",
        cellLoc="center",
        colWidths=col_widths,
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(MINT)
        if row == 0:
            cell.set_facecolor(MINT_LIGHT)
            cell.set_text_props(weight="bold")

    fig.tight_layout(pad=0.3)
    return fig

def overview_categorical_table(df):
    cat_cols = df.select_dtypes(exclude="number").columns
    rows = []

    for col in cat_cols:
        series = df[col].astype(str)
        vc = series.value_counts(dropna=True)
        if vc.empty:
            continue

        unique = int(series.nunique(dropna=True))
        top_cat = vc.index[0]
        freq = int(vc.iloc[0])

        rows.append([col, unique, top_cat, freq])

    if not rows:
        fig, ax = plt.subplots(figsize=(4, 1.5))
        ax.axis("off")
        ax.text(0.5, 0.5, "No categorical columns", ha="center", va="center")
        fig.tight_layout(pad=0.3)
        return fig

    headers = ["Column", "Unique", "Top Category", "Freq"]

    fig_h = 0.7 + 0.25 * len(rows)

    fig, ax = plt.subplots(figsize=(8, fig_h))
    ax.axis("off")

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(MINT)
        if row == 0:
            cell.set_facecolor(MINT_LIGHT)
            cell.set_text_props(weight="bold")

    fig.tight_layout(pad=0.3)
    return fig



def generate_overview_tables(df):
    fig1 = overview_info_table(df)
    fig2 = overview_numeric_table(df)
    fig3 = overview_categorical_table(df)
    return fig1, fig2, fig3


def create_success_banner(parent_frame, df, path):
    """
    Creates and returns a Frame containing a mint success banner.
    Does not pack automatically — main.py will pack it.
    """
    banner = tk.Frame(
        parent_frame,
        bg=MINT_LIGHT,
        bd=2,
        highlightbackground=MINT,
        highlightthickness=2
    )

    file_name = path.split("/")[-1]
    rows = df.shape[0]
    cols = df.shape[1]
    missing = df.isnull().sum().sum()

    tk.Label(
        banner,
        text="Dataset Loaded Successfully",
        bg=MINT_LIGHT,
        fg="#1A3C34",
        font=("Helvetica", 18, "bold"),
        pady=10
    ).pack()

    tk.Label(
        banner,
        text=f"File: {file_name}",
        bg=MINT_LIGHT,
        fg="#333",
        font=("Helvetica", 14),
        pady=5
    ).pack()

    tk.Label(
        banner,
        text=f"Rows: {rows}   Columns: {cols}   Missing: {missing}",
        bg=MINT_LIGHT,
        fg="#333",
        font=("Helvetica", 14),
        pady=5
    ).pack()

    tk.Label(
        banner,
        text="Click “Overview” to begin exploring your data",
        bg=MINT_LIGHT,
        fg="#1A3C34",
        font=("Helvetica", 13, "bold"),
        pady=15
    ).pack()

    return banner

def insights_table(df):
    """Returns a table of missing values (column, % missing)."""

    missing = (df.isnull().mean() * 100).round(2)

    rows = []
    for col, pct in missing.items():
        rows.append([col, float(pct)])

    return np.array(rows)