import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats

MINT = "#6AA89F"
MINT_LIGHT = "#D7EEEA"

def numeric_hist_box_figure(df, col):
    data = df[col].dropna()

    q75, q25 = np.percentile(data, [75, 25])
    iqr = q75 - q25
    n = len(data)
    bin_width = 2 * iqr * (n ** (-1/3)) if iqr > 0 else None
    bins = int((data.max() - data.min()) / bin_width) if bin_width else 30
    bins = max(bins, 10)

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.histplot(data, kde=True, stat="density", bins=bins, ax=ax, color="#6AA89F")
    ax.set_title(f"Distribution of {col}")

    fig.tight_layout()
    return fig


def categorical_count_figure(df, col):
    data = df[col].astype(str).fillna("Missing")

    unique_count = data.nunique()
    if unique_count > 30:
        raise ValueError(
            f"Column '{col}' has {unique_count} unique categories.\n"
            "Categorical EDA only supports columns with fewer than 30 unique values.\n"
            "Try selecting a different categorical variable."
        )

    counts = data.value_counts().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(7, 4))

    sns.barplot(
        x=counts.index,
        y=counts.values,
        ax=ax,
        color=MINT
    )

    total = counts.sum()
    for i, v in enumerate(counts.values):
        ax.text(i, v + (0.01 * total), f"{v} ({v/total:.1%})",
                ha='center', va='bottom', fontsize=9)

    ax.set_title(f"Category Distribution: {col}")
    ax.set_ylabel("Count")
    ax.set_xlabel(col)
    plt.xticks(rotation=45, ha="right")

    fig.tight_layout()
    return fig


def corr_heatmap_figure(df):
    num_df = df.select_dtypes(include="number")
    num_df = num_df.loc[:, num_df.std() > 0]

    if num_df.shape[1] < 2:
        raise ValueError("Need at least two valid numeric columns for correlation.")

    clean_df = num_df.dropna()
    corr = clean_df.corr()

    fig, ax = plt.subplots(figsize=(7, 5))

    cmap = sns.light_palette(MINT, as_cmap=True)

    sns.heatmap(
        corr,
        cmap=cmap,
        annot=True,
        fmt=".2f",
        ax=ax
    )
    ax.set_title("Correlation Heatmap")

    fig.tight_layout()
    return fig


def normal_fit_figure(df, col):
    data = df[col].dropna()

    mu, sigma = stats.norm.fit(data)

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.histplot(
        data,
        stat="density",
        bins=30,
        ax=ax,
        color=MINT
    )

    x = np.linspace(data.min(), data.max(), 300)
    pdf = stats.norm.pdf(x, mu, sigma)
    ax.plot(x, pdf, color="black", linewidth=2, label=f"μ={mu:.3f}, σ={sigma:.3f}")

    ax.set_title(f"Normal Distribution Fit: {col}")
    ax.legend()

    fig.tight_layout()
    return fig, mu, sigma

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

MINT = "#6AA89F"
MINT_LIGHT = "#D7EEEA"
mint_cmap = LinearSegmentedColormap.from_list("mint_cmap", [MINT_LIGHT, MINT])


import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

MINT = "#6AA89F"
MINT_LIGHT = "#D7EEEA"
mint_cmap = LinearSegmentedColormap.from_list("mint_cmap", [MINT_LIGHT, MINT])


def missing_heatmap_figure(df):
    """
    Missing-data heatmap:

    - Uses only rows/columns that have at least one missing value
    - Rotated so columns are on the Y-axis (wide figure)
    """
    missing_bool = df.isna()

    total_missing = int(missing_bool.to_numpy().sum())
    if total_missing == 0:
        raise ValueError("Dataset has no missing values — nothing to plot.")

    cols_with_missing = missing_bool.any(axis=0)
    rows_with_missing = missing_bool.any(axis=1)

    filtered = missing_bool.loc[rows_with_missing, cols_with_missing]

    missing_matrix = filtered.T.astype(int)

    n_rows, n_cols = missing_matrix.shape
    fig_w = max(6, min(14, 0.4 * n_cols))
    fig_h = max(4, min(10, 0.4 * n_rows))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(
        missing_matrix,
        cmap=mint_cmap,
        cbar=True,
        linewidths=0.5,
        linecolor="white",
        ax=ax
    )

    ax.set_title("Missing Data Heatmap", fontsize=20, weight="bold")
    ax.set_xlabel("Rows with missing values", fontsize=14)
    ax.set_ylabel("Columns", fontsize=14)

    ax.set_xticklabels([])
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()
    return fig

def pairplot_figure(df):
    numeric_df = df.select_dtypes(include="number")

    if numeric_df.shape[1] < 2:
        raise ValueError("Need at least 2 numeric columns for pairplot.")

    MINT = "#6AA89F"
    MINT_LIGHT = "#D7EEEA"

    g = sns.pairplot(
        numeric_df,
        diag_kind="hist",
        plot_kws={"color": MINT, "alpha": 0.6},
        diag_kws={"color": MINT}
    )

    g.fig.suptitle("Pairplot (Scatter Matrix)", fontsize=18, weight="bold")

    return g.fig

def feature_importance_figure(names, values):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(names, values, color="#6AA89F")
    ax.set_title("Feature Importances", fontsize=18, weight="bold")
    ax.invert_yaxis()
    fig.tight_layout()
    return fig
def mint_table(headers, rows, fig_w=6, fig_h=1.5):
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        cellLoc="center",
        loc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(MINT)
        if r == 0:
            cell.set_facecolor(MINT_LIGHT)
            cell.set_text_props(weight="bold")

    fig.tight_layout(pad=0.1)
    return fig