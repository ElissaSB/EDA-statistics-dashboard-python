from scipy import stats
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt

MINT = "#6AA89F"
MINT_LIGHT = "#D7EEEA"

def mint_table(headers, rows, figsize=(6, 2)):
    """
    Create a mint-styled table figure.
    headers: list of column labels
    rows: list of [label, value] rows
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)

    for key, cell in table.get_celld().items():

        if key[0] == 0:
            cell.set_facecolor(MINT_LIGHT)
            cell.set_text_props(weight="bold", color="#333")
        else:
            cell.set_facecolor("white")

        cell.set_edgecolor(MINT)
        cell.set_height(0.26)

    fig.tight_layout(pad=0.3)
    return fig
class StatsNotApplicable(ValueError):
    """Raised when a statistical test cannot be applied to the given data."""
    pass


def run_shapiro_table(df, col, return_results=False):
    from scipy.stats import shapiro

    stat, p = shapiro(df[col].dropna())
    decision = "Reject H0" if p < 0.05 else "Fail to Reject H0"

    rows = [
        ["Statistic (W)", f"{stat:.4f}"],
        ["p-value",        f"{p:.5f}"],
        ["Decision",       decision],
    ]

    fig = mint_table(["Metric", "Value"], rows)

    if return_results:
        return fig, {
            "W": stat,
            "p": p,
            "decision": decision,
            "col": col,
        }

    return fig


def run_ttest_table(df, num_col, cat_col, return_results=False):
    import scipy.stats as stats

    groups = df[cat_col].dropna().unique()
    if len(groups) != 2:
        raise StatsNotApplicable("t-test requires exactly 2 groups.")

    g1 = df[df[cat_col] == groups[0]][num_col].dropna()
    g2 = df[df[cat_col] == groups[1]][num_col].dropna()

    stat, p = stats.ttest_ind(g1, g2)

    df_eff = len(g1) + len(g2) - 2

    decision = "Reject H0" if p < 0.05 else "Fail to Reject H0"

    rows = [
        ["t-statistic", f"{stat:.4f}"],
        ["p-value",     f"{p:.5f}"],
        ["Decision",    decision],
    ]

    fig = mint_table(["Metric", "Value"], rows)

    if return_results:
        return fig, {
            "t": stat,
            "p": p,
            "df": float(df_eff),
            "decision": decision,
            "group1": str(groups[0]),
            "group2": str(groups[1]),
            "mean1": float(g1.mean()) if len(g1) > 0 else None,
            "mean2": float(g2.mean()) if len(g2) > 0 else None,
        }

    return fig

def run_anova_table(df, num_col, cat_col, return_results=False):
    import scipy.stats as stats

    if cat_col not in df.columns:
        raise StatsNotApplicable(
            f"Categorical column '{cat_col}' not found in the dataset.\n"
            "Please choose a valid categorical column."
        )

    groups = df[cat_col].dropna().unique()

    if len(groups) < 2:
        raise StatsNotApplicable("ANOVA requires 2 or more groups.")

    samples = [df[df[cat_col] == g][num_col].dropna() for g in groups]

    for s in samples:
        if len(s) < 2:
            raise StatsNotApplicable(
                "ANOVA requires each group to have at least 2 data points.\n"
                "One or more groups in the selected categorical column are too small."
            )

    stat, p = stats.f_oneway(*samples)
    decision = "Reject H0 (groups differ)" if p < 0.05 else "Fail to Reject H0 (no evidence of difference)"

    rows = [
        ["F-statistic", f"{stat:.4f}"],
        ["p-value", f"{p:.5f}"],
        ["Decision", decision]
    ]

    fig = mint_table(["Metric", "Value"], rows)

    if return_results:
        return fig, {
            "F": stat,
            "p": p,
            "decision": decision
        }

    return fig

def run_chi_square_table(df, col1, col2, return_results=False):
    import scipy.stats as stats
    import pandas as pd

    contingency = pd.crosstab(df[col1], df[col2])
    chi2, p, dof, expected = stats.chi2_contingency(contingency)

    decision = "Reject H0" if p < 0.05 else "Fail to Reject H0"

    rows = [
        ["Statistic (χ²)", f"{chi2:.4f}"],
        ["p-value",        f"{p:.5f}"],
        ["Decision",       decision],
    ]

    fig = mint_table(["Metric", "Value"], rows)

    if return_results:
        return fig, {
            "chi2": chi2,
            "p": p,
            "dof": int(dof),
            "decision": decision,
            "col1": col1,
            "col2": col2,
        }

    return fig


