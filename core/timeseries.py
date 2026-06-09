from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import warnings
import matplotlib.dates as mdates


try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.tsa.arima.model import ARIMA
    STATS_AVAILABLE = True
except ImportError:
    STATS_AVAILABLE = False

MINT = "#6AA89F"
MINT_LIGHT = "#D7EEEA"

def detect_datetime_columns(df: pd.DataFrame) -> list[str]:
    dt_cols = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue

        sample = df[col].dropna().astype(str).head(50)
        if sample.empty:
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(sample, errors="coerce")

        if parsed.notna().mean() > 0.8:
            dt_cols.append(col)

    return dt_cols


def prepare_timeseries(df, datetime_col, value_col, freq=None, dropna=True):
    ts_df = df[[datetime_col, value_col]].copy()
    ts_df[datetime_col] = pd.to_datetime(ts_df[datetime_col], errors="coerce")

    if dropna:
        ts_df = ts_df.dropna(subset=[datetime_col, value_col])

    ts_df = ts_df.sort_values(datetime_col)
    ts_df = ts_df.set_index(datetime_col)

    ts = ts_df[value_col].astype("float64")

    if freq is not None:
        ts = ts.resample(freq).mean()

    return ts

def ts_line_plot(ts, title=None):
    fig, ax = plt.subplots(figsize=(8, 2.2))
    ax.plot(ts.index, ts.values, color=MINT, linewidth=2)
    ax.set_title(title or f"{ts.name} over time", fontsize=13)
    ax.set_xlabel("Time")
    ax.set_ylabel(ts.name or "Value")
    fig.autofmt_xdate()
    fig.tight_layout(pad=0.8)
    return fig


def ts_rolling_plots(ts, window=7):
    roll_mean = ts.rolling(window).mean()
    roll_std = ts.rolling(window).std()

    fig_mean, ax_mean = plt.subplots(figsize=(8, 2.8))

    ax_mean.plot(ts.index, ts.values,
                 color="#CCCCCC", linewidth=1, alpha=0.25, label="Original")
    ax_mean.plot(roll_mean.index, roll_mean.values,
                 color=MINT, linewidth=2, label=f"{window}-window mean")

    ax_mean.set_title(f"Rolling Mean ({window})", fontsize=13)
    ax_mean.set_xlabel("Time")
    ax_mean.set_ylabel(ts.name or "Value")

    ax_mean.legend(
        loc="upper center",
        bbox_to_anchor=(0.80, -0.50),
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=9,
    )

    fig_mean.autofmt_xdate()
    fig_mean.subplots_adjust(bottom=0.40)

    fig_std, ax_std = plt.subplots(figsize=(8, 2.3))

    ax_std.plot(roll_std.index, roll_std.values, color=MINT, linewidth=2)

    ax_std.set_title(f"Rolling Standard Deviation ({window})", fontsize=13)
    ax_std.set_xlabel("Time")
    ax_std.set_ylabel("Std")

    fig_std.autofmt_xdate()
    fig_std.tight_layout(pad=0.8)

    return fig_mean, fig_std

def adf_test_summary(ts):
    if not STATS_AVAILABLE:
        return "statsmodels not installed → ADF unavailable."

    test_stat, pvalue, _, _, crit_vals, _ = adfuller(ts.dropna())

    txt = [
        "Augmented Dickey-Fuller Test",
        "-" * 40,
        f"Test statistic: {test_stat:.4f}",
        f"p-value      : {pvalue:.4f}",
        "",
        "Critical values:"
    ]
    for k, v in crit_vals.items():
        txt.append(f"  {k}: {v:.4f}")
    txt.append("")
    txt.append(
        "Conclusion: Series is LIKELY stationary (reject H0)."
        if pvalue < 0.05 else
        "Conclusion: Series is LIKELY non-stationary (fail to reject H0)."
    )
    return "\n".join(txt)


def ts_decomposition_plot(ts, model="additive", period=None):
    if not STATS_AVAILABLE:
        raise ImportError("statsmodels is required.")

    ts_clean = ts.dropna()

    if period is None:
        period = max(2, len(ts_clean) // 10)

    result = seasonal_decompose(ts_clean, model=model, period=period)
    fig = result.plot()

    locator = mdates.AutoDateLocator(minticks=4, maxticks=6)
    formatter = mdates.ConciseDateFormatter(locator)

    for ax in fig.axes:
        for line in ax.lines:
            line.set_color(MINT)
            line.set_linewidth(2)

        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
        ax.tick_params(axis="x", labelrotation=30, labelsize=9)

    fig.set_size_inches(8, 5.0)
    fig.tight_layout(pad=0.8)

    return fig


def timeseries_overview(df, datetime_col, value_col, freq=None, rolling_window=7):

    ts = prepare_timeseries(df, datetime_col, value_col, freq=freq)

    line_fig = ts_line_plot(ts, title=f"{value_col} over time")

    roll_mean_fig, roll_std_fig = ts_rolling_plots(ts, window=rolling_window)

    adf_summary = adf_test_summary(ts)

    decomp_fig = None
    if STATS_AVAILABLE and len(ts.dropna()) >= 30:
        try:
            decomp_fig = ts_decomposition_plot(ts)
        except:
            pass

    return {
        "ts": ts,
        "line_fig": line_fig,
        "roll_mean_fig": roll_mean_fig,
        "roll_std_fig": roll_std_fig,
        "adf_summary": adf_summary,
        "decomp_fig": decomp_fig,
    }


def advanced_timeseries_analysis(df, datetime_col=None, value_col=None):

    dt_cols = detect_datetime_columns(df)
    num_cols = df.select_dtypes(include="number").columns.tolist()

    if datetime_col is None:
        if not dt_cols:
            raise ValueError("No datetime-like column detected.")
        datetime_col = dt_cols[0]

    if value_col is None:
        if not num_cols:
            raise ValueError("No numeric column found.")
        value_col = num_cols[0]

    results = timeseries_overview(df, datetime_col, value_col)

    return {
        "datetime_col": datetime_col,
        "value_col": value_col,
        "fig_line": results["line_fig"],
        "fig_roll_mean": results["roll_mean_fig"],
        "fig_roll_std": results["roll_std_fig"],
        "fig_decomp": results["decomp_fig"],
        "adf_summary": results["adf_summary"],
    }
