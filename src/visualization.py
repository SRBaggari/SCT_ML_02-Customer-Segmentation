"""
Chart helpers (Matplotlib + Seaborn) with one consistent visual style.

Every function returns a Matplotlib Figure, so the same charts can be shown
in Streamlit (st.pyplot) or saved to disk by train.py.
"""

from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # draw without a window (works on servers / in tests)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
# Categorical colours, always assigned in this fixed order (cluster 0 -> first).
CLUSTER_COLORS = [
    "#257de0", "#f47230", "#00b894", "#f2a600",
    "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
]
# A different marker per cluster so groups are distinguishable without colour.
CLUSTER_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

PRIMARY = "#257de0"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"


def apply_style() -> None:
    """Set global Matplotlib defaults for clean, minimal charts."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_MUTED,
            "axes.titlecolor": TEXT,
            "axes.titleweight": "semibold",
            "axes.titlesize": 12.5,
            "axes.titlelocation": "left",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        }
    )


apply_style()


def cluster_color(cluster: int) -> str:
    return CLUSTER_COLORS[cluster % len(CLUSTER_COLORS)]


def cluster_marker(cluster: int) -> str:
    return CLUSTER_MARKERS[cluster % len(CLUSTER_MARKERS)]


def _new_fig(width: float = 5.6, height: float = 3.4):
    fig, ax = plt.subplots(figsize=(width, height), dpi=110)
    return fig, ax


# ---------------------------------------------------------------------------
# Dataset explorer charts
# ---------------------------------------------------------------------------
def histogram(df: pd.DataFrame, column: str, title: str, bins: int = 15):
    """Distribution of one numeric column."""
    fig, ax = _new_fig()
    sns.histplot(df[column], bins=bins, color=PRIMARY, edgecolor=SURFACE,
                 linewidth=1.5, alpha=0.9, ax=ax)
    mean = df[column].mean()
    ax.axvline(mean, color=TEXT, linewidth=1.2, linestyle="--")
    ax.annotate(f"mean {mean:.1f}", xy=(mean, ax.get_ylim()[1] * 0.95),
                xytext=(4, 0), textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("Customers")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def gender_chart(df: pd.DataFrame):
    """Horizontal bar of customers by gender, with direct value labels."""
    counts = df[config.GENDER_COL].value_counts().sort_values()
    fig, ax = _new_fig(height=2.4)
    bars = ax.barh(counts.index, counts.values, color=PRIMARY, height=0.55)
    total = counts.sum()
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_width() + total * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{value} ({value / total:.0%})", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, counts.max() * 1.25)
    ax.set_title("Customers by gender")
    ax.set_xlabel("Customers")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def age_by_gender(df: pd.DataFrame):
    """Box plot of age for each gender."""
    fig, ax = _new_fig(height=2.4)
    sns.boxplot(data=df, x=config.AGE_COL, y=config.GENDER_COL, color="#cfe2f8",
                linecolor=PRIMARY, width=0.5, ax=ax)
    ax.set_title("Age by gender")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


def correlation_heatmap(df: pd.DataFrame):
    """Correlation between the numeric features (diverging, grey midpoint)."""
    corr = df[config.FEATURE_COLUMNS].corr()
    fig, ax = _new_fig(width=5, height=3.8)
    cmap = sns.diverging_palette(250, 25, s=80, l=55, center="light", as_cmap=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=cmap, vmin=-1, vmax=1,
                linewidths=2, linecolor=SURFACE, cbar_kws={"shrink": 0.7}, ax=ax,
                annot_kws={"color": TEXT, "fontsize": 10})
    ax.set_title("Feature correlation")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Model selection charts
# ---------------------------------------------------------------------------
def elbow_chart(scores: pd.DataFrame, elbow_k: int, chosen_k: int):
    """Inertia vs K, with the elbow point highlighted."""
    fig, ax = _new_fig()
    ax.plot(scores["k"], scores["inertia"], color=PRIMARY, linewidth=2,
            marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
    row = scores.loc[scores["k"] == elbow_k].iloc[0]
    ax.scatter([elbow_k], [row["inertia"]], s=160, facecolor="none",
               edgecolor=TEXT, linewidth=1.5, zorder=5)
    ax.annotate(f"Elbow at k = {elbow_k}", xy=(elbow_k, row["inertia"]),
                xytext=(12, 12), textcoords="offset points", fontsize=9, color=TEXT)
    if chosen_k != elbow_k:
        ax.axvline(chosen_k, color=TEXT_MUTED, linewidth=1, linestyle=":")
        ax.annotate(f"final model k = {chosen_k}", xy=(chosen_k, ax.get_ylim()[1]),
                    xytext=(5, -14), textcoords="offset points", fontsize=9, color=TEXT_MUTED)
    ax.set_title("Elbow Method: inertia (WCSS) by number of clusters")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia")
    ax.set_xticks(scores["k"])
    fig.tight_layout()
    return fig


def silhouette_chart(scores: pd.DataFrame, chosen_k: int):
    """Silhouette Score vs K, with the chosen K highlighted."""
    fig, ax = _new_fig()
    ax.plot(scores["k"], scores["silhouette"], color=PRIMARY, linewidth=2,
            marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
    row = scores.loc[scores["k"] == chosen_k].iloc[0]
    ax.scatter([chosen_k], [row["silhouette"]], s=160, facecolor="none",
               edgecolor=TEXT, linewidth=1.5, zorder=5)
    ax.annotate(f"k = {chosen_k}: {row['silhouette']:.3f}", xy=(chosen_k, row["silhouette"]),
                xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + (high - low) * 0.12)  # headroom for the label
    ax.set_title("Silhouette Score by number of clusters (higher is better)")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(scores["k"])
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Cluster charts
# ---------------------------------------------------------------------------
def cluster_scatter(df: pd.DataFrame, x: str, y: str, segments: List[Dict],
                    centres: Optional[pd.DataFrame] = None,
                    highlight: Optional[Dict[str, float]] = None, title: str = "",
                    size: tuple = (7.2, 4.8)):
    """
    Scatter plot of customers coloured (and shaped) by cluster.

    centres : dataframe of cluster centres in original units (one row per cluster)
    highlight : optional {column: value} for a new customer to mark on the plot
    """
    names = {s["cluster"]: s["name"] for s in segments}
    fig, ax = _new_fig(width=size[0], height=size[1])
    for cluster in sorted(df["Cluster"].unique()):
        part = df[df["Cluster"] == cluster]
        ax.scatter(part[x], part[y], s=46, color=cluster_color(cluster),
                   marker=cluster_marker(cluster), edgecolor=SURFACE, linewidth=0.8,
                   alpha=0.9, label=f"{cluster}: {names.get(cluster, cluster)}")

    if centres is not None:
        for cluster, row in centres.iterrows():
            ax.scatter(row[x], row[y], s=230, color=cluster_color(cluster),
                       marker=cluster_marker(cluster), edgecolor=TEXT, linewidth=1.6, zorder=6)
            # Alternate label positions so neighbouring centres don't overlap.
            offset = (9, 7) if cluster % 2 == 0 else (-16, -18)
            ax.annotate(str(cluster), (row[x], row[y]), xytext=offset,
                        textcoords="offset points", fontsize=10, fontweight="bold", color=TEXT)

    if highlight is not None:
        ax.scatter(highlight[x], highlight[y], s=320, marker="*", color=TEXT,
                   edgecolor=SURFACE, linewidth=1.2, zorder=7, label="New customer")

    ax.set_title(title or f"Customer clusters: {y} vs {x}")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, title="Segment",
              title_fontsize=9)
    fig.tight_layout()
    return fig


def cluster_sizes(profiles: pd.DataFrame, segments: List[Dict]):
    """Horizontal bar of customers per cluster."""
    names = {s["cluster"]: s["name"] for s in segments}
    data = profiles.sort_values("Cluster", ascending=False)
    labels = [f"{c}: {names[c]}" for c in data["Cluster"]]
    fig, ax = _new_fig(width=4.8, height=0.42 * len(data) + 1.2)
    bars = ax.barh(labels, data["Customers"], color=[cluster_color(c) for c in data["Cluster"]],
                   height=0.6)
    for bar, n, share in zip(bars, data["Customers"], data["Share"]):
        ax.text(bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2,
                f"{n} ({share:.0%})", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, data["Customers"].max() * 1.2)
    ax.set_title("Customers per segment")
    ax.set_xlabel("Customers")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def profile_bars(profiles: pd.DataFrame, overall: Dict[str, float]):
    """
    Small multiples: average age, income and spending per cluster.

    One panel per measure (they have different units, so no shared axis).
    A dashed line marks the overall average for comparison.
    """
    measures = [("Avg_Age", "Average age", config.AGE_COL),
                ("Avg_Income", "Average income (k$)", config.INCOME_COL),
                ("Avg_Spending", "Average spending score", config.SPENDING_COL)]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), dpi=110, sharey=True)
    clusters = profiles["Cluster"].tolist()
    for ax, (col, title, feature) in zip(axes, measures):
        ax.barh([str(c) for c in clusters], profiles[col],
                color=[cluster_color(c) for c in clusters], height=0.6)
        for i, value in enumerate(profiles[col]):
            ax.text(value, i, f" {value:.0f}", va="center", fontsize=9, color=TEXT)
        ax.axvline(overall[feature], color=TEXT, linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlim(0, profiles[col].max() * 1.22)
        ax.grid(axis="y", visible=False)
    axes[0].set_ylabel("Cluster")
    axes[0].invert_yaxis()  # shared y-axis: flip once so cluster 0 is on top
    fig.text(0.99, 0.01, "dashed line = overall average", ha="right", fontsize=8, color=TEXT_MUTED)
    fig.tight_layout()
    return fig


def close(fig) -> None:
    """Free the memory used by a figure."""
    plt.close(fig)
