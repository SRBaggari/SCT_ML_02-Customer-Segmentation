"""
Turning cluster numbers into human-readable customer segments.

Names and descriptions are generated from each cluster's ACTUAL averages,
compared with the whole customer base. Nothing is hardcoded per cluster
number, so the labels stay correct if the data or K changes.
"""

from typing import Dict, List

import pandas as pd

from src import config


def _level(value: float, mean: float, std: float, labels=("Low", "Average", "High")) -> str:
    """Classify a value as low / average / high relative to the dataset.

    A cluster is "High" if its average is more than 0.5 standard deviations
    above the overall mean, "Low" if more than 0.5 below, otherwise "Average".
    """
    if std == 0:
        return labels[1]
    z = (value - mean) / std
    if z > 0.5:
        return labels[2]
    if z < -0.5:
        return labels[0]
    return labels[1]


def _age_group(age: float) -> str:
    if age < 30:
        return "young adults"
    if age < 45:
        return "adults in their 30s-40s"
    if age < 60:
        return "middle-aged customers"
    return "senior customers"


# Short marketing-style names for each (income, spending) combination.
_NAMES = {
    ("High", "High"): "Premium Spenders",
    ("High", "Average"): "Affluent Regulars",
    ("High", "Low"): "Careful Affluent",
    ("Average", "High"): "Enthusiastic Shoppers",
    ("Average", "Average"): "Mainstream Customers",
    ("Average", "Low"): "Reserved Shoppers",
    ("Low", "High"): "Trend-Driven Spenders",
    ("Low", "Average"): "Budget Regulars",
    ("Low", "Low"): "Budget Conscious",
}

_STRATEGY = {
    ("High", "High"): "Most valuable group: offer loyalty perks, VIP events and premium products.",
    ("High", "Average"): "Upsell with personalised recommendations and premium bundles.",
    ("High", "Low"): "Untapped potential: win them over with quality-focused, exclusive offers.",
    ("Average", "High"): "Reward their engagement with loyalty points and early access to sales.",
    ("Average", "Average"): "Keep engaged with seasonal campaigns and broad promotions.",
    ("Average", "Low"): "Encourage visits with targeted discounts and value messaging.",
    ("Low", "High"): "Highly engaged despite lower income: trendy, affordable items and flash deals.",
    ("Low", "Average"): "Promote value packs and everyday low prices.",
    ("Low", "Low"): "Price-sensitive: focus on essentials, coupons and value offers.",
}


def cluster_profiles(df: pd.DataFrame, label_col: str = "Cluster") -> pd.DataFrame:
    """Average age / income / spending score and size for every cluster."""
    profile = (
        df.groupby(label_col)
        .agg(
            Customers=(config.ID_COL, "count"),
            Avg_Age=(config.AGE_COL, "mean"),
            Avg_Income=(config.INCOME_COL, "mean"),
            Avg_Spending=(config.SPENDING_COL, "mean"),
            Female_Share=(config.GENDER_COL, lambda g: (g == "Female").mean()),
        )
        .reset_index()
    )
    profile["Share"] = profile["Customers"] / profile["Customers"].sum()
    return profile


def describe_segments(profile: pd.DataFrame, df: pd.DataFrame) -> List[Dict]:
    """
    Build a name, description and strategy for every cluster.

    Parameters
    ----------
    profile : output of `cluster_profiles`
    df : the full clustered dataset (used for the overall means / std devs)
    """
    inc_mean, inc_std = df[config.INCOME_COL].mean(), df[config.INCOME_COL].std()
    sp_mean, sp_std = df[config.SPENDING_COL].mean(), df[config.SPENDING_COL].std()

    segments = []
    for _, row in profile.iterrows():
        income = _level(row["Avg_Income"], inc_mean, inc_std)
        spending = _level(row["Avg_Spending"], sp_mean, sp_std)
        key = (income, spending)
        description = (
            f"Mostly {_age_group(row['Avg_Age'])} (average age {row['Avg_Age']:.0f}) with "
            f"{income.lower()} income (about ${row['Avg_Income']:.0f}k/year) and "
            f"{spending.lower()} spending (score {row['Avg_Spending']:.0f}/100)."
        )
        segments.append(
            {
                "cluster": int(row.iloc[0]),
                "name": _NAMES[key],
                "income_level": income,
                "spending_level": spending,
                "description": description,
                "strategy": _STRATEGY[key],
            }
        )

    # If two clusters end up with the same name (e.g. both "Budget Conscious"
    # but different ages), add an age hint so every name is unique.
    names = [s["name"] for s in segments]
    for seg in segments:
        if names.count(seg["name"]) > 1:
            age = profile.loc[profile.iloc[:, 0] == seg["cluster"], "Avg_Age"].iloc[0]
            seg["name"] = f"{seg['name']} ({'Younger' if age < df[config.AGE_COL].mean() else 'Older'})"

    # Last resort: if names still collide, add the cluster number.
    names = [s["name"] for s in segments]
    for seg in segments:
        if names.count(seg["name"]) > 1:
            seg["name"] = f"{seg['name']} #{seg['cluster']}"
    return segments
