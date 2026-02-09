#SLAVE AGENT (EDA AGENT)

import pandas as pd
import numpy as np
from typing import Dict, List
from scipy.stats import normaltest

import matplotlib.pyplot as plt
import seaborn as sns


# =====================================================
# BASIC OVERVIEW
# =====================================================

def eda_overview(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str),
        "non_null_count": df.notna().sum(),
        "null_count": df.isna().sum(),
        "null_percent": (df.isna().mean() * 100).round(2),
        "unique_values": df.nunique()
    })


# =====================================================
# NUMERIC SUMMARY
# =====================================================

def eda_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes(include="number")

    if num.empty:
        return pd.DataFrame()

    summary = num.describe().T
    summary["variance"] = num.var()
    summary["skewness"] = num.skew()
    summary["kurtosis"] = num.kurtosis()

    return summary


# =====================================================
# CATEGORICAL SUMMARY
# =====================================================

def eda_categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for col in df.select_dtypes(exclude="number").columns:
        vc = df[col].value_counts(dropna=True)

        if vc.empty:
            continue

        probs = vc / vc.sum()
        entropy = -(probs * np.log2(probs + 1e-9)).sum()

        unique_count = vc.shape[0]

        if unique_count <= 1:
            cat_type = "constant"
        elif unique_count == 2:
            cat_type = "binary"
        elif unique_count <= 10:
            cat_type = "low-cardinality"
        else:
            cat_type = "high-cardinality"

        rows.append({
            "column": col,
            "unique_values": unique_count,
            "most_frequent_value": vc.index[0],
            "most_frequent_pct": round(probs.iloc[0] * 100, 2),
            "entropy": round(entropy, 3),
            "category_type": cat_type
        })

    return pd.DataFrame(rows)


# =====================================================
# DISTRIBUTION + NORMALITY TEST
# =====================================================

def eda_distribution_analysis(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes(include="number")
    rows = []

    for col in num.columns:
        data = num[col].dropna()

        if len(data) < 8:
            continue

        stat, pvalue = normaltest(data)

        rows.append({
            "column": col,
            "mean": data.mean(),
            "median": data.median(),
            "std": data.std(),
            "skewness": round(data.skew(), 3),
            "kurtosis": round(data.kurtosis(), 3),
            "normality_pvalue": round(pvalue, 5),
            "is_normal_distribution": pvalue > 0.05
        })

    return pd.DataFrame(rows)


# =====================================================
# MISSING VALUE PATTERN
# =====================================================

def eda_missing_pattern(df: pd.DataFrame) -> pd.DataFrame:

    pattern = df.isnull().sum().to_frame("missing_count")
    pattern["missing_percent"] = (
        pattern["missing_count"] / len(df) * 100
    ).round(2)

    return pattern


# =====================================================
# OUTLIER ANALYSIS (IQR)
# =====================================================

def eda_outlier_severity(df: pd.DataFrame) -> pd.DataFrame:

    num = df.select_dtypes(include="number")
    rows = []

    for col in num.columns:

        q1 = num[col].quantile(0.25)
        q3 = num[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = ((num[col] < lower) | (num[col] > upper)).sum()

        rows.append({
            "column": col,
            "outlier_count": outliers,
            "outlier_percent": round(outliers / len(df) * 100, 2)
        })

    return pd.DataFrame(rows)


# =====================================================
# CORRELATION
# =====================================================

def eda_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df.select_dtypes(include="number").corr()


def eda_highly_correlated_features(df, threshold=0.85):

    corr = eda_correlation_matrix(df)
    pairs = []

    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):

            value = corr.iloc[i, j]

            if abs(value) >= threshold:
                pairs.append({
                    "feature_1": corr.columns[i],
                    "feature_2": corr.columns[j],
                    "correlation": round(value, 3)
                })

    return pairs


# =====================================================
# DATA QUALITY
# =====================================================

def eda_data_quality(df: pd.DataFrame):

    overview = eda_overview(df)

    constant_cols = overview.loc[
        overview["unique_values"] <= 1, "column"
    ].tolist()

    high_missing_cols = overview.loc[
        overview["null_percent"] > 40, "column"
    ].tolist()

    return {
        "constant_columns": constant_cols,
        "high_missing_columns": high_missing_cols
    }


# =====================================================
# HEALTH REPORT
# =====================================================

def eda_health_report(df: pd.DataFrame):

    alerts = []

    if df.duplicated().sum() > 0:
        alerts.append("Duplicate rows present")

    if df.isnull().mean().max() > 0.4:
        alerts.append("High missing value columns")

    if df.shape[0] < 500:
        alerts.append("Small dataset — risk of overfitting")

    return alerts


# =====================================================
# ---------------- PLOTS (DIRECT DISPLAY) --------------
# =====================================================

def plot_correlation_heatmap(df):

    num = df.select_dtypes(include="number")

    if num.shape[1] < 2:
        print("Not enough numeric columns for correlation plot")
        return

    plt.figure(figsize=(10, 7))
    sns.heatmap(num.corr(), cmap="coolwarm", annot=False)
    plt.title("Correlation Heatmap")
    plt.show()


def plot_numeric_distributions(df):

    num = df.select_dtypes(include="number")

    for col in num.columns:
        plt.figure(figsize=(5, 4))
        sns.histplot(num[col].dropna(), kde=True)
        plt.title(f"Distribution: {col}")
        plt.show()


def plot_boxplots(df):

    num = df.select_dtypes(include="number")

    for col in num.columns:
        plt.figure(figsize=(4, 4))
        sns.boxplot(y=num[col])
        plt.title(f"Boxplot: {col}")
        plt.show()


def plot_categorical_counts(df):

    for col in df.select_dtypes(exclude="number").columns:

        vc = df[col].value_counts().head(10)

        plt.figure(figsize=(6, 4))
        sns.barplot(x=vc.values, y=vc.index)
        plt.title(f"Category Distribution: {col}")
        plt.show()


# =====================================================
# MASTER EDA FUNCTION
# =====================================================

def run_eda(df: pd.DataFrame) -> Dict[str, object]:

    # Show plots
    plot_correlation_heatmap(df)
    plot_numeric_distributions(df)
    # plot_boxplots(df)
    # plot_categorical_counts(df)

    return {

        "shape": df.shape,
        "duplicates": int(df.duplicated().sum()),

        "overview": eda_overview(df),
        "numeric_summary": eda_numeric_summary(df),
        "categorical_summary": eda_categorical_summary(df),

        "distribution_analysis": eda_distribution_analysis(df),
        "missing_pattern": eda_missing_pattern(df),
        "outlier_severity": eda_outlier_severity(df),

        "correlation_matrix": eda_correlation_matrix(df),
        "highly_correlated_pairs": eda_highly_correlated_features(df),

        "data_quality": eda_data_quality(df),
        "health_report": eda_health_report(df)
    }


