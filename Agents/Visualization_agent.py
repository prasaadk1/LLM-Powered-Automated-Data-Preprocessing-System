import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


OUTPUT_DIR = "visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_visualization(df: pd.DataFrame):

    plots_created = []

    numeric_cols = df.select_dtypes(include="number").columns
    cat_cols = df.select_dtypes(include="object").columns

    # ---------------------------------
    # 1. CORRELATION HEATMAP
    # ---------------------------------
    if len(numeric_cols) >= 2:
        plt.figure(figsize=(10, 6))
        corr = df[numeric_cols].corr()

        sns.heatmap(corr, annot=False, cmap="coolwarm")
        heatmap_path = f"{OUTPUT_DIR}/correlation_heatmap.png"

        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(heatmap_path)
        plt.close()

        plots_created.append(heatmap_path)

    # ---------------------------------
    # 2. NUMERIC DISTRIBUTION
    # ---------------------------------
    if len(numeric_cols) >= 1:

        col = numeric_cols[0]

        plt.figure(figsize=(8, 5))
        sns.histplot(df[col], kde=True)

        path = f"{OUTPUT_DIR}/histogram_{col}.png"

        plt.title(f"Distribution of {col}")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

        plots_created.append(path)

    # ---------------------------------
    # 3. BOXPLOT (OUTLIERS)
    # ---------------------------------
    if len(numeric_cols) >= 1:

        col = numeric_cols[0]

        plt.figure(figsize=(8, 5))
        sns.boxplot(x=df[col])

        path = f"{OUTPUT_DIR}/boxplot_{col}.png"

        plt.title(f"Outlier Detection: {col}")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

        plots_created.append(path)

    # ---------------------------------
    # 4. CATEGORICAL BAR CHART
    # ---------------------------------
    if len(cat_cols) >= 1:

        col = cat_cols[0]

        top_vals = df[col].value_counts().head(10)

        plt.figure(figsize=(9, 5))
        sns.barplot(x=top_vals.index, y=top_vals.values)

        plt.xticks(rotation=45)

        path = f"{OUTPUT_DIR}/bar_{col}.png"

        plt.title(f"Category Distribution: {col}")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

        plots_created.append(path)

    # ---------------------------------
    # 5. SCATTER PLOT (TOP CORRELATED)
    # ---------------------------------

    if len(numeric_cols) >= 2:

        corr_matrix = df[numeric_cols].corr().abs()

        upper = corr_matrix.where(
            ~np.tril(np.ones(corr_matrix.shape)).astype(bool)
        )

        top_pair = upper.stack().idxmax()

        x_col, y_col = top_pair

        plt.figure(figsize=(7, 5))
        sns.scatterplot(data=df, x=x_col, y=y_col)

        path = f"{OUTPUT_DIR}/scatter_{x_col}_{y_col}.png"

        plt.title(f"Scatter Plot: {x_col} vs {y_col}")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

        plots_created.append(path)


    return plots_created
