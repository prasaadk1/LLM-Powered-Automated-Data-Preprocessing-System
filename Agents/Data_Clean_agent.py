#SLAVE AGENT (DATA PREPROCESSING)

import pandas as pd
import numpy as np

def has_outliers(series: pd.Series) -> bool:
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return ((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).any()

def choose_numeric_fill(series: pd.Series) -> float:
    series = series.dropna()
    if series.empty:
        return np.nan
    if abs(series.skew()) > 1 or has_outliers(series):
        return series.median()
    return series.mean()

def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(exclude="number").columns:
        uniq = df[col].nunique(dropna=True)
        if uniq <= 10:
            df = pd.get_dummies(df, columns=[col], drop_first=True)
        else:
            df[col] = df[col].astype("category").cat.codes
    return df

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(how="all").copy()
    for col in df.select_dtypes(include="number").columns:
        if df[col].isna().any():
            df[col] = df[col].fillna(choose_numeric_fill(df[col]))
    for col in df.select_dtypes(exclude="number").columns:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])
    return encode_categorical(df)
