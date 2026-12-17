"""Helper functions for data inspection: outliers and missing values.

Module Specifications:
- Provide general utility and helper functions for data
  inspection, including exploratory data analysis (EDA)
  tasks such as detecting outliers using the IQR method
  and analyzing missing values.
- Centralize reusable helper functions to support data
  quality checks and validation across the pipeline.
"""

import sys
from pathlib import Path

import pandas as pd

notebook_dir = Path.cwd()
project_root = notebook_dir.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import BASE_NUMERIC_COLS


# ----------------------------------------------------------------------
#  outliers analysis (outliers count and percentage).
# ---------------------------------------------------------------------
def outliers(df):
    for col in BASE_NUMERIC_COLS:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)

        iqr = q3 - q1
        lower_b = q1 - 1.5 * iqr
        upper_b = q3 + 1.5 * iqr

        outliers_count = df[(df[col] < lower_b) | (df[col] > upper_b)][col].count()
        count_per = outliers_count / len(df) * 100

        print(f"{col} | outliers : {outliers_count} - {count_per:.2f}%")


# ----------------------------------------------------------------------
#  massing value analysis (number of missing values and percentage of missing values).
# ---------------------------------------------------------------------
def massing_analysis(df):
    dic = {}

    for col in df.columns:
        nan = df[col].isna().sum()
        len_of_df = len(df[col])
        re = nan / len_of_df * 100
        dic[col] = {
            "number of missing values": nan,
            "percentage of missing values": re.astype("float32").round(2),
        }

    df_missing = pd.DataFrame(dic).T
    df_missing = df_missing.replace(0, "")
    return df_missing
