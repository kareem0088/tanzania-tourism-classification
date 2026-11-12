"""
src/features/encoding.py
==========================
Module Specifications:
- Process and encode categorical features and the target variable.
- This file is called exclusively after the train-test split process to prevent data leakage.
"""

import pandas as pd
from src.config import BASE_CATEGORICAL_COLS, CATEGORICAL_COLS, TARGET_COL
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder


class DataEncoder:
    """
    A robust and flexible encoder designed for Machine Learning pipelines and Data Generation.
    
    This class handles Ordinal Encoding for categorical features and Label Encoding for 
    the target variable. It supports two modes:
    1. Pre-split mode: Fits exclusively on training data and transforms test data to prevent data leakage.
    2. Full DataFrame mode: Fits and transforms an entire dataset for unsupervised tasks or data generation.

    Attributes:
        splited_data (bool): Flag indicating whether the data is pre-split (True) or a single DataFrame (False).
        X_train (pd.DataFrame, optional): Training features dataset.
        X_test (pd.DataFrame, optional): Testing features dataset.
        y_train (pd.Series, optional): Training target variable.
        y_test (pd.Series, optional): Testing target variable.
        df (pd.DataFrame, optional): Complete single DataFrame for generation or holistic processing.
        categorical_cols (List[str]): List of column names to be treated as categorical.
        target_col (str): Name of the target column.

    Example:
        >>> encoder = DataEncoder(splited_data=True, X_train=X_tr, X_test=X_te, y_train=y_tr, y_test=y_te)
        >>> X_tr_enc, X_te_enc, y_tr_enc, y_te_enc = encoder.encode()
        >>> 
        >>> encoder_full = DataEncoder(splited_data=False, df=full_df)
        >>> df_encoded = encoder_full.encode()
    """
    def __init__(self, splited_data: bool, X_train: pd.DataFrame = None, X_test: pd.DataFrame = None, y_train: pd.Series = None, y_test: pd.Series = None, df: pd.DataFrame = None):
        if splited_data == True:
            self.splited_data = splited_data
            self.X_train = X_train
            self.X_test = X_test
            self.y_train = y_train
            self.y_test = y_test
        else:
            self.splited_data = splited_data
            self.df = df

        
    def slpitted_encode(self) -> pd.DataFrame:
        encoder = OrdinalEncoder(
        handle_unknown='use_encoded_value',
        unknown_value=-1
        )

        self.X_train[CATEGORICAL_COLS] = encoder.fit_transform(self.X_train)
        self.X_test[CATEGORICAL_COLS] = encoder.transform(self.X_test)

        label_encoder = LabelEncoder()

        self.y_train = label_encoder.fit_transform(self.y_train)
        self.y_test = label_encoder.transform(self.y_test)
        return self.X_train, self.X_test, self.y_train, self.y_test




    def df_encode(self) -> pd.DataFrame:
        encoder = OrdinalEncoder(
        handle_unknown='use_encoded_value',
        unknown_value=-1
        )
        self.df[BASE_CATEGORICAL_COLS] = encoder.fit_transform(self.df[BASE_CATEGORICAL_COLS])
        self.df[TARGET_COL] = LabelEncoder().fit_transform(self.df[TARGET_COL])
        return self.df

    def encode(self) -> pd.DataFrame:
        if self.splited_data:
            return self.slpitted_encode()
        else:
            return self.df_encode()


''' Note: We decided to keep the standard encoding for
    the country column since we are using tree-based models,
    which handle ordinal-encoded categorical features 
    effectively without dimensionality explosion. '''