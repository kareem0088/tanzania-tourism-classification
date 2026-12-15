"""
src/preprocessing.py
=====================
Module Specifications:
- Handle data preprocessing, data cleaning, and initial transformations based on notebooks/02_data_preprocessing.ipynb before feature engineering and training.
- Note: This script must be executed first to initialize, build, and save the required data files and directories before running the pipeline.
"""

from pathlib import Path
import numpy as np 
import pandas as pd
from src.config import TRAIN_DATA_PATH, TEST_DATA_PATH, BASE_NUMERIC_COLS, BASE_CATEGORICAL_COLS, ID_COL, TARGET_COL

class Data_Preprocessor:
    def __init__(self, expected_columns: int, is_train: bool = True ):
        self.expected_columns = expected_columns
        self.is_train = is_train

    def load_data(self, file_path: Path) -> pd.DataFrame:
        if file_path.endswith('.csv'):
            raw_df = pd.read_csv(file_path)
        elif file_path.endswith('.parquet'):
            raw_df = pd.read_parquet(file_path)
        else:
            raise ValueError("Unsupported file format. Please provide a CSV or Parquet file.")

        if raw_df.shape[1] != self.expected_columns:
            raise ValueError("columns number unexpected.")
        return raw_df

    def datatypes(self, raw_df) -> pd.DataFrame:
        if ID_COL not in raw_df.columns:
            raise KeyError(f"{ID_COL}, is missing.")
        
        for col in BASE_NUMERIC_COLS:
            if col not in raw_df.columns:
                raise KeyError(f"{col}, is missing.")
        
            #if not (pd.api.types.is_integer_dtype(raw_df[col])):
                #raw_df[col] = raw_df[col].astype('Int64')
        
        for col in BASE_CATEGORICAL_COLS:
            if col not in raw_df.columns:
                raise KeyError(f"{col}, is missing.")
            if pd.api.types.is_object_dtype(raw_df[col]):
                continue
            elif pd.api.types.is_string_dtype(raw_df[col]):
                raw_df[col] = raw_df[col].astype(object)
            elif isinstance(raw_df[col].dtype, pd.CategoricalDtype):
                raw_df[col] = raw_df[col].astype(object)
            else:
                raise KeyError("categorical columns is not object.")
        if self.is_train:
            if TARGET_COL not in raw_df.columns:
                raise KeyError("Target column is missing.") 
            if not (pd.api.types.is_object_dtype(raw_df[TARGET_COL])):
                raise KeyError("Target column should be object")
        else:
            if TARGET_COL in raw_df.columns:
                raise KeyError("Target column is in test dataset")

        return raw_df

    def clean_duplicated(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        if raw_df.duplicated().sum() != 0:
            raw_df.drop_duplicates(inplace=True)
            raw_df.reset_index(drop=True, inplace=True)
        return raw_df

    def missing_alone(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        # for alone values 
        mask_alone = ((raw_df['total_female'] + raw_df['total_male']) <= 1).fillna(False)
        mask_nan = raw_df['travel_with'].isna()
        mask = mask_nan & mask_alone
        raw_df.loc[mask, 'travel_with'] = 'Alone'
        return raw_df

    def missing_spouse(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        mask_nan = raw_df['travel_with'].isna()
        mask_female = (raw_df['total_female'] == 1).fillna(False)  
        mask_male   = (raw_df['total_male'] == 1).fillna(False) 
        mask_purpose = raw_df['purpose'].isin(['Leisure and Holidays', 'Visiting Friends and Relatives'])

        mask = mask_nan & mask_female & mask_male & mask_purpose
        raw_df.loc[mask, 'travel_with'] = 'With Spouse' 
        return raw_df

    def clean_df(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        total_adult = raw_df['total_female'] + raw_df['total_male']

        mask_alone = (raw_df['travel_with'] == 'Alone') & (raw_df['total_male'] + raw_df['total_female'] > 2)
        # we will replace two value, 0 to 1, and 2 to 1 in same column 
        mask_children = (raw_df['travel_with'] == 'With Children') & (raw_df['total_male'] + raw_df['total_female'] < 1)
        # we will replace 1 to 2
        mask_friends = (raw_df['travel_with'] == 'With Other Friends/Relatives') & (raw_df['total_male'] + raw_df['total_female'] < 1)
        # we will replace 1 to 2
        mask_spouse = (raw_df['travel_with'] == 'With Spouse') & (raw_df['total_male'] + raw_df['total_female'] < 1)
        # we will replace 1 to 2
        mask_spouse_children = (raw_df['travel_with'] == 'With Spouse and Children') & (raw_df['total_male'] + raw_df['total_female'] < 2)
        # we will replace 2 to 3
        drop_masks = mask_alone | mask_children | mask_friends | mask_spouse | mask_spouse_children
        clean_df = raw_df.loc[~drop_masks]

        mask_alone_f = (clean_df['travel_with'] == 'Alone') & (clean_df['total_female'] == 2)
        mask_alone_m = (clean_df['travel_with'] == 'Alone') & ( clean_df['total_male'] == 2)
        mask_alone_b = (clean_df['travel_with'] == 'Alone') & (clean_df['total_female'] == 1) & (clean_df['total_male'] == 1)
        mask_alone_ff = (clean_df['travel_with'] == 'Alone') & (clean_df['total_female'] == 0) & (clean_df['total_male'] == 0)

        clean_df.loc[mask_alone_f, ['total_female', 'total_male']] = [1, 0]
        clean_df.loc[mask_alone_m, ['total_female', 'total_male']] = [0, 1]
        clean_df.loc[mask_alone_b, ['total_female', 'total_male']] = [0, 1]
        clean_df.loc[mask_alone_ff, ['total_female', 'total_male']] = [0, 1]

        #---------------------------------------------


        mask_children = (clean_df['travel_with'] == 'With Children') & (clean_df['total_female'] == 1)
        clean_df.loc[mask_children, ['total_female', 'total_male']] = [1, 1]
        mask_children_m = (clean_df['travel_with'] == 'With Children') & (clean_df['total_male'] == 1)
        clean_df.loc[mask_children_m, ['total_female', 'total_male']] = [0, 2]

        #---------------------------------------------

        mask_friends_f = (clean_df['travel_with'] == 'With Other Friends/Relatives') & (clean_df['total_female'] == 1)
        mask_friends_m = (clean_df['travel_with'] == 'With Other Friends/Relatives') & (clean_df['total_male'] == 1)
        clean_df.loc[mask_friends_f, ['total_female', 'total_male']] = [1, 1]
        clean_df.loc[mask_friends_m, ['total_female', 'total_male']] = [0, 2]

        #---------------------------------------------

        mask_spouse_f = (clean_df['travel_with'] == 'With Spouse') & (clean_df['total_female'] == 1) & (clean_df['total_male'] == 0)
        clean_df.loc[mask_spouse_f, ['total_female', 'total_male']] = [1, 1]
        mask_spouse_m = (clean_df['travel_with'] == 'With Spouse') & (clean_df['total_female'] == 0) & (clean_df['total_male'] == 1)
        clean_df.loc[mask_spouse_m, ['total_female', 'total_male']] = [1, 1]

        #---------------------------------------------

        mask_spouse_children_f = (clean_df['travel_with'] == 'With Spouse and Children') & (clean_df['total_female'] == 2) & (clean_df['total_male'] == 0)
        clean_df.loc[mask_spouse_children_f, ['total_female', 'total_male']] = [2, 1]
        mask_spouse_children_m = (clean_df['travel_with'] == 'With Spouse and Children') & (clean_df['total_female'] == 0) & (clean_df['total_male'] == 2)
        clean_df.loc[mask_spouse_children_m, ['total_female', 'total_male']] = [1, 2]
        mask_spouse_children_b = (clean_df['travel_with'] == 'With Spouse and Children') & (clean_df['total_female'] == 1) & (clean_df['total_male'] == 1)
        clean_df.loc[mask_spouse_children_b, ['total_female', 'total_male']] = [1, 2]
        return clean_df
        
    def drop_missing(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        if self.is_train:
            raw_df.dropna(inplace=True)
            raw_df.reset_index(drop=True, inplace=True)
        return raw_df
    
    def clean_values(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        raw_df['country'] = raw_df['country'].replace({

        'UNITED ARAB EMIRATES':'UAE', # is same country
        'BURGARIA' : 'BULGARIA', # is same country
        
        'SCOTLAND': 'UNITED KINGDOM', # scotland it's in united kingdom 

        # Spelling mistakes    
        'SWIZERLAND': 'SWITZERLAND',
        'DJIBOUT': 'DJIBOUTI',
        'PHILIPINES': 'PHILIPPINES',
        'UKRAIN': 'UKRAINE',
        'SOMALI': 'SOMALIA',
        'MORROCO': 'MOROCCO',
        'SAUD ARABIA': 'SAUDI ARABIA',
        'COSTARICA': 'COSTA RICA',
        'COMORO': 'COMOROS',
        'ECUADO': 'ECUADOR',
        'MALT': 'MALTA',
        'TRINIDAD TOBACCO': 'TRINIDAD AND TOBAGO' # only in train data

        })
        raw_df['main_activity'] = raw_df['main_activity'].replace({
            'Widlife Tourism':'Wildlife Tourism'
        })
        return raw_df

    def night_in_citys(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        df = raw_df.copy()
        valid_mask = (df["night_zanzibar"] <= 60) & (df["night_mainland"] <= 90)
        raw_df = df.loc[valid_mask].reset_index(drop=True)
        return raw_df
    
    def process_pipeline(self, file_path: str) -> pd.DataFrame:
        load_file = self.load_data(file_path)
        check_dtypes = self.datatypes(load_file)
        clean_dupl = self.clean_duplicated(check_dtypes)
        clean_m_alone = self.missing_alone(clean_dupl)
        clean_m_spouse = self.missing_spouse(clean_m_alone)
        clean_df = self.clean_df(clean_m_spouse)
        clean_missing = self.drop_missing(clean_df)
        clean_df = self.clean_values(clean_missing)
        process_df = self.night_in_citys(clean_df)
        return process_df

if __name__ == '__main__':
    train_df_pro = Data_Preprocessor(expected_columns=21, is_train=True)
    process_train_df = train_df_pro.process_pipeline(str(TRAIN_DATA_PATH))
    print(f"Train dataset was processed")
    print(f"missing value is {process_train_df.isna().sum().sum()} shape is {process_train_df.shape}")
   
    test_df_pro = Data_Preprocessor(expected_columns=20, is_train=False)
    process_test_df = test_df_pro.process_pipeline(str(TEST_DATA_PATH))
    print(f"Test dataset was processed")
    print(f"missing value is {process_test_df.isna().sum().sum()} shape is {process_test_df.shape}")
