import pandas as pd
import re
from config import paths
from pathlib import Path

RAW_DIR = paths.data_raw
PROCESSED_DIR = paths.data_processed
OUT_TRAIN = PROCESSED_DIR / "adult_income_data.csv"
OUT_TEST  = PROCESSED_DIR / "adult_income_data_test.csv"

names_file = RAW_DIR / "adult.names"

def process_data():
    train_path = RAW_DIR / "adult.data"
    test_path = RAW_DIR / "adult.test"

    df_train = pd.read_csv(train_path, na_values=" ?")
    df_test = pd.read_csv(test_path, na_values=" ?")

    obj_cols = df_train.select_dtypes(include=[object]).columns
    df_train[obj_cols] = df_train[obj_cols].apply(lambda x: x.str.strip())
    df_test[obj_cols] = df_test[obj_cols].apply(lambda x: x.str.strip())

    df_train.to_csv(OUT_TRAIN, index=False)
    df_test.to_csv(OUT_TEST, index=False)