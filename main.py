from src.cleaning.main import process_data
from src.eda.main import run_eda
import pandas as pd
from config import paths

def main():
    #process_data()

    #df = pd.read_csv(paths.data_processed / "adult_income_data_merged.csv")

    #df.info()
    #print(df.isna().sum())    
    
    #df_test.info()
    #print(df_test.isna().sum())

    #run_eda(df)
    import models.svm_rbf

if __name__ == "__main__":
    main()
