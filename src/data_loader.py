import pandas as pd
import numpy as np

class DataLoader:
    def __init__(self, app_path, bureau_path):
        self.app_path = app_path
        self.bureau_path = bureau_path

    def load_and_merge(self):
        print("Loading datasets...")
        app_df = pd.read_csv(self.app_path)
        bureau_df = pd.read_csv(self.bureau_path)
        
        print(f"Application Data: {app_df.shape}")
        print(f"Bureau Data: {bureau_df.shape}")
        
        print("Aggregating Bureau History...")
        
        # Group by Current Applicant ID (SK_ID_CURR)
        bureau_agg = bureau_df.groupby('SK_ID_CURR').agg({
            'DAYS_CREDIT': ['mean', 'min', 'max'],    # How long ago were past loans?
            'CREDIT_DAY_OVERDUE': ['mean', 'max'],    # Were they ever late?
            'CNT_CREDIT_PROLONG': ['sum'],            # Did they extend loans?
            'AMT_CREDIT_SUM': ['mean', 'sum']         # How much did they borrow total?
        })
        
        # Flatten the MultiIndex columns (e.g., "DAYS_CREDIT_mean")
        bureau_agg.columns = ['_'.join(col) for col in bureau_agg.columns]
        bureau_agg.reset_index(inplace=True)
        
        # Left Join: Keep all current applicants, attach bureau info if it exists
        print("Merging datasets...")
        final_df = app_df.merge(bureau_agg, on='SK_ID_CURR', how='left')
        
        # Fill missing values for new columns (if no history, fill with 0 or NaN)
        final_df['CREDIT_DAY_OVERDUE_mean'] = final_df['CREDIT_DAY_OVERDUE_mean'].fillna(0)
        final_df['CREDIT_DAY_OVERDUE_max'] = final_df['CREDIT_DAY_OVERDUE_max'].fillna(0)
        
        print(f"Final Dataset Shape: {final_df.shape}")
        return final_df

if __name__ == "__main__":
    # Test the loader
    loader = DataLoader("data/application_train.csv", "data/bureau.csv")
    df = loader.load_and_merge()
    print(df.head())