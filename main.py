from src.data_loader import DataLoader
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import matplotlib.pyplot as plt
import pandas as pd

def run_training():
    # 1. Load Data
    loader = DataLoader("data/application_train.csv", "data/bureau.csv")
    df = loader.load_and_merge()
    
    # 2. Preprocessing
    X = df.drop(columns=['SK_ID_CURR', 'TARGET'])
    y = df['TARGET']
    
    for col in X.select_dtypes(include='object').columns:
        X[col] = X[col].astype('category')
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 3. Train LightGBM
    print("Training LightGBM Model...")
    model = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        eval_metric='auc',
        callbacks=[lgb.early_stopping(stopping_rounds=50)]
    )
    
    # 4. Evaluate
    print("\nEvaluating...")
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"✅ Model AUC Score: {auc:.4f}")
    
    # 5. Feature Importance Plot
    print("Plotting Feature Importance...")
    lgb.plot_importance(model, max_num_features=20, figsize=(10, 6))
    plt.title("Top 20 Features Driving Loan Default")
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    print("Saved feature_importance.png")

if __name__ == "__main__":
    run_training()