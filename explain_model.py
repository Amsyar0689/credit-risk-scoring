import shap
import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd
from src.data_loader import DataLoader
from sklearn.model_selection import train_test_split
import numpy as np

# 1. Retrain/Load Model
print("Loading data and model...")
loader = DataLoader("data/application_train.csv", "data/bureau.csv")
df = loader.load_and_merge()

X = df.drop(columns=['SK_ID_CURR', 'TARGET'])
y = df['TARGET']

# Convert categories
for col in X.select_dtypes(include='object').columns:
    X[col] = X[col].astype('category')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=31)
model.fit(X_train, y_train, callbacks=[lgb.early_stopping(50)], eval_set=[(X_test, y_test)])

# 2. Initialize SHAP Explainer
print("\nCalculating SHAP values...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# --- Handle different SHAP output formats ---
# Logic: If it returns a list (old version), take index 1. 
# If it returns a numpy array (new version), take it as is.
if isinstance(shap_values, list):
    class_shap_values = shap_values[1]
    expected_value = explainer.expected_value[1]
else:
    class_shap_values = shap_values
    # Check if expected_value is a list or scalar
    if isinstance(explainer.expected_value, list) or isinstance(explainer.expected_value, np.ndarray):
        expected_value = explainer.expected_value[1] if len(explainer.expected_value) > 1 else explainer.expected_value[0]
    else:
        expected_value = explainer.expected_value

# 3. Summary Plot
plt.figure(figsize=(10, 8))
shap.summary_plot(class_shap_values, X_test, show=False) 
plt.title("Global Risk Drivers (SHAP Summary)")
plt.tight_layout()
plt.savefig("shap_summary.png")
print("Saved shap_summary.png")

# 4. Individual Force Plot
print("Generating explanation for a single customer...")

y_pred = model.predict_proba(X_test)[:, 1]
# Get the first index where prob > 0.7
high_risk_indices = [i for i, p in enumerate(y_pred) if p > 0.7]

if high_risk_indices:
    high_risk_idx = high_risk_indices[0]
    
    # Visualize
    shap.initjs()
    force_plot = shap.force_plot(
        expected_value,
        class_shap_values[high_risk_idx],
        X_test.iloc[high_risk_idx],
        matplotlib=True,
        show=False
    )
    plt.savefig("shap_individual.png")
    print(f"Saved explanation for Customer {high_risk_idx} to shap_individual.png")
else:
    print("No high-risk customers found in test set (Probability > 0.7). Skipping force plot.")