# 🏦 Credit Risk Scoring Model (LightGBM + SHAP)

### 📊 Project Overview
This project implements a **Machine Learning Credit Scoring Model** to predict the probability of a loan applicant defaulting. Unlike standard black-box models, this solution prioritizes **Explainability (XAI)** and **Business Calibration**, ensuring that risk scores map directly to real-world default rates.

Using the **Home Credit Default Risk** dataset, the model aggregates alternative credit data (Bureau History) to build a robust **LightGBM** classifier. It achieves an **AUC of 0.76** and demonstrates a **21x separation** in default rates between the safest and riskiest customer tiers.

### 🚀 Key Features
* **Advanced Feature Engineering:** Aggregated 1-to-Many relational data from Credit Bureau records (e.g., "Average Days Overdue," "Total Debt Load") to capture historical behavior.
* **High-Performance Classifier:** Trained a Gradient Boosting model (LightGBM) optimized for tabular data, achieving **0.76 AUC**.
* **Business Calibration:** Verified model reliability using **Risk Decile Analysis**, proving that the top 10% risk tier captures a **27.9% default rate** (vs. 1.3% for the safest tier).
* **Explainable AI (XAI):** Integrated **SHAP (SHapley Additive exPlanations)** to generate:
    * **Global Explanations:** Identifying `EXT_SOURCE` and `DAYS_CREDIT` as top risk drivers.
    * **Local Explanations:** Automated "Loan Officer" waterfall plots explaining individual rejection decisions.

### 🛠️ Tech Stack
* **Core:** Python 3.10+, Pandas, NumPy
* **Modeling:** LightGBM, Scikit-Learn
* **Explainability:** SHAP (Shapley Values)
* **Visualization:** Matplotlib, Seaborn

### 📂 Project Structure
```text
credit-risk-scoring/
├── data/                   # Raw CSVs (Ignored by Git)
├── notebooks/
│   └── credit_risk_analysis.ipynb  # End-to-End Analysis (ETL, Training, XAI)
├── output/                 # Generated Charts (ROC, SHAP, Risk Tiers)
├── src/
│   ├── __init__.py
│   └── data_loader.py      # Relational Data Aggregation Pipeline
├── requirements.txt        # Dependencies
└── README.md
```

### 📈 Key Insights

1.  **Model Performance (ROC Curve)**  The model achieves a **ROC AUC of 0.76**, demonstrating strong discrimination capability. The density plot confirms a clear separation between compliant borrowers (Blue) and defaulters (Red).
    
2.  **Business Calibration (Risk Deciles)**  The model is strictly calibrated. As the predicted Risk Tier increases, the **Actual Default Rate** rises monotonically.
*   **Tier 0 (Safe):** 1.3% Default Rate
*   **Tier 9 (Risky):** 27.9% Default Rate
*   **Business Impact:** Auto-declining the top 2 tiers removes high-risk exposure while retaining safe volume.
    
3.  **Explainability (SHAP Waterfall)**  We can visualize exactly why a specific applicant was flagged as high risk. In the example below, despite high goods price, the applicant's **lack of external credit history** (Red Bars) pushed their probability to **83%**.

### 💻 How to Run

1.  **Clone the repository**
```bash
git clone [https://github.com/Amsyar0689/credit-risk-scoring.git](https://github.com/Amsyar0689/credit-risk-scoring.git)
cd credit-risk-scoring
```

2.  **Install Dependencies**
```bash
pip install -r requirements.txt
```

3.  **Download the Data (Important!)**  Due to GitHub file size limits, the raw Tweet dataset is not included.
*   Download the `application_train.csv` and `bureau.csv`datasets from [Kaggle] (https://www.kaggle.com/c/home-credit-default-risk/data).
*   Place it inside the data/ folder.

5.  **Run the Analysis**  Open the Jupyter Notebook to see the training pipeline and visualizations:
```bash
jupyter notebook notebooks/credit_risk_analysis.ipynb
```