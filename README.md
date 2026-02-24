# Customer Churn Prediction Analysis

This project delivers an end-to-end **Customer Churn Prediction Analysis** workflow. It generates a realistic telecom-like dataset, trains a machine learning model, evaluates performance, and exports analysis artifacts.

## What this project includes

- Synthetic customer dataset generation with business-style churn drivers.
- Data preprocessing pipeline:
  - Missing value handling
  - Numerical feature scaling
  - Categorical one-hot encoding
- Binary churn prediction model (Logistic Regression with class balancing).
- Evaluation package:
  - Accuracy
  - Precision
  - Recall
  - F1 score
  - ROC-AUC
  - Confusion matrix
  - Classification report
- Feature impact analysis via model coefficients.
- Exported CSV outputs for reporting and presentation.

## Project structure

```text
.
├── main.py
├── requirements.txt
├── README.md
├── src/
│   └── churn_analysis.py
└── outputs/  # generated after execution
```

## Setup & run

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the analysis:

```bash
python main.py
```

## Output files

After running, the following files are created inside `outputs/`:

- `customer_churn_data.csv` - generated dataset.
- `model_metrics.csv` - headline model metrics.
- `top_feature_importance.csv` - strongest coefficient-based churn signals.
- `confusion_matrix.csv` - confusion matrix table.

## Suggested major-project extensions

To make this an even stronger major project for coursework/demo:

1. Add exploratory data analysis visualizations (Seaborn/Matplotlib/Plotly).
2. Compare multiple models (Random Forest, XGBoost, CatBoost).
3. Add hyperparameter tuning (GridSearchCV/Optuna).
4. Build a Streamlit dashboard for interactive prediction and KPI tracking.
5. Add model explainability (SHAP/LIME).
6. Deploy as an API (FastAPI) with batch scoring support.

---

If you'd like, I can also create **Phase 2** with:
- EDA charts,
- model comparison,
- and a web dashboard,
so this becomes a complete final-year major project package.
