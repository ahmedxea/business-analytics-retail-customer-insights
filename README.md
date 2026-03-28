# Online Retail II - Business Analytics & Machine Learning Pipeline

**Author:** Ahmed El Abed (60301047)
**Course:** DSAI 4103 - Business Analytics
**Dataset:** [Online Retail II (UCI) - Kaggle](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci)
**Power BI Dashboard:** [View Dashboard](https://myudst-my.sharepoint.com/:u:/g/personal/60301047_udst_edu_qa/IQDc2rrobxhMTI5Wh-Nh7ekPAaH6qB7e20FDdWTdXTIZIEo?e=Iybj8G)

## Project Overview

An end-to-end business analytics and machine learning pipeline analyzing a UK-based online retail store's transactional data (2009-2011). The project covers sales trend analysis, revenue forecasting, customer segmentation, and predictive modeling to support data-driven business decisions.

## What's Inside

| File | Description |
|------|-------------|
| `Online Retail II UCI - 60301047 Project.ipynb` | Main Jupyter Notebook with the full pipeline |
| `score.py` | Standalone scoring script for deployment |
| `customer_value_model.pkl` | Saved XGBoost model (joblib) |
| `data.zip` | Compressed dataset files (see below) |
| `rfm_segments.csv` | RFM customer segmentation results |
| `unique_countries_with_flags.csv` | Country flag URLs for Power BI dashboard |

## About data.zip

The dataset files exceed GitHub's 100MB file limit, so they are compressed into `data.zip` (28 MB). Extract before running the notebook:

```
unzip data.zip
```

This will produce:
- `online_retail_II.csv` (95 MB) - Raw dataset from Kaggle
- `cleaned_online_retail.csv` (103 MB) - Cleaned and feature-engineered dataset

## Pipeline Components

1. **Data Cleaning & Preprocessing** - Handling missing values, removing refunds and zero-price records
2. **Feature Engineering** - Time-based features and customer-level behavioral features
3. **Exploratory Data Analysis** - Temporal, geographic, product, and customer behavior analysis
4. **Time Series Forecasting** - ARIMA and SARIMA models for revenue prediction
5. **Customer Segmentation** - RFM analysis with K-Means clustering (4 segments)
6. **Classification Model** - Random Forest and XGBoost to predict high-value customers
7. **Cross-Validation** - 5-Fold Stratified CV (Mean AUC: 0.9917)
8. **SHAP Explainability** - Feature importance and prediction explanations
9. **Bias/Fairness Analysis** - Model performance evaluated across countries
10. **Model Packaging & Scoring** - Saved model + deployment-ready scoring function

## Models Used

- ARIMA (Time Series Forecasting)
- SARIMA (Seasonal Time Series Forecasting)
- K-Means Clustering (Customer Segmentation)
- Random Forest Classifier (High-Value Customer Prediction)
- XGBoost Classifier (High-Value Customer Prediction)

## Requirements

```
pip install pandas numpy matplotlib seaborn statsmodels scikit-learn xgboost shap joblib
```
