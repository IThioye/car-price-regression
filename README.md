# Used Car Price Regression

Portfolio data science project for predicting used-car selling prices from vehicle attributes such as age, mileage, fuel type, transmission, engine capacity, torque and max power.

The project is built around a Jupyter notebook that cleans two Kaggle car datasets, merges them into a common schema, explores the main price drivers, compares several regression algorithms and trains a stacked ensemble model.

## Project Overview

- **Goal:** estimate the selling price of used cars from structured vehicle characteristics.
- **Task type:** supervised regression.
- **Main notebook:** [`car_price_regression.ipynb`](car_price_regression.ipynb).
- **Datasets:** `Car details v3.csv` and `car details v4.csv`.
- **Best model:** stacking regressor using Gradient Boosting, Random Forest and XGBoost base estimators, with Gradient Boosting as final estimator.
- **Headline result:** validation R2 score of **0.9144** and full processed-dataset R2 score of **0.9417** for the final stacked model.

## Repository Structure

```text
.
|-- Car details v3.csv
|-- car details v4.csv
|-- car_price_regression.ipynb
|-- docs/
|   `-- REPORT.md
|-- project_info.json
|-- requirements.txt
`-- README.md
```

## Methodology

1. Load the primary used-car dataset.
2. Clean numeric columns stored with units:
   - mileage in kmpl
   - engine capacity in cc
   - max power in bhp
   - torque in Nm, including kgm-to-Nm conversion
3. Load a second compatible car dataset and align its schema with the primary dataset.
4. Merge both datasets and handle missing values.
5. Explore feature distributions, categorical imbalance, target distribution and mixed-type correlations.
6. Encode categorical variables and apply log transformation to reduce scale differences.
7. Compare multiple regression models with `KFold` cross-validation using MSE.
8. Train a final stacking regressor and inspect feature importances.

## Model Comparison

Cross-validation in the notebook compares:

| Model | Mean validation MSE |
| --- | ---: |
| Gradient Boosting Regressor | 205,401,783,227.40 |
| Random Forest Regressor | 222,817,153,785.21 |
| XGBoost Regressor | 253,255,086,899.20 |
| LightGBM Regressor | 320,126,188,321.05 |
| Linear Regression | 971,435,151,035.86 |
| Ridge Regression | 983,928,625,545.57 |

Gradient Boosting produced the lowest validation MSE among the standalone models. The final model combines the strongest tree-based regressors in a stacking ensemble.

## Key Findings

- `max_power (bhp)` is the strongest feature in the final ensemble importance analysis.
- `year` is the second most important feature, showing that newer cars retain higher selling prices.
- `torque (Nm)`, `km_driven`, `engine (cc)` and `transmission` also contribute to the price signal.
- The residual analysis suggests most errors are concentrated around zero, with predicted prices generally close to actual prices on a log-log actual-vs-predicted plot.

## Reproduce Locally

Create an environment and install dependencies:

```bash
pip install -r requirements.txt
```

Then open the notebook:

```bash
jupyter notebook car_price_regression.ipynb
```

## Notes

The notebook is exploratory and portfolio-oriented. For a production-grade version, the next improvements would be to move preprocessing into a scikit-learn `Pipeline`, fit encoders inside each split to reduce leakage risk, evaluate on an external test set and persist the final model artifact.
