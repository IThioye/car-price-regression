# Report: Used Car Price Regression

## 1. Mission

The objective of this project is to predict the selling price of used cars from technical and commercial attributes such as year, kilometers driven, fuel type, transmission, owner history, mileage, engine capacity, max power, torque and seats.

This is a supervised regression problem. The expected output is a continuous price value, not a class label.

## 2. Data

The project combines two Kaggle used-car datasets:

- `Car details v3.csv`
- `car details v4.csv`

The second dataset is reshaped to match the schema of the first one before concatenation. After merging, the dataset contains **8,980 rows** and **13 columns**.

After spline interpolation, **12 rows** have invalid negative torque values. These rows are removed before modeling, leaving a final modeling dataset of **8,968 rows**.

## 3. Data Preparation

Several variables initially contain numeric values mixed with units. The notebook extracts and standardizes them:

| Raw feature | Clean feature | Unit |
| --- | --- | --- |
| `mileage` | `mileage (kmpl)` | km/l |
| `engine` | `engine (cc)` | cc |
| `max_power` | `max_power (bhp)` | bhp |
| `torque` / `Max Torque` | `torque (Nm)` | Nm |

Missing values after the dataset fusion:

| Feature | Missing values |
| --- | ---: |
| `mileage (kmpl)` | 2,262 |
| `engine (cc)` | 288 |
| `max_power (bhp)` | 286 |
| `seats` | 272 |
| `torque (Nm)` | 289 |

After imputation, all features have **0 missing values**. Seats are forward-filled, while mileage, engine, max power and torque are filled with spline interpolation.

## 4. Exploratory Analysis

The numerical variables and the target price are not normally distributed. This is expected for used-car prices: most cars are concentrated in affordable price ranges, while a smaller number of expensive cars creates a long right tail.

![Numerical feature distributions](figures/numeric_distributions.png)

The categorical features are imbalanced. For example, the dataset contains many more individual sellers than dealer or corporate sellers, and manual transmission is much more frequent than automatic transmission.

![Categorical feature distributions](figures/categorical_distributions.png)

The car model distribution is not dominated by one single model. The top model represents only a small share of the dataset, which helps reduce extreme single-model concentration.

![Top car models](figures/top_car_models.png)

The target variable is skewed, which motivates the log transformation used before modeling.

![Selling price density](figures/price_density.png)

## 5. Correlation and Price Drivers

The mixed-type association matrix shows the strongest relationships with `selling_price`:

| Feature | Association with `selling_price` |
| --- | ---: |
| `name` | 0.9897 |
| `max_power (bhp)` | 0.7313 |
| `transmission` | 0.5179 |
| `torque (Nm)` | 0.5104 |
| `engine (cc)` | 0.4855 |
| `year` | 0.3468 |
| `owner` | 0.2306 |
| `mileage (kmpl)` | 0.2140 |
| `fuel` | 0.1658 |
| `km_driven` | -0.1627 |

The very high association for `name` is intuitive because the model name contains brand and trim information, which strongly determines market value. It should still be interpreted carefully because high-cardinality identifiers can make validation scores optimistic if the same models appear in both train and validation sets.

![Correlation matrix](figures/correlation_matrix.png)

## 6. Modeling

The notebook compares six regression models with 5-fold `KFold` cross-validation. Features are label-encoded for categorical variables and log-transformed to reduce scale differences.

| Model | Validation MSE | Validation RMSE | Train MSE |
| --- | ---: | ---: | ---: |
| Linear Regression | 971,435,151,035.86 | 985,614.10 | 956,208,716,069.25 |
| Ridge Regression | 983,928,625,545.57 | 991,931.76 | 968,039,689,001.02 |
| Random Forest Regressor | 222,817,153,785.21 | 472,035.12 | 33,756,781,047.86 |
| Gradient Boosting Regressor | 205,401,783,227.40 | 453,212.74 | 77,770,722,284.88 |
| XGBoost Regressor | 253,255,086,899.20 | 503,244.56 | 5,506,389,299.20 |
| LightGBM Regressor | 320,126,188,321.05 | 565,796.95 | 124,263,645,290.38 |

Gradient Boosting obtains the lowest validation MSE among the standalone models. The final model is a stacking regressor using:

- Gradient Boosting Regressor
- Random Forest Regressor
- XGBoost Regressor
- Gradient Boosting Regressor as final estimator

![Model MSE comparison](figures/model_mse_comparison.png)

## 7. Final Evaluation

The final stacked model reports:

| Split | R2 score |
| --- | ---: |
| Train | 0.9477 |
| Validation | 0.9144 |
| Full processed dataset | 0.9417 |

The validation R2 score is the most useful number for estimating generalization inside this notebook. The full processed-dataset R2 is higher because it includes rows used for fitting.

The actual-vs-predicted plot shows that predictions broadly follow the diagonal, especially when plotted on log scales.

![Actual vs predicted prices](figures/actual_vs_predicted.png)

The residual plot shows most errors centered around zero, although some large residuals remain. This is normal for car-price prediction because high-end vehicles and rare trims can be harder to estimate.

![Residual plot](figures/residual_plot.png)

The residual distribution is roughly centered around zero but not perfectly normal.

![Residual histogram](figures/residual_histogram.png)

## 8. Why Are the MSE Values So High?

The MSE values look huge because the target variable is a car price, often in the hundreds of thousands or millions, and MSE squares the prediction error.

For example:

- an error of `100,000` becomes `10,000,000,000` after squaring;
- an error of `500,000` becomes `250,000,000,000` after squaring.

So an MSE around `205,401,783,227` does not mean the model is unusable. Its square root, RMSE, is around **453,213** in the original price unit. RMSE is easier to interpret because it is back on the same scale as `selling_price`.

This is also why R2 is useful here: the stacked model explains about **91%** of the variance on the validation split, even though the raw MSE number is large.

## 9. Limitations

A production-grade version could improve several points:

- replace manual preprocessing with a scikit-learn `Pipeline`;
- fit encoders and transformations inside each fold to reduce leakage risk;
- use one-hot encoding or target encoding instead of plain label encoding for categorical variables;
- add MAE and MAPE for more business-readable errors;
- handle interpolation outliers more carefully, especially for mileage and torque;
- evaluate on an external test set;
- persist the trained model and expose a small inference interface.

## 10. Conclusion

The project demonstrates a complete regression workflow: dataset fusion, unit cleaning, imputation, EDA, model comparison, ensemble learning and residual analysis.

The best standalone model is Gradient Boosting by validation MSE. The final stacked model reaches a **validation R2 of 0.9144** and a **full processed-dataset R2 of 0.9417**. The strongest price drivers are car model identity, max power, transmission, torque, engine capacity and year.
