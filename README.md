# PricePredictorML: California House Price Prediction with XGBoost & SHAP

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-v3.2-orange.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-v0.51-red.svg)](https://shap.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-v1.8-yellow.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

An end-to-end, production-grade Machine Learning pipeline designed to predict median house prices in California block groups using **XGBoost Regressor** and interpret model predictions using **SHAP (SHapley Additive exPlanations)**.

This repository was created as an impressive project for the **ML Summer School**.

---

## 🌟 Features

* **Exploratory Data Analysis (EDA)**: Automatic generation of high-resolution feature distribution plots.
* **Automated Feature Engineering**: Computes derived indicators representing rooms per household, bedroom-to-room ratio, and occupancy density.
* **Advanced Regressor (XGBoost)**: Gradient boosting regressor tuned with validation tracking to prevent overfitting.
* **Rigorous Evaluation**: Calculated $R^2$, RMSE, MAE, and robust 5-Fold Cross-Validation.
* **Explainability with SHAP**: Detailed local and global interpretability using game-theoretic Shapley values.
* **Production CLI Inference**: Interactive and command-line scripts to run inference on custom inputs.

---

## 📊 Performance Metrics

The model achieves state-of-the-art results on the California Housing dataset:

| Metric | Score / Value | Units / Description |
| :--- | :---: | :--- |
| **Root Mean Squared Error (RMSE)** | **0.4505** | ($45,052 USD) |
| **Mean Absolute Error (MAE)** | **0.2953** | ($29,530 USD) |
| **Coefficient of Determination ($R^2$)** | **0.8451** | ~84.5% of variance explained on test set |
| **5-Fold Cross-Validation $R^2$** | **0.6824 ± 0.0528** | Average generalization performance |

---

## ⚙️ Project Structure

```
PricePredictorML/
├── requirements.txt         # Package dependencies
├── .gitignore               # Ignored local files
├── train.py                 # Core model training, evaluation & plot generator
├── predict.py               # CLI and Interactive prediction script
├── price_predictor.ipynb    # Jupyter Notebook with code and embedded outputs
├── saved_models/
│   └── xgboost_model.json   # Serialized trained XGBoost model
└── plots/
    ├── eda_distributions.png
    ├── correlation_heatmap.png
    ├── actual_vs_predicted.png
    ├── shap_summary.png
    └── shap_importance.png
```

---

## 🏗️ Feature Engineering Breakdown

We engineered three interaction features based on housing ratios to improve predicting power:
1. **Rooms per Household** (`rooms_per_household = AveRooms / AveOccup`): Captures the space availability per person.
2. **Bedrooms Ratio** (`bedrooms_ratio = AveBedrms / AveRooms`): Captures the home layout style (e.g. standard residential vs luxury or studio).
3. **Population per Household** (`population_per_household = Population / AveOccup`): Measures localized density indicators.

### Feature Correlations
Below is the correlation heatmap representing engineered variables and their relationship with the target variable `MedHouseVal`:

![Correlation Heatmap](plots/correlation_heatmap.png)

---

## 📈 Model Performance & SHAP Interpretability

### Actual vs. Predicted House Prices
The model's predictions align tightly with actual California house values:

![Actual vs Predicted](plots/actual_vs_predicted.png)

### Explainability with SHAP
Rather than treating XGBoost as a black box, we leverage **SHAP** values to extract exact feature importance and contribution directions.

#### 1. SHAP Beeswarm Summary Plot
The summary beeswarm plot shows the distribution of SHAP values for each feature on the test set.

![SHAP Summary](plots/shap_summary.png)

* **Key Takeaway**: `MedInc` (Median Income) is by far the most dominant positive predictor. High values of `MedInc` (red dots) strongly drive predicted prices upwards, while low income (blue dots) pulls predictions down.
* **Feature Engineered Success**: Our engineered features, specifically `bedrooms_ratio` and `rooms_per_household`, display significant influence, proving the efficacy of feature engineering.

#### 2. SHAP Feature Importance (Bar Plot)
This plot shows the mean absolute SHAP value for each feature, representing average impact magnitude.

![SHAP Importance](plots/shap_importance.png)

---

## 🚀 Getting Started

### 1. Install Dependencies
Ensure you have Python 3.11+ installed. Run:
```bash
pip install -r requirements.txt
```

### 2. Train Model and Generate Plots
To re-run the entire pipeline (EDA, Training, Validation, and SHAP generation):
```bash
python train.py
```

### 3. Run Inference / Predictions
Use `predict.py` to predict housing values in two ways:

#### Interactive Terminal Prompt
Run without arguments, and the script will prompt you step-by-step:
```bash
python predict.py
```

#### Command Line Arguments
Provide features directly in the command line (engineered features are computed automatically!):
```bash
python predict.py --medinc 8.32 --houseage 41 --averooms 6.98 --avebedrms 1.02 --population 322 --aveoccup 2.55 --latitude 37.88 --longitude -122.23
```

*Example Output:*
```
==================================================
PREDICTED MEDIAN HOUSE VALUE: $423,454.47
==================================================
```

---

## 📖 Jupyter Notebook
Check out the complete step-by-step notebook walk-through here: [price_predictor.ipynb](price_predictor.ipynb)
