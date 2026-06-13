import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

def main():
    # Create target directories if they don't exist
    os.makedirs('plots', exist_ok=True)
    os.makedirs('saved_models', exist_ok=True)
    
    # ----------------------------------------------------
    # Cell 1 - Imports & Data
    # ----------------------------------------------------
    print("=== Step 1: Loading California Housing Dataset ===")
    data = fetch_california_housing(as_frame=True)
    df = data.frame
    print(f"Dataset shape: {df.shape}")
    print("First 5 rows:")
    print(df.head())
    print()

    # ----------------------------------------------------
    # Cell 2 - EDA
    # ----------------------------------------------------
    print("=== Step 2: Exploratory Data Analysis (EDA) ===")
    print("Dataset description:")
    print(df.describe())
    missing_vals = df.isnull().sum().sum()
    print(f"\nMissing values: {missing_vals}")
    
    print("Saving feature distributions histogram...")
    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    for i, col in enumerate(df.columns):
        df[col].hist(ax=axes[i//3][i%3], bins=30, color='steelblue', edgecolor='black')
        axes[i//3][i%3].set_title(col)
    plt.tight_layout()
    plt.savefig('plots/eda_distributions.png', dpi=150)
    plt.close()
    print("EDA Distribution plot saved at 'plots/eda_distributions.png'.\n")

    # ----------------------------------------------------
    # Cell 3 - Feature Engineering
    # ----------------------------------------------------
    print("=== Step 3: Feature Engineering ===")
    # Engineer new features
    df['rooms_per_household'] = df['AveRooms'] / df['AveOccup']
    df['bedrooms_ratio'] = df['AveBedrms'] / df['AveRooms']
    df['population_per_household'] = df['Population'] / df['AveOccup']
    print("Engineered features: 'rooms_per_household', 'bedrooms_ratio', 'population_per_household'.")
    
    print("Saving feature correlation heatmap...")
    plt.figure(figsize=(12, 8))
    sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm')
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('plots/correlation_heatmap.png', dpi=150)
    plt.close()
    print("Correlation heatmap saved at 'plots/correlation_heatmap.png'.\n")

    # ----------------------------------------------------
    # Cell 4 - Train/Test Split
    # ----------------------------------------------------
    print("=== Step 4: Train/Test Split ===")
    X = df.drop('MedHouseVal', axis=1)
    y = df['MedHouseVal']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}\n")

    # ----------------------------------------------------
    # Cell 5 - Train XGBoost
    # ----------------------------------------------------
    print("=== Step 5: Training XGBoost Regressor ===")
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=100
    )
    
    # Save the trained model
    model_path = 'saved_models/xgboost_model.json'
    model.save_model(model_path)
    print(f"Trained model successfully saved to '{model_path}'.\n")

    # ----------------------------------------------------
    # Cell 6 - Evaluate
    # ----------------------------------------------------
    print("=== Step 6: Model Evaluation ===")
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    print(f"RMSE : {rmse:.4f}")
    print(f"MAE  : {mae:.4f}")
    print(f"R²   : {r2:.4f}")

    print("Running 5-Fold Cross-Validation...")
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
    print(f"CV R² : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    print("Saving Actual vs Predicted plot...")
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.3, color='steelblue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Price ($100k)')
    plt.ylabel('Predicted Price ($100k)')
    plt.title('Actual vs Predicted House Prices')
    plt.tight_layout()
    plt.savefig('plots/actual_vs_predicted.png', dpi=150)
    plt.close()
    print("Actual vs Predicted plot saved at 'plots/actual_vs_predicted.png'.\n")

    # ----------------------------------------------------
    # Cell 7 - SHAP Explainability
    # ----------------------------------------------------
    print("=== Step 7: SHAP Explainability ===")
    print("Calculating SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    print("Saving SHAP summary beeswarm plot...")
    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig('plots/shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("SHAP summary plot saved at 'plots/shap_summary.png'.")

    print("Saving SHAP feature importance bar plot...")
    plt.figure()
    shap.summary_plot(shap_values, X_test, plot_type='bar', show=False)
    plt.tight_layout()
    plt.savefig('plots/shap_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("SHAP importance plot saved at 'plots/shap_importance.png'.\n")
    
    print("=== Model Training & Explainability Pipeline Completed successfully! ===")

if __name__ == '__main__':
    main()
