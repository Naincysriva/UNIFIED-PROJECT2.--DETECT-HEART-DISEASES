# UNIFIED-PROJECT2.--DETECT-HEART-DISEASES


# Heart Disease Prediction Project

## Objective

Predict the presence or absence of heart disease using patient health metrics by applying classification machine learning models.

## Dataset

- The dataset consists of patient records with features such as age, sex, blood pressure, cholesterol, exercise angina, and others.
- The target variable is `target` indicating presence (1) or absence (0) of heart disease.

## Features

- Numeric features: age, resting blood pressure, cholesterol, max heart rate, oldpeak.
- Binary features: sex, fasting blood sugar, exercise angina.
- Nominal features: chest pain type, resting ECG, ST slope.

## Approach

- Data preprocessing using pipelines for numeric, binary, and nominal features (imputation, scaling, encoding).
- Model training and evaluation using Logistic Regression and Random Forest classifiers.
- Cross-validation with Stratified K-Folds and multiple scoring metrics.
- Selecting best model based on ROC-AUC.
- Visualizations: confusion matrix heatmap and ROC curve.
- Model saving for future inference using joblib.

## Usage

1. Place the dataset CSV as `dataset.csv` in the root folder.
2. Run the script `heart_project.py` to:
   - Preprocess data
   - Train models with cross-validation
   - Evaluate best model on the test set
   - Save the best model to `models/best_heart_model.joblib`
   - Generate and save plots in the `plots/` folder.

## Requirements

Install required libraries using:

```
pip install -r requirements.txt
```

Sample `requirements.txt` should include:
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- joblib

## Future Work

- Hyperparameter tuning for models
- Experiment with other classifiers (XGBoost, LightGBM)
- Feature engineering and selection
- Deployment of model as API
