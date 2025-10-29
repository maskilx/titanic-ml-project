# Titanic Survival Prediction

A machine learning project to predict passenger survival on the Titanic using advanced feature engineering and Random Forest classification.

## Project Overview

This project uses the famous Titanic dataset to predict passenger survival. The model achieves high accuracy through custom feature engineering and hyperparameter tuning.

## Files

- `titanic.ipynb` - Main training notebook with full pipeline development
- `test_titanic.ipynb` - Testing notebook for making predictions
- `train.csv` - Training dataset
- `test.csv` - Test dataset
- `titanic_advanced_rf_model.pkl` - Trained Random Forest model
- `titanic_predictions.csv` - Predictions on test data

## Model Features

- **Custom Transformer**: `AdvancedTitanicEngineer` class for feature engineering
- **Feature Engineering**:
  - Title extraction from names
  - Cabin deck extraction
  - Family size calculation
  - Age imputation based on title
  - Cabin imputation based on surname
- **Algorithm**: Random Forest Classifier with GridSearchCV
- **Average Prediction Confidence**: ~79.5%

## Results

- Predicted deaths: 260 (62.2%)
- Predicted survivors: 158 (37.8%)
- High confidence predictions (>80%): 227 cases (54.3%)

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
joblib
```

## Usage

1. Open `titanic.ipynb` to see the model training process
2. Run `test_titanic.ipynb` to make predictions on new data
3. Submit `titanic_predictions.csv` to Kaggle for scoring

## Author

Created as part of machine learning practice with the Kaggle Titanic dataset.
