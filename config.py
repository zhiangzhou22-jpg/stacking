"""
Configuration file for data paths and model parameters.
Modify these paths to match your local data file locations.
"""

import os

# ============================================================
# Data Path Configuration
# ============================================================
# Modify these paths to point to your actual data files

# ARIMA time series prediction data
ARIMA_DIFFICULT_DATA = r"path/to/供给需求.xlsx"
ARIMA_EASY_DATA = r"path/to/中国市场.xlsx"

# LSTM prediction data
LSTM_DATA = r"path/to/男女xgboost.xlsx"

# PCA + KMeans + LSTM classification data
PCA_DATA = r"path/to/第一场比赛.xlsx"

# PCA factor analysis data
PCA_EASY_DATA = r"path/to/重要指标.xlsx"
PCA_EASY_OUTPUT = r"path/to/output/"

# BP Neural Network & Random Forest evaluation data
EVALUATION_DATA = r"path/to/美赛评价数据(2).xlsx"

# XGBoost prediction data
XGBOOST_DATA = r"path/to/美赛评价数据2.0.xlsx"

# ============================================================
# Model Parameters
# ============================================================

# ARIMA parameters
ARIMA_P_RANGE = range(0, 5)
ARIMA_D_RANGE = range(0, 2)
ARIMA_Q_RANGE = range(0, 5)
ARIMA_FIXED_ORDER = (1, 1, 1)
ARIMA_FORECAST_STEPS = 3

# LSTM parameters
LSTM_TIME_STEP = 5
LSTM_UNITS = 50
LSTM_EPOCHS = 50
LSTM_BATCH_SIZE = 32
LSTM_PREDICTION_YEAR = 2028

# Random Forest parameters
RF_PARAM_GRID = {
    'n_estimators': list(range(50, 400, 50)),
    'max_depth': list(range(10, 200, 10)),
    'min_samples_split': [5],
    'min_samples_leaf': [5],
    'max_features': ['sqrt', 'log2', None]
}

# BP Neural Network parameters
BP_HIDDEN_LAYERS = (100,)
BP_MAX_ITER = 1000
BP_EPOCHS = 100

# PCA parameters
PCA_COMPONENTS = 3
PCA_VARIANCE_THRESHOLD = 0.85

# Data split ratio
TEST_SIZE = 0.2
RANDOM_STATE = 42
