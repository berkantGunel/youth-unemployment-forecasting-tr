"""
ARIMA Model Module
==================

This module implements ARIMA (AutoRegressive Integrated Moving Average)
for time series forecasting of youth unemployment rates.

Since the TÜİK data is already seasonally adjusted, we use ARIMA
instead of SARIMA (which would be used for data with seasonality).

ARIMA(p, d, q):
- p: Order of autoregressive (AR) terms
- d: Degree of differencing
- q: Order of moving average (MA) terms

Author: Student Project
Course: Machine Learning Final Project
"""

import numpy as np
import pandas as pd
import warnings
from typing import Dict, Tuple, Optional, Any
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, acf, pacf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


class ARIMAWrapper:
    """
    A wrapper class for ARIMA model that provides a scikit-learn-like interface.
    
    This allows ARIMA to be used alongside sklearn models with similar
    fit/predict methods.
    
    Attributes:
        order: Tuple (p, d, q) for ARIMA order
        model: Fitted ARIMA model
        fitted_values: Fitted values from training
        train_data: Training data for making predictions
    """
    
    def __init__(self, order: Tuple[int, int, int] = (2, 1, 2)):
        """
        Initialize the ARIMA wrapper.
        
        Args:
            order: Tuple (p, d, q) specifying ARIMA order
                   - p: AR order (autoregressive)
                   - d: Differencing order
                   - q: MA order (moving average)
        """
        self.order = order
        self.model = None
        self.fitted_model = None
        self.train_data = None
        self.last_train_index = None
        
    def fit(self, y: pd.Series) -> 'ARIMAWrapper':
        """
        Fit the ARIMA model on training data.
        
        Args:
            y: Time series data (pandas Series or numpy array)
            
        Returns:
            self
        """
        self.train_data = y.values if isinstance(y, pd.Series) else y
        self.last_train_index = len(self.train_data) - 1
        
        # Fit ARIMA model
        self.model = ARIMA(self.train_data, order=self.order)
        self.fitted_model = self.model.fit()
        
        return self
    
    def predict(self, steps: int = 1) -> np.ndarray:
        """
        Make predictions for future steps.
        
        Args:
            steps: Number of steps to forecast
            
        Returns:
            Array of predictions
        """
        if self.fitted_model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Forecast future values
        forecast = self.fitted_model.forecast(steps=steps)
        
        return forecast
    
    def predict_in_sample(self) -> np.ndarray:
        """
        Get in-sample predictions (fitted values).
        
        Returns:
            Array of fitted values
        """
        if self.fitted_model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        return self.fitted_model.fittedvalues
    
    def get_params(self, deep: bool = True) -> Dict:
        """
        Get model parameters (sklearn compatibility).
        
        Returns:
            Dictionary of parameters
        """
        return {'order': self.order}
    
    def set_params(self, **params) -> 'ARIMAWrapper':
        """
        Set model parameters (sklearn compatibility).
        
        Returns:
            self
        """
        if 'order' in params:
            self.order = params['order']
        return self


def check_stationarity(series: pd.Series, significance_level: float = 0.05) -> Dict[str, Any]:
    """
    Perform Augmented Dickey-Fuller test for stationarity.
    
    A stationary series has constant mean and variance over time,
    which is required for ARIMA modeling.
    
    Args:
        series: Time series data
        significance_level: Significance level for the test (default: 0.05)
        
    Returns:
        Dictionary with test results
    """
    result = adfuller(series.dropna())
    
    return {
        'test_statistic': result[0],
        'p_value': result[1],
        'used_lag': result[2],
        'n_observations': result[3],
        'critical_values': result[4],
        'is_stationary': result[1] < significance_level
    }


def find_optimal_order(
    series: pd.Series,
    max_p: int = 5,
    max_d: int = 2,
    max_q: int = 5
) -> Tuple[int, int, int]:
    """
    Find optimal ARIMA order using AIC criterion.
    
    Tries different combinations of (p, d, q) and returns the one
    with the lowest AIC (Akaike Information Criterion).
    
    Args:
        series: Time series data
        max_p: Maximum AR order to try
        max_d: Maximum differencing order to try
        max_q: Maximum MA order to try
        
    Returns:
        Tuple (p, d, q) of optimal order
    """
    best_aic = float('inf')
    best_order = (1, 1, 1)
    
    # Check stationarity to determine d
    stationarity = check_stationarity(series)
    d_start = 0 if stationarity['is_stationary'] else 1
    
    print(f"  Stationarity test: {'Stationary' if stationarity['is_stationary'] else 'Non-stationary'}")
    print(f"  Testing ARIMA orders (this may take a moment)...")
    
    for d in range(d_start, max_d + 1):
        for p in range(0, max_p + 1):
            for q in range(0, max_q + 1):
                if p == 0 and q == 0:
                    continue  # Skip (0, d, 0)
                    
                try:
                    model = ARIMA(series, order=(p, d, q))
                    fitted = model.fit()
                    aic = fitted.aic
                    
                    if aic < best_aic:
                        best_aic = aic
                        best_order = (p, d, q)
                        
                except Exception:
                    continue
    
    print(f"  Best order found: ARIMA{best_order} with AIC={best_aic:.2f}")
    
    return best_order


def train_arima_model(
    train_series: pd.Series,
    order: Optional[Tuple[int, int, int]] = None,
    auto_order: bool = True
) -> Tuple[ARIMAWrapper, Tuple[int, int, int]]:
    """
    Train an ARIMA model on the training data.
    
    Args:
        train_series: Training time series
        order: Specific order to use (if auto_order is False)
        auto_order: Whether to automatically find optimal order
        
    Returns:
        Tuple of (trained model, order used)
    """
    if auto_order and order is None:
        # Find optimal order
        order = find_optimal_order(train_series, max_p=3, max_d=2, max_q=3)
    elif order is None:
        order = (2, 1, 2)  # Default order
    
    # Create and fit model
    model = ARIMAWrapper(order=order)
    model.fit(train_series)
    
    return model, order


def evaluate_arima(
    model: ARIMAWrapper,
    train_series: pd.Series,
    test_series: pd.Series
) -> Dict[str, float]:
    """
    Evaluate ARIMA model performance.
    
    Args:
        model: Trained ARIMA model
        train_series: Training data
        test_series: Test data for evaluation
        
    Returns:
        Dictionary with evaluation metrics
    """
    # Make predictions for test period
    n_test = len(test_series)
    predictions = model.predict(steps=n_test)
    
    # Calculate metrics
    mae = mean_absolute_error(test_series, predictions)
    rmse = np.sqrt(mean_squared_error(test_series, predictions))
    r2 = r2_score(test_series, predictions)
    
    return {
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4),
        'predictions': predictions
    }


def save_arima_model(model: ARIMAWrapper, filepath: str) -> None:
    """
    Save ARIMA model to disk.
    
    Args:
        model: Trained ARIMA model
        filepath: Path to save the model
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"✓ Saved ARIMA model to: {filepath}")


def load_arima_model(filepath: str) -> ARIMAWrapper:
    """
    Load ARIMA model from disk.
    
    Args:
        filepath: Path to the saved model
        
    Returns:
        Loaded ARIMA model
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"ARIMA model file not found: {filepath}")
    
    model = joblib.load(filepath)
    print(f"✓ Loaded ARIMA model from: {filepath}")
    
    return model


if __name__ == "__main__":
    # Test the ARIMA module
    import matplotlib.pyplot as plt
    
    # Create sample data
    np.random.seed(42)
    n = 100
    trend = np.linspace(20, 15, n)
    noise = np.random.normal(0, 1, n)
    data = trend + noise
    
    series = pd.Series(data)
    
    # Split into train/test
    train = series[:80]
    test = series[80:]
    
    print("Testing ARIMA Module")
    print("=" * 50)
    
    # Check stationarity
    stationarity = check_stationarity(train)
    print(f"Stationarity: {stationarity['is_stationary']}")
    print(f"P-value: {stationarity['p_value']:.4f}")
    
    # Train ARIMA model
    model, order = train_arima_model(train, auto_order=True)
    print(f"Fitted ARIMA{order}")
    
    # Evaluate
    results = evaluate_arima(model, train, test)
    print(f"MAE: {results['MAE']:.4f}")
    print(f"RMSE: {results['RMSE']:.4f}")
    print(f"R²: {results['R2']:.4f}")
