"""
Feature Engineering Module
==========================

This module handles the creation of features from the date column for the
youth unemployment forecasting model. Features include:
- Time-based features (year, month, quarter)
- Cyclical encodings (sin/cos of month for seasonality)
- Trend features (time index)

Author: Student Project
Course: Machine Learning Final Project
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import Tuple, List, Optional


def create_date_features(df: pd.DataFrame, include_lags: bool = True) -> pd.DataFrame:
    """
    Create numerical features from the date column.
    
    Features created:
    - year: Numeric year (2023, 2024, 2025, ...)
    - month: Numeric month (1-12)
    - quarter: Quarter of the year (1-4)
    - time_index: Continuous index for trend (0, 1, 2, ...)
    - month_sin: Sine encoding of month (captures cyclical seasonality)
    - month_cos: Cosine encoding of month (captures cyclical seasonality)
    - lag_1, lag_2, lag_3: Previous 1, 2, 3 months unemployment (if include_lags=True)
    - rolling_mean_3: Rolling mean of last 3 months (if include_lags=True)
    - rolling_std_3: Rolling std of last 3 months (if include_lags=True)
    
    Args:
        df: DataFrame with 'date' column in YYYY-MM format
        include_lags: Whether to include lagged features (default: True)
        
    Returns:
        DataFrame with additional feature columns
    """
    df = df.copy()
    
    # Ensure date column exists
    if 'date' not in df.columns:
        raise ValueError("DataFrame must have a 'date' column")
    
    # Parse date if year/month not already present
    if 'year' not in df.columns:
        date_parsed = pd.to_datetime(df['date'], format='%Y-%m')
        df['year'] = date_parsed.dt.year
    
    if 'month' not in df.columns:
        date_parsed = pd.to_datetime(df['date'], format='%Y-%m')
        df['month'] = date_parsed.dt.month
    
    # Create quarter feature
    df['quarter'] = (df['month'] - 1) // 3 + 1
    
    # Create continuous time index (for trend modeling)
    # Starting from 0 for the first observation
    df = df.sort_values('date').reset_index(drop=True)
    df['time_index'] = range(len(df))
    
    # Create cyclical encodings for month (captures seasonal patterns)
    # Using sin/cos ensures that December (12) is close to January (1)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    # Add lagged features (critical for time series!)
    if include_lags and 'unemployment_rate' in df.columns:
        # Lag features: previous month values
        df['lag_1'] = df['unemployment_rate'].shift(1)
        df['lag_2'] = df['unemployment_rate'].shift(2)
        df['lag_3'] = df['unemployment_rate'].shift(3)
        
        # Rolling statistics
        df['rolling_mean_3'] = df['unemployment_rate'].shift(1).rolling(window=3, min_periods=1).mean()
        df['rolling_std_3'] = df['unemployment_rate'].shift(1).rolling(window=3, min_periods=1).std().fillna(0)
        
        # Difference feature (momentum)
        df['diff_1'] = df['unemployment_rate'].diff(1)
        
        # Fill NaN values created by lag/rolling with forward fill then backfill
        lag_cols = ['lag_1', 'lag_2', 'lag_3', 'rolling_mean_3', 'rolling_std_3', 'diff_1']
        for col in lag_cols:
            df[col] = df[col].fillna(method='bfill')
    
    return df


def create_features_for_prediction(
    year: int,
    month: int,
    base_time_index: int,
    base_year: int,
    base_month: int
) -> pd.DataFrame:
    """
    Create features for a future date prediction.
    
    This function calculates the appropriate time_index for a future date
    based on the training data's starting point.
    
    Args:
        year: Target year for prediction
        month: Target month for prediction (1-12)
        base_time_index: The time_index of the first training sample
        base_year: The year of the first training sample
        base_month: The month of the first training sample
        
    Returns:
        DataFrame with one row containing all features for the target date
    """
    # Calculate time_index as months since the base date
    months_diff = (year - base_year) * 12 + (month - base_month)
    time_index = base_time_index + months_diff
    
    # Create the feature row
    features = {
        'date': f"{year}-{month:02d}",
        'year': year,
        'month': month,
        'quarter': (month - 1) // 3 + 1,
        'time_index': time_index,
        'month_sin': np.sin(2 * np.pi * month / 12),
        'month_cos': np.cos(2 * np.pi * month / 12)
    }
    
    return pd.DataFrame([features])


def get_feature_columns(include_economic: bool = False, include_lags: bool = True) -> List[str]:
    """
    Get the list of feature columns used for model training.
    
    Args:
        include_economic: Whether to include economic indicators (inflation, etc.)
        include_lags: Whether to include lagged features (default: True for better R²)
    
    Returns:
        List of feature column names
    """
    base_features = ['year', 'month', 'quarter', 'time_index', 'month_sin', 'month_cos']
    
    if include_lags:
        base_features.extend(['lag_1', 'lag_2', 'lag_3', 'rolling_mean_3', 'rolling_std_3', 'diff_1'])
    
    if include_economic:
        base_features.extend(['inflation'])
    
    return base_features


def prepare_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.15,
    target_column: str = 'unemployment_rate'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into training and test sets.
    
    For time series data, we use a temporal split where the last
    'test_size' fraction of the data is used for testing. This
    preserves the temporal order and avoids data leakage.
    
    Args:
        df: DataFrame with features and target
        test_size: Fraction of data to use for testing (default: 0.15 for better training)
        target_column: Name of the target column
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    # Ensure data is sorted by date
    df = df.sort_values('date').reset_index(drop=True)
    
    # Calculate split point
    split_idx = int(len(df) * (1 - test_size))
    
    # Check if lag features exist in the dataframe
    has_lags = 'lag_1' in df.columns
    
    # Get feature columns (with or without lags based on what's available)
    feature_cols = get_feature_columns(include_lags=has_lags)
    
    # Filter to only include columns that exist in the dataframe
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    # Split the data
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]
    y_train = train_df[target_column]
    y_test = test_df[target_column]
    
    print(f"Training set size: {len(X_train)} samples")
    print(f"Test set size: {len(X_test)} samples")
    print(f"Training period: {train_df['date'].iloc[0]} to {train_df['date'].iloc[-1]}")
    print(f"Test period: {test_df['date'].iloc[0]} to {test_df['date'].iloc[-1]}")
    print(f"Features used: {feature_cols}")
    
    return X_train, X_test, y_train, y_test


class FeatureScaler:
    """
    A wrapper class for scaling features.
    
    This class provides a consistent interface for scaling features
    and can be saved/loaded with the model for inference.
    
    Attributes:
        scaler: The underlying scaler (StandardScaler or MinMaxScaler)
        feature_columns: List of feature columns to scale
        scaling_method: Name of the scaling method used
    """
    
    def __init__(self, method: str = 'standard'):
        """
        Initialize the feature scaler.
        
        Args:
            method: Scaling method ('standard' or 'minmax')
        """
        self.scaling_method = method
        self.feature_columns = get_feature_columns()
        
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")
    
    def fit(self, X: pd.DataFrame) -> 'FeatureScaler':
        """
        Fit the scaler on training data.
        
        Args:
            X: Training features DataFrame
            
        Returns:
            self
        """
        self.scaler.fit(X[self.feature_columns])
        return self
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform features using the fitted scaler.
        
        Args:
            X: Features DataFrame to transform
            
        Returns:
            Scaled features as numpy array
        """
        return self.scaler.transform(X[self.feature_columns])
    
    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Fit and transform in one step.
        
        Args:
            X: Training features DataFrame
            
        Returns:
            Scaled features as numpy array
        """
        self.fit(X)
        return self.transform(X)


if __name__ == "__main__":
    # Test the feature engineering functions
    import os
    
    # Create sample data
    sample_data = pd.DataFrame({
        'date': ['2023-01', '2023-02', '2023-03', '2023-04', '2023-05', '2023-06'],
        'unemployment_rate': [18.9, 19.0, 20.1, 18.6, 17.2, 17.5]
    })
    
    # Create features
    df_with_features = create_date_features(sample_data)
    print("Features created:")
    print(df_with_features.to_string())
    
    # Test prediction feature creation
    print("\nFeatures for future date (2026-06):")
    future_features = create_features_for_prediction(
        year=2026,
        month=6,
        base_time_index=0,
        base_year=2023,
        base_month=1
    )
    print(future_features.to_string())
    
    # Test train/test split
    print("\nTrain/Test Split:")
    X_train, X_test, y_train, y_test = prepare_train_test_split(df_with_features, test_size=0.3)
