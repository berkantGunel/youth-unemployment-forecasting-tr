"""
Model Training Module
=====================

This module handles the training of multiple regression models for
youth unemployment forecasting. It includes:
- Linear Regression (baseline)
- Random Forest Regressor
- Gradient Boosting Regressor

Author: Student Project
Course: Machine Learning Final Project
"""

import pandas as pd
import numpy as np
import joblib
import os
from typing import Dict, Tuple, Any, List

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def create_models() -> Dict[str, Any]:
    """
    Create a dictionary of regression models to train and compare.
    
    Each model is chosen for specific characteristics:
    - Linear Regression: Simple baseline, captures linear trends
    - Random Forest: Ensemble method, handles non-linearity, robust to outliers
    - Gradient Boosting: Sequential ensemble, often achieves best performance
    
    Returns:
        Dictionary mapping model names to model instances
    """
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(
            n_estimators=100,      # Number of trees in the forest
            max_depth=10,          # Maximum depth of each tree
            min_samples_split=2,   # Minimum samples to split a node
            min_samples_leaf=1,    # Minimum samples in a leaf
            random_state=42        # For reproducibility
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=100,      # Number of boosting stages
            max_depth=5,           # Maximum depth of each tree
            learning_rate=0.1,     # Shrinkage factor
            min_samples_split=2,   # Minimum samples to split a node
            min_samples_leaf=1,    # Minimum samples in a leaf
            random_state=42        # For reproducibility
        )
    }
    
    return models


def create_pipeline(model: Any, use_scaler: bool = True) -> Pipeline:
    """
    Create a scikit-learn pipeline with optional scaling.
    
    Using a pipeline ensures that:
    1. Features are scaled consistently during training and inference
    2. The entire preprocessing + model can be saved/loaded as one object
    3. No data leakage during cross-validation
    
    Args:
        model: The regression model to use
        use_scaler: Whether to include StandardScaler (default: True)
        
    Returns:
        Scikit-learn Pipeline object
    """
    if use_scaler:
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])
    else:
        pipeline = Pipeline([
            ('model', model)
        ])
    
    return pipeline


def train_model(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str = "Model"
) -> Pipeline:
    """
    Train a single model pipeline.
    
    Args:
        pipeline: The scikit-learn pipeline to train
        X_train: Training features
        y_train: Training target
        model_name: Name of the model (for logging)
        
    Returns:
        Trained pipeline
    """
    print(f"Training {model_name}...")
    pipeline.fit(X_train, y_train)
    print(f"  ✓ {model_name} trained successfully")
    
    return pipeline


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    use_scaler: bool = True
) -> Dict[str, Pipeline]:
    """
    Train all models and return them as a dictionary.
    
    Args:
        X_train: Training features
        y_train: Training target
        use_scaler: Whether to use feature scaling
        
    Returns:
        Dictionary mapping model names to trained pipelines
    """
    models = create_models()
    trained_models = {}
    
    print(f"\n{'='*50}")
    print("Training Models")
    print(f"{'='*50}")
    print(f"Training samples: {len(X_train)}")
    print(f"Features: {list(X_train.columns)}")
    print(f"Using scaler: {use_scaler}")
    print(f"{'='*50}\n")
    
    for name, model in models.items():
        pipeline = create_pipeline(model, use_scaler=use_scaler)
        trained_pipeline = train_model(pipeline, X_train, y_train, name)
        trained_models[name] = trained_pipeline
    
    print(f"\n{'='*50}")
    print(f"All {len(trained_models)} models trained successfully!")
    print(f"{'='*50}\n")
    
    return trained_models


def save_model(pipeline: Pipeline, filepath: str, model_name: str = "Model") -> None:
    """
    Save a trained model pipeline to disk.
    
    Uses joblib for efficient serialization of scikit-learn objects.
    
    Args:
        pipeline: Trained pipeline to save
        filepath: Path to save the model
        model_name: Name of the model (for logging)
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    joblib.dump(pipeline, filepath)
    print(f"✓ Saved {model_name} to: {filepath}")


def load_model(filepath: str) -> Pipeline:
    """
    Load a trained model pipeline from disk.
    
    Args:
        filepath: Path to the saved model
        
    Returns:
        Loaded pipeline
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")
    
    pipeline = joblib.load(filepath)
    print(f"✓ Loaded model from: {filepath}")
    
    return pipeline


def select_best_model(
    trained_models: Dict[str, Pipeline],
    evaluation_results: Dict[str, Dict[str, float]],
    metric: str = 'MAE'
) -> Tuple[str, Pipeline]:
    """
    Select the best model based on evaluation metrics.
    
    Selection criteria:
    - Primary: Lowest MAE (Mean Absolute Error)
    - For similar MAE, prefer lower RMSE
    - Consider R² as a secondary indicator
    
    Args:
        trained_models: Dictionary of trained model pipelines
        evaluation_results: Dictionary of evaluation metrics per model
        metric: Primary metric for selection ('MAE', 'RMSE', or 'R2')
        
    Returns:
        Tuple of (best_model_name, best_model_pipeline)
    """
    # For MAE and RMSE, lower is better; for R², higher is better
    if metric in ['MAE', 'RMSE']:
        best_model_name = min(
            evaluation_results.keys(),
            key=lambda x: evaluation_results[x][metric]
        )
    else:  # R2
        best_model_name = max(
            evaluation_results.keys(),
            key=lambda x: evaluation_results[x][metric]
        )
    
    best_model = trained_models[best_model_name]
    
    print(f"\n{'='*50}")
    print("Best Model Selection")
    print(f"{'='*50}")
    print(f"Selection metric: {metric}")
    print(f"Selected model: {best_model_name}")
    print(f"Performance: {evaluation_results[best_model_name]}")
    print(f"{'='*50}\n")
    
    return best_model_name, best_model


def get_model_info(pipeline: Pipeline, model_name: str) -> Dict[str, Any]:
    """
    Get information about a trained model.
    
    Args:
        pipeline: Trained pipeline
        model_name: Name of the model
        
    Returns:
        Dictionary with model information
    """
    model = pipeline.named_steps['model']
    
    info = {
        'name': model_name,
        'type': type(model).__name__,
        'has_scaler': 'scaler' in pipeline.named_steps
    }
    
    # Add model-specific information
    if hasattr(model, 'n_estimators'):
        info['n_estimators'] = model.n_estimators
    if hasattr(model, 'max_depth'):
        info['max_depth'] = model.max_depth
    if hasattr(model, 'learning_rate'):
        info['learning_rate'] = model.learning_rate
    if hasattr(model, 'coef_'):
        info['coefficients'] = model.coef_.tolist()
    if hasattr(model, 'intercept_'):
        info['intercept'] = float(model.intercept_)
    if hasattr(model, 'feature_importances_'):
        info['feature_importances'] = model.feature_importances_.tolist()
    
    return info


if __name__ == "__main__":
    # Test the model training functions
    import numpy as np
    
    # Create dummy data
    np.random.seed(42)
    X_train = pd.DataFrame({
        'year': [2023] * 20 + [2024] * 8,
        'month': list(range(1, 13)) + list(range(1, 13)) + list(range(1, 5)),
        'quarter': [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4] * 2 + [1, 1, 1, 2],
        'time_index': list(range(28)),
        'month_sin': np.sin(2 * np.pi * np.array(list(range(1, 13)) * 2 + list(range(1, 5))) / 12),
        'month_cos': np.cos(2 * np.pi * np.array(list(range(1, 13)) * 2 + list(range(1, 5))) / 12)
    })
    y_train = pd.Series([18.9, 19.0, 20.1, 18.6, 17.2, 17.5, 17.4, 16.4, 16.1, 16.3, 16.6, 15.6,
                         16.9, 16.0, 15.7, 14.6, 15.8, 18.2, 17.0, 15.8, 16.7, 16.4, 15.6, 15.8,
                         15.1, 15.3, 15.4, 15.8])
    
    # Train all models
    trained_models = train_all_models(X_train, y_train)
    
    # Print model info
    for name, pipeline in trained_models.items():
        info = get_model_info(pipeline, name)
        print(f"\n{name}: {info}")
