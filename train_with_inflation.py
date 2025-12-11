"""
Training Script with Economic Indicators
=========================================

This script trains models with and without economic indicators (inflation)
to compare performance improvement.

Usage:
    python train_with_inflation.py
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.feature_engineering import create_date_features, get_feature_columns
from src.model_training import train_all_models, save_model
from src.evaluation import evaluate_all_models
from src.arima_model import train_arima_model, evaluate_arima


def main():
    print("\n" + "="*70)
    print("  TRAINING WITH ECONOMIC INDICATORS (INFLATION)")
    print("="*70 + "\n")
    
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    # Load merged data with CPI
    data_path = os.path.join(project_root, "data", "tuik_unemployment_with_cpi.csv")
    df = pd.read_csv(data_path)
    
    # Drop rows with NaN inflation (first 12 months)
    df_clean = df.dropna(subset=['inflation']).reset_index(drop=True)
    print(f"Data loaded: {len(df_clean)} records (after removing NaN inflation)")
    print(f"Date range: {df_clean['date'].iloc[0]} to {df_clean['date'].iloc[-1]}")
    
    # Create date features
    df_clean = create_date_features(df_clean)
    
    # Split data (80/20)
    split_idx = int(len(df_clean) * 0.8)
    train_df = df_clean.iloc[:split_idx]
    test_df = df_clean.iloc[split_idx:]
    
    print(f"\nTrain: {len(train_df)} samples ({train_df['date'].iloc[0]} to {train_df['date'].iloc[-1]})")
    print(f"Test: {len(test_df)} samples ({test_df['date'].iloc[0]} to {test_df['date'].iloc[-1]})")
    
    # =========================================================================
    # MODEL 1: Without inflation (baseline)
    # =========================================================================
    print("\n" + "-"*70)
    print("Training WITHOUT inflation...")
    print("-"*70)
    
    feature_cols_base = get_feature_columns(include_economic=False)
    X_train_base = train_df[feature_cols_base]
    X_test_base = test_df[feature_cols_base]
    y_train = train_df['unemployment_rate']
    y_test = test_df['unemployment_rate']
    
    models_base = train_all_models(X_train_base, y_train, use_scaler=True)
    results_base = evaluate_all_models(models_base, X_test_base, y_test)
    
    # =========================================================================
    # MODEL 2: With inflation
    # =========================================================================
    print("\n" + "-"*70)
    print("Training WITH inflation...")
    print("-"*70)
    
    feature_cols_econ = get_feature_columns(include_economic=True)
    X_train_econ = train_df[feature_cols_econ]
    X_test_econ = test_df[feature_cols_econ]
    
    models_econ = train_all_models(X_train_econ, y_train, use_scaler=True)
    results_econ = evaluate_all_models(models_econ, X_test_econ, y_test)
    
    # =========================================================================
    # ARIMA (doesn't use features, only time series)
    # =========================================================================
    print("\n" + "-"*70)
    print("Training ARIMA...")
    print("-"*70)
    
    train_series = train_df['unemployment_rate']
    test_series = test_df['unemployment_rate']
    arima_model, arima_order = train_arima_model(train_series, auto_order=True)
    arima_results = evaluate_arima(arima_model, train_series, test_series)
    arima_predictions = arima_results.pop('predictions')
    
    # =========================================================================
    # COMPARISON
    # =========================================================================
    print("\n" + "="*70)
    print("  RESULTS COMPARISON")
    print("="*70)
    
    print("\n📊 WITHOUT INFLATION:")
    print("-" * 50)
    for name, metrics in results_base.items():
        print(f"  {name:25s} | MAE: {metrics['MAE']:.4f} | R²: {metrics['R2']:.4f}")
    
    print("\n📊 WITH INFLATION:")
    print("-" * 50)
    for name, metrics in results_econ.items():
        print(f"  {name:25s} | MAE: {metrics['MAE']:.4f} | R²: {metrics['R2']:.4f}")
    
    print("\n📊 ARIMA:")
    print("-" * 50)
    print(f"  ARIMA{str(arima_order):15s}      | MAE: {arima_results['MAE']:.4f} | R²: {arima_results['R2']:.4f}")
    
    # =========================================================================
    # IMPROVEMENT ANALYSIS
    # =========================================================================
    print("\n" + "="*70)
    print("  IMPROVEMENT WITH INFLATION")
    print("="*70)
    
    print("\n| Model | MAE (Base) | MAE (Inflation) | Improvement |")
    print("|-------|------------|-----------------|-------------|")
    
    for name in results_base.keys():
        base_mae = results_base[name]['MAE']
        econ_mae = results_econ[name]['MAE']
        improvement = ((base_mae - econ_mae) / base_mae) * 100
        status = "✅" if improvement > 0 else "❌"
        print(f"| {name} | {base_mae:.4f} | {econ_mae:.4f} | {improvement:+.1f}% {status} |")
    
    # Find best model
    all_results = {}
    for name, metrics in results_econ.items():
        all_results[f"{name} (with inflation)"] = metrics
    all_results['ARIMA'] = arima_results
    
    best_model_name = min(all_results.keys(), key=lambda x: all_results[x]['MAE'])
    best_mae = all_results[best_model_name]['MAE']
    
    print(f"\n🏆 Best Model: {best_model_name} with MAE = {best_mae:.4f}")
    
    # Save results
    results_path = os.path.join(project_root, "models", "all_results.json")
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✓ Saved results to: {results_path}")
    
    # Save best model
    if 'inflation' in best_model_name.lower():
        model_key = best_model_name.replace(' (with inflation)', '')
        if model_key in models_econ:
            model_path = os.path.join(project_root, "models", "best_model.joblib")
            save_model(models_econ[model_key], model_path, best_model_name)
    
    # Save config
    config = {
        'model_name': best_model_name,
        'feature_columns': feature_cols_econ,
        'include_economic': True,
        'base_year': int(df_clean['year'].iloc[0]),
        'base_month': int(df_clean['month'].iloc[0]),
        'base_time_index': 0,
        'mae': all_results[best_model_name]['MAE'],
        'rmse': all_results[best_model_name]['RMSE'],
        'r2': all_results[best_model_name]['R2'],
        'training_data_range': f"{df_clean['date'].iloc[0]} to {df_clean['date'].iloc[-1]}",
        'training_samples': len(train_df),
        'test_samples': len(test_df)
    }
    
    config_path = os.path.join(project_root, "models", "model_config.json")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"✓ Saved config to: {config_path}")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()
