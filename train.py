"""
Training Script - Youth Unemployment Forecasting
=================================================

This script runs the complete machine learning pipeline:
1. Extract and preprocess data from TÜİK Excel file
2. Create features for model training
3. Train multiple regression models (including ARIMA)
4. Evaluate and compare model performance
5. Select and save the best model
6. Generate visualizations for the report

Usage:
    python train.py

The trained model will be saved to models/best_model.joblib
Visualizations will be saved to figures/

Author: Student Project
Course: Machine Learning Final Project
Grade Components: 30 points total
    - Live Demo Functionality: 10 points
    - Deployment Quality (UI, stability): 5 points
    - Report Quality & Depth: 10 points
    - Model Accuracy & Justification: 5 points
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import (
    convert_excel_to_csv,
    load_data,
    handle_missing_values,
    validate_data,
    get_data_summary
)
from src.feature_engineering import (
    create_date_features,
    prepare_train_test_split,
    get_feature_columns
)
from src.model_training import (
    train_all_models,
    select_best_model,
    save_model,
    get_model_info
)
from src.evaluation import (
    evaluate_all_models,
    create_results_table,
    generate_all_visualizations
)
from src.arima_model import (
    train_arima_model,
    evaluate_arima,
    save_arima_model,
    check_stationarity
)


def main():
    """
    Main training pipeline.
    
    Steps:
    1. Data Extraction: Convert TÜİK Excel file to clean CSV
    2. Data Preprocessing: Handle missing values and validate data
    3. Feature Engineering: Create date-based features
    4. Data Splitting: Time-based train/test split
    5. Model Training: Train Linear Regression, Random Forest, Gradient Boosting, ARIMA
    6. Model Evaluation: Calculate MAE, RMSE, R² for each model
    7. Model Selection: Choose best model based on MAE
    8. Save Model: Save best model for deployment
    9. Generate Visualizations: Create figures for the report
    """
    
    print("\n" + "="*70)
    print("  YOUTH UNEMPLOYMENT FORECASTING - TRAINING PIPELINE")
    print("  Using TÜİK 2005-2025 Data (Ages 15-24)")
    print("="*70 + "\n")
    
    # =========================================================================
    # STEP 1: Define file paths
    # =========================================================================
    print("Step 1: Setting up file paths...")
    
    project_root = os.path.dirname(os.path.abspath(__file__))
    excel_path = os.path.join(project_root, "seasonally adjusted main labour force indicators (15-24 age).xls")
    csv_path = os.path.join(project_root, "data", "tuik_youth_unemployment_2023_2025.csv")
    model_path = os.path.join(project_root, "models", "best_model.joblib")
    arima_model_path = os.path.join(project_root, "models", "arima_model.joblib")
    config_path = os.path.join(project_root, "models", "model_config.json")
    figures_dir = os.path.join(project_root, "figures")
    
    print(f"  Excel file: {excel_path}")
    print(f"  CSV output: {csv_path}")
    print(f"  Model output: {model_path}")
    print(f"  Figures output: {figures_dir}")
    
    # =========================================================================
    # STEP 2: Extract and preprocess data
    # =========================================================================
    print("\n" + "-"*70)
    print("Step 2: Extracting and preprocessing data...")
    print("-"*70)
    
    # Convert Excel to CSV
    df = convert_excel_to_csv(excel_path, csv_path)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Validate data
    if not validate_data(df):
        print("❌ Data validation failed. Please check the data and try again.")
        return
    
    # Print data summary
    summary = get_data_summary(df)
    print("\nData Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    
    # =========================================================================
    # STEP 3: Feature engineering
    # =========================================================================
    print("\n" + "-"*70)
    print("Step 3: Creating features from dates...")
    print("-"*70)
    
    df = create_date_features(df)
    print(f"Features created: {get_feature_columns()}")
    print(f"\nSample data with features:")
    print(df.head().to_string())
    
    # =========================================================================
    # STEP 4: Train/test split
    # =========================================================================
    print("\n" + "-"*70)
    print("Step 4: Splitting data into train/test sets...")
    print("-"*70)
    
    # Use 80% for training, 20% for testing (time-based split)
    X_train, X_test, y_train, y_test = prepare_train_test_split(
        df, test_size=0.2, target_column='unemployment_rate'
    )
    
    # Get test dates for visualization
    split_idx = int(len(df) * 0.8)
    train_series = df.iloc[:split_idx]['unemployment_rate']
    test_series = df.iloc[split_idx:]['unemployment_rate']
    test_dates = df.iloc[split_idx:]['date'].tolist()
    
    # =========================================================================
    # STEP 5: Train sklearn models
    # =========================================================================
    print("\n" + "-"*70)
    print("Step 5: Training regression models...")
    print("-"*70)
    
    trained_models = train_all_models(X_train, y_train, use_scaler=True)
    
    # =========================================================================
    # STEP 5b: Train ARIMA model
    # =========================================================================
    print("\n" + "-"*70)
    print("Step 5b: Training ARIMA model...")
    print("-"*70)
    print("Note: Data is seasonally adjusted by TÜİK, so using ARIMA (not SARIMA)")
    
    # Check stationarity
    stationarity = check_stationarity(train_series)
    print(f"\nStationarity Test (Augmented Dickey-Fuller):")
    print(f"  Test Statistic: {stationarity['test_statistic']:.4f}")
    print(f"  P-value: {stationarity['p_value']:.4f}")
    print(f"  Is Stationary: {stationarity['is_stationary']}")
    
    # Train ARIMA with automatic order selection
    arima_model, arima_order = train_arima_model(train_series, auto_order=True)
    print(f"\n✓ ARIMA{arima_order} model trained successfully")
    
    # =========================================================================
    # STEP 6: Evaluate all models
    # =========================================================================
    print("\n" + "-"*70)
    print("Step 6: Evaluating model performance...")
    print("-"*70)
    
    # Evaluate sklearn models
    evaluation_results = evaluate_all_models(trained_models, X_test, y_test)
    
    # Evaluate ARIMA model
    arima_results = evaluate_arima(arima_model, train_series, test_series)
    arima_predictions = arima_results.pop('predictions')  # Remove predictions from dict
    evaluation_results['ARIMA'] = arima_results
    
    print(f"\nARIMA{arima_order} Performance:")
    print(f"  MAE:  {arima_results['MAE']:.4f}")
    print(f"  RMSE: {arima_results['RMSE']:.4f}")
    print(f"  R²:   {arima_results['R2']:.4f}")
    
    # Create and display results table
    results_df = create_results_table(evaluation_results)
    print("\n" + "="*60)
    print("All Models Results Summary:")
    print("="*60)
    print(results_df.to_string(index=False))
    
    # =========================================================================
    # STEP 7: Select best model
    # =========================================================================
    print("\n" + "-"*70)
    print("Step 7: Selecting best model...")
    print("-"*70)
    
    # Find best model including ARIMA
    best_model_name = min(evaluation_results.keys(), key=lambda x: evaluation_results[x]['MAE'])
    
    print(f"\n{'='*50}")
    print("Best Model Selection")
    print(f"{'='*50}")
    print(f"Selection metric: MAE (Mean Absolute Error)")
    print(f"Selected model: {best_model_name}")
    print(f"Performance: {evaluation_results[best_model_name]}")
    print(f"{'='*50}\n")
    
    # =========================================================================
    # STEP 8: Save models and configuration
    # =========================================================================
    print("\n" + "-"*70)
    print("Step 8: Saving models and all results...")
    print("-"*70)
    
    # Save sklearn best model (if not ARIMA)
    if best_model_name != 'ARIMA':
        best_model = trained_models[best_model_name]
        save_model(best_model, model_path, best_model_name)
    else:
        # If ARIMA is best, still save the best sklearn model as backup
        sklearn_best = min(
            {k: v for k, v in evaluation_results.items() if k != 'ARIMA'}.keys(),
            key=lambda x: evaluation_results[x]['MAE']
        )
        save_model(trained_models[sklearn_best], model_path, sklearn_best)
    
    # Always save ARIMA model
    save_arima_model(arima_model, arima_model_path)
    
    # Save all evaluation results for the performance metrics page
    all_results_path = os.path.join(project_root, "models", "all_results.json")
    with open(all_results_path, 'w') as f:
        json.dump(evaluation_results, f, indent=2)
    print(f"✓ Saved all model results to: {all_results_path}")
    
    # Save model configuration for inference
    config = {
        'model_name': best_model_name,
        'feature_columns': get_feature_columns(),
        'base_year': int(df['year'].iloc[0]),
        'base_month': int(df['month'].iloc[0]),
        'base_time_index': 0,
        'mae': evaluation_results[best_model_name]['MAE'],
        'rmse': evaluation_results[best_model_name]['RMSE'],
        'r2': evaluation_results[best_model_name]['R2'],
        'training_data_range': f"{df['date'].iloc[0]} to {df['date'].iloc[-1]}",
        'training_samples': len(X_train),
        'test_samples': len(X_test),
        'arima_order': list(arima_order) if best_model_name == 'ARIMA' else None
    }
    
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"✓ Saved model configuration to: {config_path}")
    
    # =========================================================================
    # STEP 9: Generate visualizations
    # =========================================================================
    print("\n" + "-"*70)
    print("Step 9: Generating visualizations...")
    print("-"*70)
    
    # Add ARIMA predictions to trained_models for visualization
    # We create a dummy sklearn-like wrapper for visualization
    class ARIMAPredictor:
        def __init__(self, predictions):
            self.predictions = predictions
        def predict(self, X):
            return self.predictions[:len(X)]
    
    trained_models_with_arima = trained_models.copy()
    trained_models_with_arima['ARIMA'] = ARIMAPredictor(arima_predictions)
    
    figure_paths = generate_all_visualizations(
        df=df,
        trained_models=trained_models_with_arima,
        X_test=X_test,
        y_test=y_test,
        test_dates=test_dates,
        best_model_name=best_model_name,
        output_dir=figures_dir,
        show_plots=False  # Don't display plots, just save them
    )
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "="*70)
    print("  TRAINING COMPLETE!")
    print("="*70)
    print(f"""
Summary:
--------
  ✓ Data extracted: {len(df)} monthly records ({df['date'].iloc[0]} to {df['date'].iloc[-1]})
  ✓ Models trained: Linear Regression, Random Forest, Gradient Boosting, ARIMA{arima_order}
  ✓ Best model: {best_model_name}
    - MAE:  {evaluation_results[best_model_name]['MAE']:.4f}
    - RMSE: {evaluation_results[best_model_name]['RMSE']:.4f}
    - R²:   {evaluation_results[best_model_name]['R2']:.4f}
  ✓ Models saved to: {os.path.dirname(model_path)}/
  ✓ Figures saved to: {figures_dir}/

Model Comparison:
-----------------""")
    for name, metrics in evaluation_results.items():
        marker = "  ★" if name == best_model_name else "   "
        print(f"{marker} {name:20s} | MAE: {metrics['MAE']:.4f} | RMSE: {metrics['RMSE']:.4f} | R²: {metrics['R2']:.4f}")
    
    print(f"""
Next Steps:
-----------
  1. Run the Gradio app: python app.py
  2. Deploy to HuggingFace Spaces
  3. Complete the REPORT.md with results
""")
    print("="*70 + "\n")
    
    return evaluation_results, best_model_name


if __name__ == "__main__":
    main()
