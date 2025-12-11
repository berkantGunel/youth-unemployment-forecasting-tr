"""
Training Script - Youth Unemployment Forecasting
=================================================

This script runs the complete machine learning pipeline:
1. Extract and preprocess data from TÜİK Excel file
2. Create features for model training
3. Train multiple regression models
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


def main():
    """
    Main training pipeline.
    
    Steps:
    1. Data Extraction: Convert TÜİK Excel file to clean CSV
    2. Data Preprocessing: Handle missing values and validate data
    3. Feature Engineering: Create date-based features
    4. Data Splitting: Time-based train/test split
    5. Model Training: Train Linear Regression, Random Forest, Gradient Boosting
    6. Model Evaluation: Calculate MAE, RMSE, R² for each model
    7. Model Selection: Choose best model based on MAE
    8. Save Model: Save best model for deployment
    9. Generate Visualizations: Create figures for the report
    """
    
    print("\n" + "="*70)
    print("  YOUTH UNEMPLOYMENT FORECASTING - TRAINING PIPELINE")
    print("  Using TÜİK 2023-2025 Data (Ages 15-24)")
    print("="*70 + "\n")
    
    # =========================================================================
    # STEP 1: Define file paths
    # =========================================================================
    print("Step 1: Setting up file paths...")
    
    project_root = os.path.dirname(os.path.abspath(__file__))
    excel_path = os.path.join(project_root, "seasonally adjusted main labour force indicators (15-24 age).xls")
    csv_path = os.path.join(project_root, "data", "tuik_youth_unemployment_2023_2025.csv")
    model_path = os.path.join(project_root, "models", "best_model.joblib")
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
    test_dates = df.iloc[split_idx:]['date'].tolist()
    
    # =========================================================================
    # STEP 5: Train models
    # =========================================================================
    print("\n" + "-"*70)
    print("Step 5: Training regression models...")
    print("-"*70)
    
    trained_models = train_all_models(X_train, y_train, use_scaler=True)
    
    # =========================================================================
    # STEP 6: Evaluate models
    # =========================================================================
    print("\n" + "-"*70)
    print("Step 6: Evaluating model performance...")
    print("-"*70)
    
    evaluation_results = evaluate_all_models(trained_models, X_test, y_test)
    
    # Create and display results table
    results_df = create_results_table(evaluation_results)
    print("\nResults Summary Table:")
    print(results_df.to_string(index=False))
    
    # =========================================================================
    # STEP 7: Select best model
    # =========================================================================
    print("\n" + "-"*70)
    print("Step 7: Selecting best model...")
    print("-"*70)
    
    best_model_name, best_model = select_best_model(
        trained_models, evaluation_results, metric='MAE'
    )
    
    # Get and display model info
    model_info = get_model_info(best_model, best_model_name)
    print("Best Model Information:")
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    
    # =========================================================================
    # STEP 8: Save best model and configuration
    # =========================================================================
    print("\n" + "-"*70)
    print("Step 8: Saving best model...")
    print("-"*70)
    
    save_model(best_model, model_path, best_model_name)
    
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
        'test_samples': len(X_test)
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
    
    figure_paths = generate_all_visualizations(
        df=df,
        trained_models=trained_models,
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
  ✓ Models trained: Linear Regression, Random Forest, Gradient Boosting
  ✓ Best model: {best_model_name}
    - MAE:  {evaluation_results[best_model_name]['MAE']:.4f}
    - RMSE: {evaluation_results[best_model_name]['RMSE']:.4f}
    - R²:   {evaluation_results[best_model_name]['R2']:.4f}
  ✓ Model saved to: {model_path}
  ✓ Figures saved to: {figures_dir}/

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
