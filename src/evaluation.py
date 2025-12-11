"""
Model Evaluation Module
=======================

This module handles the evaluation of trained models using various metrics
and creates visualizations for model performance analysis.

Metrics computed:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score (Coefficient of Determination)

Visualizations:
- Real vs Predicted line chart
- Residual plot
- Monthly/Seasonal pattern chart

Author: Student Project
Course: Machine Learning Final Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import Dict, Tuple, Any, List
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model"
) -> Dict[str, float]:
    """
    Evaluate a trained model on the test set.
    
    Computes:
    - MAE: Mean Absolute Error (average absolute prediction error)
    - RMSE: Root Mean Squared Error (penalizes larger errors more)
    - R²: Coefficient of Determination (explains variance captured)
    
    Args:
        pipeline: Trained model pipeline
        X_test: Test features
        y_test: Test target values
        model_name: Name of the model (for logging)
        
    Returns:
        Dictionary with evaluation metrics
    """
    # Make predictions
    y_pred = pipeline.predict(X_test)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    metrics = {
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4)
    }
    
    return metrics


def evaluate_all_models(
    trained_models: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate all trained models and compare their performance.
    
    Args:
        trained_models: Dictionary of trained model pipelines
        X_test: Test features
        y_test: Test target values
        
    Returns:
        Dictionary mapping model names to their evaluation metrics
    """
    print(f"\n{'='*60}")
    print("Model Evaluation Results")
    print(f"{'='*60}")
    print(f"Test samples: {len(X_test)}")
    print(f"{'='*60}\n")
    
    results = {}
    
    for name, pipeline in trained_models.items():
        metrics = evaluate_model(pipeline, X_test, y_test, name)
        results[name] = metrics
        print(f"{name:25s} | MAE: {metrics['MAE']:6.4f} | RMSE: {metrics['RMSE']:6.4f} | R²: {metrics['R2']:7.4f}")
    
    print(f"\n{'='*60}\n")
    
    return results


def create_results_table(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Create a DataFrame summarizing model evaluation results.
    
    Args:
        results: Dictionary of evaluation metrics per model
        
    Returns:
        DataFrame with models as rows and metrics as columns
    """
    df = pd.DataFrame(results).T
    df.index.name = 'Model'
    df = df.reset_index()
    
    return df


def plot_real_vs_predicted(
    trained_models: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_dates: List[str],
    output_dir: str = 'figures',
    show_plot: bool = True
) -> str:
    """
    Create a Real vs Predicted line chart comparing model predictions.
    
    This visualization shows:
    - X-axis: Date
    - Y-axis: Unemployment Rate (%)
    - Lines: Actual values vs each model's predictions
    
    Args:
        trained_models: Dictionary of trained model pipelines
        X_test: Test features
        y_test: Test target values
        test_dates: List of date strings for the test period
        output_dir: Directory to save the figure
        show_plot: Whether to display the plot
        
    Returns:
        Path to the saved figure
    """
    # Set up the figure with a professional style
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot actual values
    ax.plot(test_dates, y_test.values, 'ko-', linewidth=2, markersize=8,
            label='Actual', zorder=10)
    
    # Plot predictions for each model
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6']
    markers = ['s', '^', 'D', 'v']
    
    for i, (name, pipeline) in enumerate(trained_models.items()):
        y_pred = pipeline.predict(X_test)
        ax.plot(test_dates, y_pred, f'{markers[i % len(markers)]}-',
                color=colors[i % len(colors)], linewidth=1.5, markersize=6,
                label=f'{name} Predicted', alpha=0.8)
    
    # Customize the plot
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Youth Unemployment Rate (%)', fontsize=12)
    ax.set_title('Real vs Predicted Youth Unemployment Rate (Ages 15-24)\nTest Period Comparison',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    
    # Tight layout to prevent label clipping
    plt.tight_layout()
    
    # Save the figure
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'real_vs_predicted.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"✓ Saved Real vs Predicted plot to: {filepath}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()
    
    return filepath


def plot_residuals(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_dates: List[str],
    model_name: str,
    output_dir: str = 'figures',
    show_plot: bool = True
) -> str:
    """
    Create a residual plot for a trained model.
    
    Residuals are the differences between actual and predicted values.
    A good model should have:
    - Residuals centered around zero
    - No clear patterns in residuals
    - Roughly constant variance
    
    Args:
        pipeline: Trained model pipeline
        X_test: Test features
        y_test: Test target values
        test_dates: List of date strings for the test period
        model_name: Name of the model
        output_dir: Directory to save the figure
        show_plot: Whether to display the plot
        
    Returns:
        Path to the saved figure
    """
    # Calculate residuals
    y_pred = pipeline.predict(X_test)
    residuals = y_test.values - y_pred
    
    # Set up the figure
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Residuals vs Date
    axes[0].bar(test_dates, residuals, color='#3498db', alpha=0.7, edgecolor='black')
    axes[0].axhline(y=0, color='red', linestyle='--', linewidth=2)
    axes[0].set_xlabel('Date', fontsize=11)
    axes[0].set_ylabel('Residual (Actual - Predicted)', fontsize=11)
    axes[0].set_title(f'Residuals Over Time\n{model_name}', fontsize=12, fontweight='bold')
    axes[0].tick_params(axis='x', rotation=45)
    
    # Plot 2: Residuals vs Predicted
    axes[1].scatter(y_pred, residuals, c='#3498db', alpha=0.7, edgecolors='black', s=80)
    axes[1].axhline(y=0, color='red', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Predicted Value (%)', fontsize=11)
    axes[1].set_ylabel('Residual (Actual - Predicted)', fontsize=11)
    axes[1].set_title(f'Residuals vs Predicted Values\n{model_name}', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    # Save the figure
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'residual_plot.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"✓ Saved Residual plot to: {filepath}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()
    
    return filepath


def plot_unemployment_trend(
    df: pd.DataFrame,
    output_dir: str = 'figures',
    show_plot: bool = True
) -> str:
    """
    Create a trend line plot of unemployment rates over time.
    
    Args:
        df: DataFrame with 'date' and 'unemployment_rate' columns
        output_dir: Directory to save the figure
        show_plot: Whether to display the plot
        
    Returns:
        Path to the saved figure
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Plot the trend line with markers
    ax.plot(df['date'], df['unemployment_rate'], 'o-',
            color='#2c3e50', linewidth=2, markersize=8,
            markerfacecolor='#3498db', markeredgecolor='white', markeredgewidth=2)
    
    # Fill area under the curve
    ax.fill_between(df['date'], df['unemployment_rate'], alpha=0.3, color='#3498db')
    
    # Add mean line
    mean_rate = df['unemployment_rate'].mean()
    ax.axhline(y=mean_rate, color='#e74c3c', linestyle='--', linewidth=2,
               label=f'Mean: {mean_rate:.1f}%')
    
    # Customize
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Youth Unemployment Rate (%)', fontsize=12)
    ax.set_title('TÜİK Youth Unemployment Rate (Ages 15-24)\n2023-2025 Monthly Data',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    
    # Rotate x-axis labels
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    
    # Save the figure
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'unemployment_trend.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"✓ Saved Unemployment Trend plot to: {filepath}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()
    
    return filepath


def plot_monthly_pattern(
    df: pd.DataFrame,
    output_dir: str = 'figures',
    show_plot: bool = True
) -> str:
    """
    Create a bar chart showing average unemployment by month.
    
    This visualization helps identify seasonal patterns in the data.
    
    Args:
        df: DataFrame with 'month' and 'unemployment_rate' columns
        output_dir: Directory to save the figure
        show_plot: Whether to display the plot
        
    Returns:
        Path to the saved figure
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Calculate monthly averages
    monthly_avg = df.groupby('month')['unemployment_rate'].mean()
    
    # Month names
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    # Create bar colors based on values
    colors = plt.cm.RdYlGn_r((monthly_avg - monthly_avg.min()) / (monthly_avg.max() - monthly_avg.min()))
    
    # Plot bars
    bars = ax.bar(month_names[:len(monthly_avg)], monthly_avg.values,
                  color=colors, edgecolor='black', linewidth=1.2)
    
    # Add value labels on bars
    for bar, val in zip(bars, monthly_avg.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Add mean line
    mean_rate = monthly_avg.mean()
    ax.axhline(y=mean_rate, color='#2c3e50', linestyle='--', linewidth=2,
               label=f'Mean: {mean_rate:.1f}%')
    
    # Customize
    ax.set_xlabel('Month', fontsize=12)
    ax.set_ylabel('Average Unemployment Rate (%)', fontsize=12)
    ax.set_title('Average Youth Unemployment Rate by Month\n(2023-2025)',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.set_ylim(0, monthly_avg.max() * 1.15)
    
    plt.tight_layout()
    
    # Save the figure
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'monthly_pattern.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"✓ Saved Monthly Pattern plot to: {filepath}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()
    
    return filepath


def generate_all_visualizations(
    df: pd.DataFrame,
    trained_models: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_dates: List[str],
    best_model_name: str,
    output_dir: str = 'figures',
    show_plots: bool = True
) -> Dict[str, str]:
    """
    Generate all visualizations for the report.
    
    Args:
        df: Full DataFrame with all data
        trained_models: Dictionary of trained model pipelines
        X_test: Test features
        y_test: Test target values
        test_dates: List of date strings for the test period
        best_model_name: Name of the best model
        output_dir: Directory to save the figures
        show_plots: Whether to display the plots
        
    Returns:
        Dictionary mapping visualization names to file paths
    """
    print(f"\n{'='*50}")
    print("Generating Visualizations")
    print(f"{'='*50}\n")
    
    figure_paths = {}
    
    # 1. Unemployment Trend
    figure_paths['trend'] = plot_unemployment_trend(df, output_dir, show_plots)
    
    # 2. Monthly Pattern
    figure_paths['monthly'] = plot_monthly_pattern(df, output_dir, show_plots)
    
    # 3. Real vs Predicted
    figure_paths['predictions'] = plot_real_vs_predicted(
        trained_models, X_test, y_test, test_dates, output_dir, show_plots
    )
    
    # 4. Residual Plot (for best model)
    figure_paths['residuals'] = plot_residuals(
        trained_models[best_model_name], X_test, y_test, test_dates,
        best_model_name, output_dir, show_plots
    )
    
    print(f"\n{'='*50}")
    print(f"All visualizations saved to: {output_dir}/")
    print(f"{'='*50}\n")
    
    return figure_paths


if __name__ == "__main__":
    # Test with sample data
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    
    # Create sample data
    dates = [f"2024-{m:02d}" for m in range(1, 11)]
    y_test = pd.Series([16.9, 16.0, 15.7, 14.6, 15.8, 18.2, 17.0, 15.8, 16.7, 16.4])
    X_test = pd.DataFrame({
        'year': [2024] * 10,
        'month': list(range(1, 11)),
        'quarter': [1, 1, 1, 2, 2, 2, 3, 3, 3, 4],
        'time_index': list(range(12, 22)),
        'month_sin': np.sin(2 * np.pi * np.array(range(1, 11)) / 12),
        'month_cos': np.cos(2 * np.pi * np.array(range(1, 11)) / 12)
    })
    
    # Create a dummy model
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LinearRegression())
    ])
    
    # Fit on some training data
    X_train = pd.DataFrame({
        'year': [2023] * 12,
        'month': list(range(1, 13)),
        'quarter': [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        'time_index': list(range(12)),
        'month_sin': np.sin(2 * np.pi * np.array(range(1, 13)) / 12),
        'month_cos': np.cos(2 * np.pi * np.array(range(1, 13)) / 12)
    })
    y_train = pd.Series([18.9, 19.0, 20.1, 18.6, 17.2, 17.5, 17.4, 16.4, 16.1, 16.3, 16.6, 15.6])
    pipeline.fit(X_train, y_train)
    
    # Evaluate the model
    metrics = evaluate_model(pipeline, X_test, y_test, "Test Model")
    print(f"Evaluation results: {metrics}")
