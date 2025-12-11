"""
Gradio Application - Youth Unemployment Forecasting
====================================================

This is the main entry point for the HuggingFace Spaces deployment.
It provides a user-friendly web interface for predicting future youth
unemployment rates in Turkey (ages 15-24).

Features:
- Year dropdown (2026-2030+)
- Month dropdown (January-December)
- Predicted unemployment rate with confidence interval
- Model information display

Usage:
    python app.py

The app will be available at http://localhost:7860

Author: Student Project
Course: Machine Learning Final Project
"""

import os
import json
import numpy as np
import pandas as pd
import gradio as gr
import joblib


# =========================================================================
# Global Configuration
# =========================================================================

# Try to load the trained model and configuration
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "best_model.joblib")
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "models", "model_config.json")

# Initialize global variables
model = None
config = None


def load_model_and_config():
    """
    Load the trained model and configuration file.
    
    Returns:
        Tuple of (model, config) or (None, None) if loading fails
    """
    global model, config
    
    try:
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
            print(f"✓ Loaded model from: {MODEL_PATH}")
        else:
            print(f"⚠ Model file not found: {MODEL_PATH}")
            print("  Please run train.py first to train the model.")
            return None, None
        
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, 'r') as f:
                config = json.load(f)
            print(f"✓ Loaded configuration from: {CONFIG_PATH}")
        else:
            # Default configuration if file not found
            config = {
                'model_name': 'Unknown',
                'feature_columns': ['year', 'month', 'quarter', 'time_index', 'month_sin', 'month_cos'],
                'base_year': 2023,
                'base_month': 1,
                'base_time_index': 0,
                'mae': 0.5,
                'training_data_range': '2023-01 to 2025-10'
            }
            print("⚠ Using default configuration")
        
        return model, config
    
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None


# Load model on startup
model, config = load_model_and_config()


# =========================================================================
# Prediction Functions
# =========================================================================

# Month name mappings
MONTH_NAMES = {
    'January': 1, 'February': 2, 'March': 3, 'April': 4,
    'May': 5, 'June': 6, 'July': 7, 'August': 8,
    'September': 9, 'October': 10, 'November': 11, 'December': 12
}

MONTH_LIST = list(MONTH_NAMES.keys())


def create_features_for_date(year: int, month: int) -> pd.DataFrame:
    """
    Create feature vector for a given year and month.
    
    Args:
        year: Target year (e.g., 2026)
        month: Target month (1-12)
        
    Returns:
        DataFrame with feature columns ready for prediction
    """
    # Calculate time_index based on base date
    base_year = config.get('base_year', 2023)
    base_month = config.get('base_month', 1)
    base_time_index = config.get('base_time_index', 0)
    
    # Calculate months difference from base date
    months_diff = (year - base_year) * 12 + (month - base_month)
    time_index = base_time_index + months_diff
    
    # Create feature dictionary
    features = {
        'year': year,
        'month': month,
        'quarter': (month - 1) // 3 + 1,
        'time_index': time_index,
        'month_sin': np.sin(2 * np.pi * month / 12),
        'month_cos': np.cos(2 * np.pi * month / 12)
    }
    
    # Return as DataFrame with correct column order
    feature_columns = config.get('feature_columns', list(features.keys()))
    return pd.DataFrame([features])[feature_columns]


def predict_unemployment(year: str, month: str) -> str:
    """
    Predict youth unemployment rate for a given year and month.
    
    This is the main prediction function called by the Gradio interface.
    
    Args:
        year: Year as string (e.g., "2026")
        month: Month name (e.g., "January")
        
    Returns:
        Formatted prediction result with confidence interval
    """
    global model, config
    
    # Check if model is loaded
    if model is None:
        return """❌ **Model not loaded!**

Please run the training script first:
```
python train.py
```

Then restart this application."""
    
    try:
        # Parse inputs
        year_int = int(year)
        month_int = MONTH_NAMES.get(month, 1)
        
        # Create features
        X = create_features_for_date(year_int, month_int)
        
        # Make prediction
        prediction = model.predict(X)[0]
        
        # Get MAE for confidence interval
        mae = config.get('mae', 0.5)
        
        # Calculate confidence interval (±MAE)
        lower_bound = max(0, prediction - mae)
        upper_bound = min(100, prediction + mae)
        
        # Format the result
        result = f"""## 📊 Prediction Result

**Target Date:** {month} {year}

### Youth Unemployment Rate (Ages 15-24)

# **{prediction:.1f}%**

📉 **Confidence Interval:** {lower_bound:.1f}% - {upper_bound:.1f}%
_(Based on ±MAE of {mae:.2f}%)_

---

**Model:** {config.get('model_name', 'Unknown')}
**Training Data:** {config.get('training_data_range', 'Unknown')}
"""
        
        return result
    
    except Exception as e:
        return f"""❌ **Prediction Error**

An error occurred while making the prediction:
```
{str(e)}
```

Please check your inputs and try again."""


def get_model_info() -> str:
    """
    Get information about the trained model.
    
    Returns:
        Formatted model information string
    """
    if config is None:
        return "Model configuration not available."
    
    info = f"""### Model Information

| Property | Value |
|----------|-------|
| Model Type | {config.get('model_name', 'Unknown')} |
| Training Data | {config.get('training_data_range', 'Unknown')} |
| Training Samples | {config.get('training_samples', 'Unknown')} |
| Test Samples | {config.get('test_samples', 'Unknown')} |

### Performance Metrics (Test Set)

| Metric | Value |
|--------|-------|
| MAE | {config.get('mae', 'N/A')} |
| RMSE | {config.get('rmse', 'N/A')} |
| R² | {config.get('r2', 'N/A')} |
"""
    return info


# =========================================================================
# Gradio Interface
# =========================================================================

def create_interface() -> gr.Blocks:
    """
    Create the Gradio web interface.
    
    The interface includes:
    - Title and description
    - Year dropdown (2026-2035)
    - Month dropdown (January-December)
    - Predict button
    - Prediction output
    - Model information
    
    Returns:
        Gradio Blocks interface
    """
    
    # Custom CSS for better styling
    custom_css = """
    .main-title {
        text-align: center;
        color: #2c3e50;
        margin-bottom: 10px;
    }
    .subtitle {
        text-align: center;
        color: #7f8c8d;
        font-size: 16px;
        margin-bottom: 20px;
    }
    .prediction-output {
        font-size: 18px;
    }
    """
    
    with gr.Blocks(
        title="Youth Unemployment Forecasting",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="gray",
        ),
        css=custom_css
    ) as demo:
        
        # Header
        gr.Markdown("""
# 🇹🇷 Youth Unemployment Forecasting

### Predicting Future Youth Unemployment Rates in Turkey (Ages 15-24)

This application uses machine learning to predict youth unemployment rates based on 
**TÜİK (Turkish Statistical Institute) 2023-2025 monthly data**.

Enter a future date below to get a prediction!

---
        """)
        
        # Input section
        with gr.Row():
            with gr.Column(scale=1):
                year_dropdown = gr.Dropdown(
                    choices=[str(y) for y in range(2026, 2036)],
                    value="2026",
                    label="📅 Select Year",
                    info="Choose a future year for prediction"
                )
            
            with gr.Column(scale=1):
                month_dropdown = gr.Dropdown(
                    choices=MONTH_LIST,
                    value="January",
                    label="📅 Select Month",
                    info="Choose the month"
                )
        
        # Predict button
        predict_btn = gr.Button(
            "🔮 Predict Unemployment Rate",
            variant="primary",
            size="lg"
        )
        
        # Output section
        prediction_output = gr.Markdown(
            label="Prediction Result",
            elem_classes=["prediction-output"]
        )
        
        # Model info accordion
        with gr.Accordion("📈 Model Information", open=False):
            model_info_output = gr.Markdown(get_model_info())
        
        # Footer
        gr.Markdown("""
---
### About This Project

This project was developed as a **Machine Learning Final Project** to demonstrate:
- Supervised learning regression models
- Time series feature engineering
- Model evaluation and selection
- Web deployment with Gradio on HuggingFace Spaces

**Data Source:** TÜİK (Turkish Statistical Institute) - Seasonally Adjusted Labour Force Indicators

**Models Used:** Linear Regression, Random Forest, Gradient Boosting

---
*Developed for educational purposes.*
        """)
        
        # Connect the button to the prediction function
        predict_btn.click(
            fn=predict_unemployment,
            inputs=[year_dropdown, month_dropdown],
            outputs=prediction_output
        )
        
        # Also trigger prediction on Enter key in dropdowns
        year_dropdown.change(
            fn=predict_unemployment,
            inputs=[year_dropdown, month_dropdown],
            outputs=prediction_output
        )
        
        month_dropdown.change(
            fn=predict_unemployment,
            inputs=[year_dropdown, month_dropdown],
            outputs=prediction_output
        )
    
    return demo


# =========================================================================
# Main Entry Point
# =========================================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  YOUTH UNEMPLOYMENT FORECASTING - GRADIO APP")
    print("="*60 + "\n")
    
    # Create and launch the interface
    demo = create_interface()
    
    print("Starting Gradio server...")
    print("Access the app at: http://localhost:7860")
    print("Press Ctrl+C to stop the server.\n")
    
    demo.launch(
        server_name="0.0.0.0",  # Allow external connections
        server_port=7860,
        share=False,  # Set to True for public URL
        show_error=True
    )
