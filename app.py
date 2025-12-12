"""
Gradio Application - Youth Unemployment Forecasting
====================================================

Enhanced version with:
- Interactive Plotly charts
- "What If" Scenario Mode (Inflation impact)
- PDF/Excel Report Download
- Modern Dark Theme (TÜİK inspired)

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
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
from io import BytesIO
import tempfile

# PDF Report Generation
try:
    from fpdf import FPDF
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("Warning: fpdf2 not installed. PDF reports will not be available.")


# =========================================================================
# Global Configuration
# =========================================================================

PROJECT_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "best_model.joblib")
ARIMA_MODEL_PATH = os.path.join(PROJECT_DIR, "models", "arima_model.joblib")
CONFIG_PATH = os.path.join(PROJECT_DIR, "models", "model_config.json")
ALL_RESULTS_PATH = os.path.join(PROJECT_DIR, "models", "all_results.json")
DATA_PATH = os.path.join(PROJECT_DIR, "data", "tuik_youth_unemployment_2023_2025.csv")
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")

# Initialize global variables
models = {}
config = None
all_results = None
data = None


# =========================================================================
# Custom Ultra Dark Theme
# =========================================================================

TUIK_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    font=gr.themes.GoogleFont("Inter"),
).set(
    # Ultra dark background colors
    body_background_fill="#030712",
    body_background_fill_dark="#030712",
    background_fill_primary="#0a0f1a",
    background_fill_primary_dark="#0a0f1a",
    background_fill_secondary="#111827",
    background_fill_secondary_dark="#111827",
    
    # Text colors
    body_text_color="#e2e8f0",
    body_text_color_dark="#e2e8f0",
    body_text_color_subdued="#94a3b8",
    body_text_color_subdued_dark="#94a3b8",
    
    # Borders
    border_color_primary="#1e293b",
    border_color_primary_dark="#1e293b",
    border_color_accent="#3b82f6",
    border_color_accent_dark="#3b82f6",
    
    # Buttons
    button_primary_background_fill="#3b82f6",
    button_primary_background_fill_dark="#3b82f6",
    button_primary_background_fill_hover="#2563eb",
    button_primary_background_fill_hover_dark="#2563eb",
    button_primary_text_color="white",
    button_primary_text_color_dark="white",
    
    button_secondary_background_fill="#1e293b",
    button_secondary_background_fill_dark="#1e293b",
    button_secondary_text_color="white",
    button_secondary_text_color_dark="white",
    
    # Inputs
    input_background_fill="#0a0f1a",
    input_background_fill_dark="#0a0f1a",
    input_border_color="#1e293b",
    input_border_color_dark="#1e293b",
    
    # Blocks
    block_background_fill="#0a0f1a",
    block_background_fill_dark="#0a0f1a",
    block_border_color="#1e293b",
    block_border_color_dark="#1e293b",
    block_title_text_color="#f1f5f9",
    block_title_text_color_dark="#f1f5f9",
    block_label_text_color="#cbd5e1",
    block_label_text_color_dark="#cbd5e1",
    
    # Shadows and radius
    shadow_drop="0 4px 6px -1px rgba(0, 0, 0, 0.5)",
    shadow_drop_lg="0 10px 15px -3px rgba(0, 0, 0, 0.5)",
    block_shadow="0 4px 6px -1px rgba(0, 0, 0, 0.4)",
    block_shadow_dark="0 4px 6px -1px rgba(0, 0, 0, 0.4)",
    
    # Tabs
    block_label_background_fill="#111827",
    block_label_background_fill_dark="#111827",
)

# Plotly ultra dark theme template
PLOTLY_TEMPLATE = {
    'layout': {
        'paper_bgcolor': '#0a0f1a',
        'plot_bgcolor': '#030712',
        'font': {'color': '#e2e8f0', 'family': 'Inter, sans-serif'},
        'xaxis': {
            'gridcolor': '#1e293b',
            'linecolor': '#1e293b',
            'tickfont': {'color': '#94a3b8'},
            'title': {'font': {'color': '#cbd5e1'}}
        },
        'yaxis': {
            'gridcolor': '#1e293b',
            'linecolor': '#1e293b',
            'tickfont': {'color': '#94a3b8'},
            'title': {'font': {'color': '#cbd5e1'}}
        },
        'legend': {
            'bgcolor': 'rgba(10, 15, 26, 0.9)',
            'font': {'color': '#e2e8f0'}
        },
        'hoverlabel': {
            'bgcolor': '#111827',
            'font': {'color': '#e2e8f0', 'size': 12},
            'bordercolor': '#3b82f6'
        }
    }
}

# Color palette for charts
COLORS = {
    'primary': '#3b82f6',      # Blue
    'secondary': '#10b981',    # Green
    'accent': '#f59e0b',       # Amber
    'danger': '#ef4444',       # Red
    'purple': '#8b5cf6',       # Purple
    'teal': '#14b8a6',         # Teal
    'gradient_start': '#3b82f6',
    'gradient_end': '#8b5cf6',
}


def load_all_models():
    """Load all trained models and configuration files."""
    global models, config, all_results, data
    
    try:
        # Load sklearn models
        if os.path.exists(MODEL_PATH):
            sklearn_model = joblib.load(MODEL_PATH)
            print(f"✓ Loaded sklearn model from: {MODEL_PATH}")
            models['sklearn'] = sklearn_model
        
        # Load ARIMA model
        if os.path.exists(ARIMA_MODEL_PATH):
            arima_model = joblib.load(ARIMA_MODEL_PATH)
            models['ARIMA'] = arima_model
            print(f"✓ Loaded ARIMA model from: {ARIMA_MODEL_PATH}")
        
        # Load configuration
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, 'r') as f:
                config = json.load(f)
            print(f"✓ Loaded configuration from: {CONFIG_PATH}")
        else:
            config = {
                'model_name': 'Unknown',
                'feature_columns': ['year', 'month', 'quarter', 'time_index', 'month_sin', 'month_cos'],
                'base_year': 2005,
                'base_month': 1,
                'base_time_index': 0,
                'mae': 0.5,
                'training_data_range': '2005-01 to 2025-10'
            }
        
        # Load all results
        if os.path.exists(ALL_RESULTS_PATH):
            with open(ALL_RESULTS_PATH, 'r') as f:
                all_results = json.load(f)
            print(f"✓ Loaded all results from: {ALL_RESULTS_PATH}")
        
        # Load the data
        if os.path.exists(DATA_PATH):
            data = pd.read_csv(DATA_PATH)
            print(f"✓ Loaded data from: {DATA_PATH}")
        
        return True
    
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return False


# Load models on startup
load_all_models()


# =========================================================================
# Helper Functions
# =========================================================================

MONTH_NAMES = {
    'January': 1, 'February': 2, 'March': 3, 'April': 4,
    'May': 5, 'June': 6, 'July': 7, 'August': 8,
    'September': 9, 'October': 10, 'November': 11, 'December': 12
}

MONTH_NAMES_TR = {
    'Ocak': 1, 'Şubat': 2, 'Mart': 3, 'Nisan': 4,
    'Mayıs': 5, 'Haziran': 6, 'Temmuz': 7, 'Ağustos': 8,
    'Eylül': 9, 'Ekim': 10, 'Kasım': 11, 'Aralık': 12
}

MONTH_LIST = list(MONTH_NAMES.keys())
MODEL_LIST = ['Random Forest', 'Linear Regression', 'Gradient Boosting', 'ARIMA']


def get_available_models():
    """Get list of available models from all_results."""
    if all_results:
        return list(all_results.keys())
    return MODEL_LIST


def create_features_for_date(year: int, month: int, inflation_rate: float = None) -> pd.DataFrame:
    """Create feature vector for a given year and month, using iterative forecasting for lag features."""
    base_year = config.get('base_year', 2005)
    base_month = config.get('base_month', 1)
    base_time_index = config.get('base_time_index', 0)
    
    months_diff = (year - base_year) * 12 + (month - base_month)
    time_index = base_time_index + months_diff
    
    features = {
        'year': year,
        'month': month,
        'quarter': (month - 1) // 3 + 1,
        'time_index': time_index,
        'month_sin': np.sin(2 * np.pi * month / 12),
        'month_cos': np.cos(2 * np.pi * month / 12)
    }
    
    # Calculate lag features using iterative forecasting
    if data is not None and 'unemployment_rate' in data.columns:
        # Get the last date in our data
        last_data_year = data['year'].iloc[-1]
        last_data_month = data['month'].iloc[-1]
        
        # Calculate how many months ahead we're forecasting
        last_data_time = last_data_year * 12 + last_data_month
        target_time = year * 12 + month
        months_ahead = target_time - last_data_time
        
        if months_ahead <= 0:
            # We're predicting within the historical data range
            last_values = data['unemployment_rate'].tail(3).tolist()
        else:
            # We need to do iterative forecasting
            # Start with the last known values
            known_values = data['unemployment_rate'].tail(6).tolist()
            
            # Get the historical trend (average monthly change)
            recent_diffs = data['unemployment_rate'].diff().tail(12).dropna()
            avg_monthly_change = recent_diffs.mean()
            monthly_std = recent_diffs.std()
            
            # Iteratively predict each month up to the target
            predicted_values = known_values.copy()
            
            for i in range(months_ahead):
                # Calculate the month for this step (for seasonality)
                step_month = ((last_data_month + i) % 12) + 1
                
                # Apply trend with seasonal adjustment
                # Spring/Summer (Apr-Aug) tends to have lower unemployment
                # Fall/Winter (Sep-Mar) tends to have higher unemployment
                seasonal_factor = 0.0
                if step_month in [4, 5, 6, 7, 8]:  # Spring/Summer
                    seasonal_factor = -0.1
                elif step_month in [1, 2, 3, 11, 12]:  # Fall/Winter
                    seasonal_factor = 0.1
                
                # Next prediction based on recent trend + seasonality
                next_pred = predicted_values[-1] + avg_monthly_change + seasonal_factor
                
                # Add some regression to mean (prevent runaway predictions)
                historical_mean = data['unemployment_rate'].mean()
                next_pred = next_pred * 0.95 + historical_mean * 0.05
                
                # Keep within reasonable bounds
                next_pred = max(5, min(35, next_pred))
                
                predicted_values.append(next_pred)
            
            last_values = predicted_values[-3:]
        
        if len(last_values) >= 3:
            features['lag_1'] = last_values[-1]
            features['lag_2'] = last_values[-2]
            features['lag_3'] = last_values[-3]
            features['rolling_mean_3'] = np.mean(last_values)
            features['rolling_std_3'] = np.std(last_values) if len(set(last_values)) > 1 else 0.5
            features['diff_1'] = last_values[-1] - last_values[-2]
    
    # Add inflation if provided (for scenario mode)
    if inflation_rate is not None:
        features['inflation_rate'] = inflation_rate
    
    feature_columns = config.get('feature_columns', list(features.keys()))
    available_features = [f for f in feature_columns if f in features]
    return pd.DataFrame([features])[available_features]


# =========================================================================
# Interactive Plotly Charts
# =========================================================================

def create_interactive_trend_plot():
    """Create an interactive unemployment trend plot with Plotly."""
    if data is None:
        return None
    
    fig = go.Figure()
    
    # Main trend line
    fig.add_trace(go.Scatter(
        x=data['date'],
        y=data['unemployment_rate'],
        mode='lines+markers',
        name='İşsizlik Oranı',
        line=dict(color=COLORS['primary'], width=3),
        marker=dict(size=6, color=COLORS['primary']),
        hovertemplate='<b>%{x}</b><br>İşsizlik: %{y:.1f}%<extra></extra>'
    ))
    
    # Add fill under the curve
    fig.add_trace(go.Scatter(
        x=data['date'],
        y=data['unemployment_rate'],
        fill='tozeroy',
        mode='none',
        fillcolor='rgba(59, 130, 246, 0.2)',
        name='_nolegend_',
        showlegend=False,
        hoverinfo='skip'
    ))
    
    # Mean line
    mean_rate = data['unemployment_rate'].mean()
    fig.add_hline(
        y=mean_rate,
        line_dash="dash",
        line_color=COLORS['danger'],
        annotation_text=f"Ortalama: {mean_rate:.1f}%",
        annotation_position="top right",
        annotation_font_color=COLORS['danger']
    )
    
    fig.update_layout(
        title={
            'text': '📈 Genç İşsizlik Oranı Trendi (15-24 Yaş)',
            'font': {'size': 20, 'color': '#f1f5f9'}
        },
        xaxis_title='Tarih',
        yaxis_title='İşsizlik Oranı (%)',
        hovermode='x unified',
        **PLOTLY_TEMPLATE['layout']
    )
    
    # Enable zoom, pan
    fig.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.05)
    
    return fig


def create_interactive_yearly_boxplot():
    """Create an interactive yearly box plot with Plotly."""
    if data is None:
        return None
    
    fig = px.box(
        data,
        x='year',
        y='unemployment_rate',
        color='year',
        color_discrete_sequence=px.colors.sequential.Blues_r,
        labels={'unemployment_rate': 'İşsizlik Oranı (%)', 'year': 'Yıl'}
    )
    
    fig.update_traces(
        hovertemplate='<b>Yıl: %{x}</b><br>Oran: %{y:.1f}%<extra></extra>'
    )
    
    fig.update_layout(
        title={
            'text': '📊 Yıllara Göre İşsizlik Dağılımı',
            'font': {'size': 20, 'color': '#f1f5f9'}
        },
        showlegend=False,
        **PLOTLY_TEMPLATE['layout']
    )
    
    return fig


def create_interactive_monthly_pattern():
    """Create an interactive monthly pattern chart."""
    if data is None:
        return None
    
    monthly_avg = data.groupby('month')['unemployment_rate'].agg(['mean', 'std']).reset_index()
    monthly_avg.columns = ['month', 'mean', 'std']
    
    month_labels = ['Oca', 'Şub', 'Mar', 'Nis', 'May', 'Haz', 
                    'Tem', 'Ağu', 'Eyl', 'Eki', 'Kas', 'Ara']
    monthly_avg['month_name'] = monthly_avg['month'].apply(lambda x: month_labels[x-1])
    
    fig = go.Figure()
    
    # Bar chart
    fig.add_trace(go.Bar(
        x=monthly_avg['month_name'],
        y=monthly_avg['mean'],
        marker=dict(
            color=monthly_avg['mean'],
            colorscale='Blues',
            showscale=True,
            colorbar=dict(title='Oran (%)')
        ),
        error_y=dict(
            type='data',
            array=monthly_avg['std'],
            visible=True,
            color='#94a3b8'
        ),
        hovertemplate='<b>%{x}</b><br>Ortalama: %{y:.1f}%<br>±Std: %{error_y.array:.1f}%<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            'text': '📅 Aylık İşsizlik Paterni',
            'font': {'size': 20, 'color': '#f1f5f9'}
        },
        xaxis_title='Ay',
        yaxis_title='Ortalama İşsizlik Oranı (%)',
        **PLOTLY_TEMPLATE['layout']
    )
    
    return fig


def create_interactive_model_comparison():
    """Create an interactive model comparison chart."""
    if not all_results:
        return None
    
    models_list = list(all_results.keys())
    mae_values = [all_results[m].get('MAE', 0) for m in models_list]
    rmse_values = [all_results[m].get('RMSE', 0) for m in models_list]
    r2_values = [all_results[m].get('R2', 0) for m in models_list]
    
    best_model = config.get('model_name', '')
    colors = [COLORS['secondary'] if m == best_model else COLORS['primary'] for m in models_list]
    
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=['MAE (Düşük = İyi)', 'RMSE (Düşük = İyi)', 'R² (1\'e Yakın = İyi)'],
        horizontal_spacing=0.1
    )
    
    # MAE
    fig.add_trace(go.Bar(
        x=models_list, y=mae_values,
        marker_color=colors,
        text=[f'{v:.2f}' for v in mae_values],
        textposition='outside',
        textfont=dict(color='#e2e8f0'),
        hovertemplate='<b>%{x}</b><br>MAE: %{y:.4f}<extra></extra>',
        name='MAE'
    ), row=1, col=1)
    
    # RMSE
    fig.add_trace(go.Bar(
        x=models_list, y=rmse_values,
        marker_color=colors,
        text=[f'{v:.2f}' for v in rmse_values],
        textposition='outside',
        textfont=dict(color='#e2e8f0'),
        hovertemplate='<b>%{x}</b><br>RMSE: %{y:.4f}<extra></extra>',
        name='RMSE'
    ), row=1, col=2)
    
    # R2
    fig.add_trace(go.Bar(
        x=models_list, y=r2_values,
        marker_color=colors,
        text=[f'{v:.2f}' for v in r2_values],
        textposition='outside',
        textfont=dict(color='#e2e8f0'),
        hovertemplate='<b>%{x}</b><br>R²: %{y:.4f}<extra></extra>',
        name='R²'
    ), row=1, col=3)
    
    fig.update_layout(
        title={
            'text': '🏆 Model Performans Karşılaştırması',
            'font': {'size': 20, 'color': '#f1f5f9'}
        },
        showlegend=False,
        height=450,
        **PLOTLY_TEMPLATE['layout']
    )
    
    # Update subplot axes
    for i in range(1, 4):
        fig.update_xaxes(tickangle=45, row=1, col=i)
    
    return fig


def create_prediction_gauge(prediction, mae):
    """Create a gauge chart for the prediction result."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prediction,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "İşsizlik Tahmini (%)", 'font': {'size': 24, 'color': '#f1f5f9'}},
        delta={'reference': data['unemployment_rate'].iloc[-1] if data is not None else 15, 
               'increasing': {'color': COLORS['danger']},
               'decreasing': {'color': COLORS['secondary']}},
        number={'font': {'size': 48, 'color': '#f1f5f9'}, 'suffix': '%'},
        gauge={
            'axis': {'range': [0, 30], 'tickcolor': '#94a3b8'},
            'bar': {'color': COLORS['primary']},
            'bgcolor': '#334155',
            'bordercolor': '#475569',
            'steps': [
                {'range': [0, 10], 'color': 'rgba(16, 185, 129, 0.3)'},
                {'range': [10, 20], 'color': 'rgba(245, 158, 11, 0.3)'},
                {'range': [20, 30], 'color': 'rgba(239, 68, 68, 0.3)'}
            ],
            'threshold': {
                'line': {'color': COLORS['danger'], 'width': 4},
                'thickness': 0.75,
                'value': prediction + mae
            }
        }
    ))
    
    fig.update_layout(
        height=350,
        paper_bgcolor='#1e293b',
        font={'color': '#e2e8f0'}
    )
    
    return fig


# =========================================================================
# Prediction Functions
# =========================================================================

def predict_with_model(model_name: str, year: str, month: str):
    """Predict unemployment rate using the selected model."""
    if not models:
        return "❌ **Model yüklenmedi!** Lütfen önce `python train.py` komutunu çalıştırın.", None
    
    try:
        year_int = int(year)
        month_int = MONTH_NAMES.get(month, 1)
        
        # Get model metrics
        if all_results and model_name in all_results:
            metrics = all_results[model_name]
            mae = metrics.get('MAE', 0.5)
        else:
            mae = config.get('mae', 0.5)
        
        # Make prediction based on model type
        if model_name == 'ARIMA' and 'ARIMA' in models:
            arima_model = models['ARIMA']
            last_train_year = 2025
            last_train_month = 10
            steps = (year_int - last_train_year) * 12 + (month_int - last_train_month)
            
            if steps <= 0:
                steps = 1
            
            forecast = arima_model.predict(steps=steps)
            prediction = forecast[-1] if len(forecast) > 0 else forecast[0]
        else:
            X = create_features_for_date(year_int, month_int)
            prediction = models['sklearn'].predict(X)[0]
        
        # Calculate confidence interval
        lower_bound = max(0, prediction - mae)
        upper_bound = min(100, prediction + mae)
        
        result = f"""## 📊 Tahmin Sonucu

**Seçilen Model:** {model_name}  
**Hedef Tarih:** {month} {year}

---

### Genç İşsizlik Oranı (15-24 Yaş)

# **{prediction:.1f}%**

📉 **Güven Aralığı:** {lower_bound:.1f}% - {upper_bound:.1f}%  
_(±MAE: {mae:.2f}% bazında)_

---

### Model Performansı
| Metrik | Değer |
|--------|-------|
| MAE | {mae:.4f} |
| RMSE | {all_results.get(model_name, {}).get('RMSE', 'N/A')} |
| R² | {all_results.get(model_name, {}).get('R2', 'N/A')} |
"""
        
        # Create gauge chart
        gauge_fig = create_prediction_gauge(prediction, mae)
        
        return result, gauge_fig
    
    except Exception as e:
        return f"❌ **Tahmin Hatası:** {str(e)}", None


# =========================================================================
# Scenario Mode (What If Analysis)
# =========================================================================

def run_scenario_analysis(year: str, month: str, inflation_rate: float, gdp_change: float, dollar_rate: float):
    """Run what-if scenario analysis."""
    if not models:
        return "❌ Model yüklenmedi!", None
    
    try:
        year_int = int(year)
        month_int = MONTH_NAMES.get(month, 1)
        
        # Base prediction (without scenario factors)
        X_base = create_features_for_date(year_int, month_int)
        base_prediction = models['sklearn'].predict(X_base)[0]
        
        # Apply scenario adjustments (simplified economic model)
        # These are approximate relationships based on economic theory
        
        # Inflation impact: Higher inflation tends to increase unemployment slightly
        # Rule: For every 10% increase in inflation, unemployment increases by ~0.3%
        inflation_impact = (inflation_rate - 20) * 0.03  # Baseline: 20% inflation
        
        # GDP impact: Higher GDP growth reduces unemployment
        # Rule: For every 1% GDP growth, unemployment decreases by ~0.5%
        gdp_impact = gdp_change * -0.5
        
        # Dollar rate impact: Higher dollar can increase or decrease unemployment
        # For export-heavy sectors: positive, for import-dependent: negative
        # Rule: For every 5 TL increase in dollar, unemployment changes by ~0.2%
        dollar_impact = (dollar_rate - 35) * 0.04  # Baseline: 35 TL
        
        # Calculate scenario prediction
        scenario_prediction = base_prediction + inflation_impact + gdp_impact + dollar_impact
        scenario_prediction = max(5, min(35, scenario_prediction))  # Keep in reasonable range
        
        # Create comparison visualization
        fig = go.Figure()
        
        categories = ['Baz Tahmin', 'Senaryo Tahmini']
        values = [base_prediction, scenario_prediction]
        colors = [COLORS['primary'], COLORS['secondary'] if scenario_prediction < base_prediction else COLORS['danger']]
        
        fig.add_trace(go.Bar(
            x=categories,
            y=values,
            marker_color=colors,
            text=[f'{v:.1f}%' for v in values],
            textposition='outside',
            textfont=dict(size=18, color='#f1f5f9'),
            hovertemplate='<b>%{x}</b><br>İşsizlik: %{y:.2f}%<extra></extra>'
        ))
        
        # Add annotation for difference
        diff = scenario_prediction - base_prediction
        diff_text = f"+{diff:.2f}%" if diff > 0 else f"{diff:.2f}%"
        diff_color = COLORS['danger'] if diff > 0 else COLORS['secondary']
        
        fig.add_annotation(
            x=1, y=max(values) + 1.5,
            text=f"Fark: {diff_text}",
            showarrow=False,
            font=dict(size=16, color=diff_color, weight='bold')
        )
        
        fig.update_layout(
            title={
                'text': '🧪 Senaryo Analizi Sonucu',
                'font': {'size': 20, 'color': '#f1f5f9'}
            },
            yaxis_title='İşsizlik Oranı (%)',
            height=400,
            **PLOTLY_TEMPLATE['layout']
        )
        
        # Format result text
        result = f"""## 🧪 Senaryo Analizi Sonuçları

### Girilen Parametreler
| Parametre | Değer |
|-----------|-------|
| Hedef Tarih | {month} {year} |
| Enflasyon Oranı | %{inflation_rate:.1f} |
| GSYİH Değişimi | %{gdp_change:.1f} |
| Dolar Kuru | ₺{dollar_rate:.2f} |

---

### Tahmin Sonuçları

| Senaryo | İşsizlik Tahmini |
|---------|-----------------|
| **Baz Tahmin** (Mevcut model) | **{base_prediction:.1f}%** |
| **Senaryo Tahmini** (Parametrelerle) | **{scenario_prediction:.1f}%** |

---

### 📊 Etki Analizi

- **Enflasyon Etkisi:** {'+' if inflation_impact > 0 else ''}{inflation_impact:.2f}%
- **GSYİH Etkisi:** {'+' if gdp_impact > 0 else ''}{gdp_impact:.2f}%
- **Dolar Kuru Etkisi:** {'+' if dollar_impact > 0 else ''}{dollar_impact:.2f}%

**Toplam Fark:** {'+' if diff > 0 else ''}{diff:.2f}%

---

⚠️ *Not: Bu senaryo analizi basitleştirilmiş ekonomik ilişkilere dayanmaktadır. 
Gerçek ekonomik etkiler çok daha karmaşık olabilir.*
"""
        
        return result, fig
    
    except Exception as e:
        return f"❌ **Senaryo Hatası:** {str(e)}", None


# =========================================================================
# Report Generation
# =========================================================================

def generate_pdf_report(model_name: str, year: str, month: str):
    """Generate a PDF report with prediction results."""
    if not PDF_AVAILABLE:
        return None, "❌ PDF oluşturma için fpdf2 kütüphanesi gereklidir."
    
    try:
        year_int = int(year)
        month_int = MONTH_NAMES.get(month, 1)
        
        # Get prediction
        if all_results and model_name in all_results:
            mae = all_results[model_name].get('MAE', 0.5)
        else:
            mae = 0.5
        
        X = create_features_for_date(year_int, month_int)
        prediction = models['sklearn'].predict(X)[0]
        
        # Create PDF
        pdf = FPDF()
        pdf.add_page()
        
        # Title
        pdf.set_font('Helvetica', 'B', 24)
        pdf.cell(0, 20, 'Genc Issizlik Tahmin Raporu', new_x='LMARGIN', new_y='NEXT', align='C')
        
        pdf.set_font('Helvetica', '', 12)
        pdf.cell(0, 10, f'Olusturulma Tarihi: {datetime.now().strftime("%Y-%m-%d %H:%M")}', new_x='LMARGIN', new_y='NEXT', align='C')
        
        pdf.ln(10)
        
        # Prediction Section
        pdf.set_font('Helvetica', 'B', 16)
        pdf.cell(0, 10, 'Tahmin Sonuclari', new_x='LMARGIN', new_y='NEXT')
        
        pdf.set_font('Helvetica', '', 12)
        pdf.cell(0, 8, f'Model: {model_name}', new_x='LMARGIN', new_y='NEXT')
        pdf.cell(0, 8, f'Hedef Tarih: {month} {year}', new_x='LMARGIN', new_y='NEXT')
        pdf.cell(0, 8, f'Tahmini Issizlik Orani: %{prediction:.1f}', new_x='LMARGIN', new_y='NEXT')
        pdf.cell(0, 8, f'Guven Araligi: %{max(0, prediction-mae):.1f} - %{min(100, prediction+mae):.1f}', new_x='LMARGIN', new_y='NEXT')
        
        pdf.ln(10)
        
        # Model Performance
        pdf.set_font('Helvetica', 'B', 16)
        pdf.cell(0, 10, 'Model Performansi', new_x='LMARGIN', new_y='NEXT')
        
        pdf.set_font('Helvetica', '', 12)
        if all_results and model_name in all_results:
            metrics = all_results[model_name]
            pdf.cell(0, 8, f'MAE: {metrics.get("MAE", "N/A")}', new_x='LMARGIN', new_y='NEXT')
            pdf.cell(0, 8, f'RMSE: {metrics.get("RMSE", "N/A")}', new_x='LMARGIN', new_y='NEXT')
            pdf.cell(0, 8, f'R2: {metrics.get("R2", "N/A")}', new_x='LMARGIN', new_y='NEXT')
        
        pdf.ln(10)
        
        # Data Summary
        if data is not None:
            pdf.set_font('Helvetica', 'B', 16)
            pdf.cell(0, 10, 'Veri Ozeti', new_x='LMARGIN', new_y='NEXT')
            
            pdf.set_font('Helvetica', '', 12)
            pdf.cell(0, 8, f'Veri Araligi: {data["date"].iloc[0]} - {data["date"].iloc[-1]}', new_x='LMARGIN', new_y='NEXT')
            pdf.cell(0, 8, f'Toplam Kayit: {len(data)}', new_x='LMARGIN', new_y='NEXT')
            pdf.cell(0, 8, f'Ortalama Issizlik: %{data["unemployment_rate"].mean():.1f}', new_x='LMARGIN', new_y='NEXT')
            pdf.cell(0, 8, f'Min-Max: %{data["unemployment_rate"].min():.1f} - %{data["unemployment_rate"].max():.1f}', new_x='LMARGIN', new_y='NEXT')
        
        # Footer
        pdf.ln(20)
        pdf.set_font('Helvetica', 'I', 10)
        pdf.cell(0, 10, 'Bu rapor Youth Unemployment Forecasting uygulamasi tarafindan olusturulmustur.', align='C')
        
        # Save to temp file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
        pdf.output(temp_file.name)
        
        return temp_file.name, "✅ PDF raporu başarıyla oluşturuldu!"
    
    except Exception as e:
        return None, f"❌ PDF oluşturma hatası: {str(e)}"


def generate_excel_report(model_name: str, year: str, month: str):
    """Generate an Excel report with prediction results."""
    try:
        year_int = int(year)
        month_int = MONTH_NAMES.get(month, 1)
        
        # Get prediction
        if all_results and model_name in all_results:
            mae = all_results[model_name].get('MAE', 0.5)
            rmse = all_results[model_name].get('RMSE', 'N/A')
            r2 = all_results[model_name].get('R2', 'N/A')
        else:
            mae = 0.5
            rmse = 'N/A'
            r2 = 'N/A'
        
        X = create_features_for_date(year_int, month_int)
        prediction = models['sklearn'].predict(X)[0]
        
        # Create DataFrames for Excel sheets
        prediction_df = pd.DataFrame({
            'Parametre': ['Model', 'Hedef Tarih', 'Tahmini İşsizlik Oranı (%)', 
                          'Alt Güven Sınırı (%)', 'Üst Güven Sınırı (%)'],
            'Değer': [model_name, f'{month} {year}', f'{prediction:.2f}', 
                      f'{max(0, prediction-mae):.2f}', f'{min(100, prediction+mae):.2f}']
        })
        
        metrics_df = pd.DataFrame({
            'Metrik': ['MAE', 'RMSE', 'R²'],
            'Değer': [mae, rmse, r2]
        })
        
        # Historical data summary
        if data is not None:
            summary_df = pd.DataFrame({
                'İstatistik': ['Veri Başlangıcı', 'Veri Bitişi', 'Toplam Kayıt',
                               'Ortalama (%)', 'Standart Sapma (%)', 'Minimum (%)', 'Maksimum (%)'],
                'Değer': [data['date'].iloc[0], data['date'].iloc[-1], len(data),
                          f'{data["unemployment_rate"].mean():.2f}',
                          f'{data["unemployment_rate"].std():.2f}',
                          f'{data["unemployment_rate"].min():.2f}',
                          f'{data["unemployment_rate"].max():.2f}']
            })
        else:
            summary_df = pd.DataFrame()
        
        # Save to Excel
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.xlsx')
        
        with pd.ExcelWriter(temp_file.name, engine='openpyxl') as writer:
            prediction_df.to_excel(writer, sheet_name='Tahmin', index=False)
            metrics_df.to_excel(writer, sheet_name='Model Performansı', index=False)
            if not summary_df.empty:
                summary_df.to_excel(writer, sheet_name='Veri Özeti', index=False)
            if data is not None:
                data.to_excel(writer, sheet_name='Ham Veri', index=False)
        
        return temp_file.name, "✅ Excel raporu başarıyla oluşturuldu!"
    
    except Exception as e:
        return None, f"❌ Excel oluşturma hatası: {str(e)}"


# =========================================================================
# UI Helper Functions
# =========================================================================

def get_model_details(model_name: str) -> str:
    """Get detailed information about a specific model."""
    if not all_results or model_name not in all_results:
        return "Model bilgisi bulunamadı."
    
    metrics = all_results[model_name]
    best_model = config.get('model_name', '')
    is_best = model_name == best_model
    
    descriptions = {
        'Linear Regression': """**Linear Regression** (Doğrusal Regresyon), özellikler ile hedef değişken arasında 
doğrusal bir ilişki kuran temel bir modeldir. Hızlı ve yorumlanabilir olmasıyla öne çıkar, 
ancak karmaşık örüntüleri yakalayamayabilir.""",
        
        'Random Forest': """**Random Forest** (Rastgele Orman), birden fazla karar ağacının birleşiminden oluşan 
bir topluluk öğrenme yöntemidir. Aykırı değerlere dayanıklıdır ve doğrusal olmayan ilişkileri 
iyi yakalar. Ayrıca özellik önem sıralaması sunar.""",
        
        'Gradient Boosting': """**Gradient Boosting**, ağaçları sırayla oluşturur ve her yeni ağaç önceki hataları 
düzeltmeye çalışır. Genellikle en iyi tahmin performansını verir ancak aşırı öğrenmeye 
meyilli olabilir.""",
        
        'ARIMA': """**ARIMA** (AutoRegressive Integrated Moving Average), klasik bir zaman serisi tahmin 
yöntemidir. Otokorelasyon yapısını ve trend bileşenlerini modeller. Tek değişkenli 
zaman serileri için özellikle uygundur."""
    }
    
    desc = descriptions.get(model_name, "Açıklama mevcut değil.")
    
    details = f"""## 📋 {model_name} {"⭐ (En İyi Model)" if is_best else ""}

{desc}

---

### 📊 Performans Metrikleri

| Metrik | Değer | Açıklama |
|--------|-------|----------|
| **MAE** | {metrics.get('MAE', 'N/A')} | Ortalama mutlak hata (yüzde puan) |
| **RMSE** | {metrics.get('RMSE', 'N/A')} | Kök ortalama kare hatası |
| **R²** | {metrics.get('R2', 'N/A')} | Açıklanan varyans oranı |"""
    
    if is_best:
        details += f"""

---

### 🏆 Neden Bu Model Seçildi?

**{model_name}** tüm modeller arasında en düşük MAE ({metrics.get('MAE', 'N/A')}) değerine 
sahip olduğu için en iyi model olarak seçilmiştir. Düşük MAE, tahminlerin gerçek değerlere 
ortalama olarak daha yakın olduğu anlamına gelir."""
    
    return details


def get_performance_metrics_table() -> str:
    """Generate a markdown table with all model performance metrics."""
    if not all_results:
        return "Model sonuçları bulunamadı. Lütfen önce train.py'ı çalıştırın."
    
    best_model = config.get('model_name', '')
    
    table = """## 📊 Model Performans Karşılaştırması

| Model | MAE | RMSE | R² Score | Durum |
|-------|-----|------|----------|-------|
"""
    
    for model_name, metrics in all_results.items():
        status = "✅ **En İyi**" if model_name == best_model else ""
        mae = metrics.get('MAE', 'N/A')
        rmse = metrics.get('RMSE', 'N/A')
        r2 = metrics.get('R2', 'N/A')
        
        if model_name == best_model:
            table += f"| **{model_name}** | **{mae}** | **{rmse}** | **{r2}** | {status} |\n"
        else:
            table += f"| {model_name} | {mae} | {rmse} | {r2} | {status} |\n"
    
    table += f"""
---

📌 **Not:** En iyi model (**{best_model}**) en düşük MAE değerine göre seçilmiştir.
"""
    
    return table


def get_data_statistics() -> str:
    """Generate statistics about the training data."""
    if data is None:
        return "Veri yüklenmedi."
    
    stats = f"""## 📋 Veri Seti İstatistikleri

### Genel Bakış

| İstatistik | Değer |
|------------|-------|
| Toplam Kayıt | {len(data)} |
| Tarih Aralığı | {data['date'].iloc[0]} - {data['date'].iloc[-1]} |
| Kapsanan Yıl Sayısı | {data['year'].nunique()} yıl |

### İşsizlik Oranı İstatistikleri

| İstatistik | Değer |
|------------|-------|
| Ortalama | %{data['unemployment_rate'].mean():.2f} |
| Standart Sapma | %{data['unemployment_rate'].std():.2f} |
| Minimum | %{data['unemployment_rate'].min():.1f} |
| Maksimum | %{data['unemployment_rate'].max():.1f} |
| Medyan | %{data['unemployment_rate'].median():.1f} |
"""
    
    return stats


# =========================================================================
# Gradio Interface
# =========================================================================

def create_interface() -> gr.Blocks:
    """Create the Gradio web interface with all enhanced features."""
    
    # Professional CSS with glassmorphism, animations, and premium styling
    CUSTOM_CSS = """
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }
    
    /* Ultra Dark Theme */
    body, .gradio-container {
        background: #030712 !important;
    }
    
    .gradio-container {
        max-width: 1600px !important;
        margin: 0 auto !important;
        background: #030712 !important;
        min-height: 100vh;
    }
    
    /* Fixed Height Tab Content - Prevents layout shift */
    .tabitem {
        min-height: 900px !important;
    }
    
    .tab-content, .tabs > .tabitem {
        min-height: 900px !important;
    }
    
    /* Subtle Animated Background */
    .gradio-container::before {
        content: '';
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: 
            radial-gradient(ellipse at 20% 20%, rgba(59, 130, 246, 0.08) 0%, transparent 50%),
            radial-gradient(ellipse at 80% 80%, rgba(139, 92, 246, 0.05) 0%, transparent 50%),
            radial-gradient(ellipse at 50% 50%, rgba(16, 185, 129, 0.03) 0%, transparent 70%);
        pointer-events: none;
        z-index: 0;
    }
    
    /* Header Styles */
    .main-header {
        background: linear-gradient(135deg, rgba(30, 58, 138, 0.9) 0%, rgba(59, 130, 246, 0.8) 50%, rgba(139, 92, 246, 0.7) 100%) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 24px !important;
        padding: 40px !important;
        margin-bottom: 30px !important;
        box-shadow: 
            0 25px 50px -12px rgba(0, 0, 0, 0.5),
            0 0 50px rgba(59, 130, 246, 0.3),
            inset 0 1px 0 rgba(255, 255, 255, 0.1) !important;
        position: relative;
        overflow: hidden;
        animation: headerGlow 3s ease-in-out infinite alternate;
    }
    
    @keyframes headerGlow {
        0% { box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5), 0 0 50px rgba(59, 130, 246, 0.3); }
        100% { box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5), 0 0 80px rgba(139, 92, 246, 0.4); }
    }
    
    .main-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(
            45deg,
            transparent,
            rgba(255, 255, 255, 0.03),
            transparent
        );
        animation: shimmer 3s infinite;
    }
    
    @keyframes shimmer {
        0% { transform: translateX(-100%) rotate(45deg); }
        100% { transform: translateX(100%) rotate(45deg); }
    }
    
    /* Glass Card Effect */
    .glass-card {
        background: rgba(30, 41, 59, 0.6) !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 20px !important;
        box-shadow: 
            0 8px 32px rgba(0, 0, 0, 0.3),
            inset 0 1px 0 rgba(255, 255, 255, 0.05) !important;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    
    .glass-card:hover {
        transform: translateY(-4px) !important;
        box-shadow: 
            0 20px 40px rgba(0, 0, 0, 0.4),
            0 0 30px rgba(59, 130, 246, 0.2),
            inset 0 1px 0 rgba(255, 255, 255, 0.1) !important;
        border-color: rgba(59, 130, 246, 0.3) !important;
    }
    
    /* Tabs Styling */
    .tabs {
        background: rgba(15, 23, 42, 0.8) !important;
        border-radius: 16px !important;
        padding: 8px !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
    }
    
    button.tab-nav {
        background: transparent !important;
        border: none !important;
        color: #94a3b8 !important;
        padding: 14px 28px !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        transition: all 0.3s ease !important;
        position: relative;
        overflow: hidden;
    }
    
    button.tab-nav::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.2), rgba(139, 92, 246, 0.2));
        opacity: 0;
        transition: opacity 0.3s ease;
    }
    
    button.tab-nav:hover {
        color: #e2e8f0 !important;
        background: rgba(59, 130, 246, 0.15) !important;
    }
    
    button.tab-nav.selected {
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%) !important;
        color: white !important;
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.4) !important;
    }
    
    /* Input Fields */
    .wrap input, .wrap textarea, .wrap select,
    input[type="text"], input[type="number"], textarea, select {
        background: rgba(15, 23, 42, 0.8) !important;
        border: 1px solid rgba(71, 85, 105, 0.5) !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
        padding: 14px 18px !important;
        font-size: 15px !important;
        transition: all 0.3s ease !important;
    }
    
    .wrap input:focus, .wrap textarea:focus, .wrap select:focus,
    input:focus, textarea:focus, select:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.2), 0 0 20px rgba(59, 130, 246, 0.1) !important;
        outline: none !important;
    }
    
    /* Dropdown Styling */
    .wrap .dropdown {
        background: rgba(15, 23, 42, 0.9) !important;
        border: 1px solid rgba(71, 85, 105, 0.5) !important;
        border-radius: 12px !important;
    }
    
    /* Primary Button */
    .primary {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 50%, #1d4ed8 100%) !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 16px 32px !important;
        font-weight: 700 !important;
        font-size: 16px !important;
        letter-spacing: 0.5px !important;
        text-transform: uppercase !important;
        box-shadow: 
            0 4px 15px rgba(59, 130, 246, 0.4),
            inset 0 1px 0 rgba(255, 255, 255, 0.2) !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        position: relative;
        overflow: hidden;
    }
    
    .primary::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        transition: left 0.5s ease;
    }
    
    .primary:hover {
        transform: translateY(-2px) scale(1.02) !important;
        box-shadow: 
            0 8px 25px rgba(59, 130, 246, 0.5),
            0 0 40px rgba(59, 130, 246, 0.3) !important;
    }
    
    .primary:hover::before {
        left: 100%;
    }
    
    .primary:active {
        transform: translateY(0) scale(0.98) !important;
    }
    
    /* Secondary Button */
    .secondary {
        background: linear-gradient(135deg, rgba(71, 85, 105, 0.8) 0%, rgba(51, 65, 85, 0.9) 100%) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px !important;
        padding: 14px 28px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    
    .secondary:hover {
        background: linear-gradient(135deg, rgba(100, 116, 139, 0.8) 0%, rgba(71, 85, 105, 0.9) 100%) !important;
        border-color: rgba(59, 130, 246, 0.5) !important;
        transform: translateY(-2px) !important;
    }
    
    /* Slider Styling */
    input[type="range"] {
        -webkit-appearance: none !important;
        background: linear-gradient(90deg, #3b82f6, #8b5cf6) !important;
        height: 8px !important;
        border-radius: 4px !important;
    }
    
    input[type="range"]::-webkit-slider-thumb {
        -webkit-appearance: none !important;
        width: 24px !important;
        height: 24px !important;
        background: linear-gradient(135deg, #ffffff, #e2e8f0) !important;
        border-radius: 50% !important;
        cursor: pointer !important;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.3) !important;
        transition: transform 0.2s ease !important;
    }
    
    input[type="range"]::-webkit-slider-thumb:hover {
        transform: scale(1.2) !important;
    }
    
    /* Labels */
    label {
        color: #cbd5e1 !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        letter-spacing: 0.3px !important;
        margin-bottom: 8px !important;
    }
    
    /* Info Text */
    .info {
        color: #64748b !important;
        font-size: 12px !important;
    }
    
    /* Markdown Content */
    .markdown-text h1, .prose h1 {
        background: linear-gradient(135deg, #3b82f6, #8b5cf6, #ec4899) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
        font-weight: 800 !important;
        font-size: 2.5rem !important;
        margin-bottom: 16px !important;
    }
    
    .markdown-text h2, .prose h2 {
        color: #f1f5f9 !important;
        font-weight: 700 !important;
        border-bottom: 2px solid rgba(59, 130, 246, 0.3) !important;
        padding-bottom: 12px !important;
        margin-top: 24px !important;
    }
    
    .markdown-text h3, .prose h3 {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }
    
    .markdown-text p, .prose p {
        color: #94a3b8 !important;
        line-height: 1.8 !important;
    }
    
    /* Tables */
    .markdown-text table, .prose table {
        width: 100% !important;
        border-collapse: separate !important;
        border-spacing: 0 !important;
        background: rgba(15, 23, 42, 0.6) !important;
        border-radius: 12px !important;
        overflow: hidden !important;
        margin: 20px 0 !important;
    }
    
    .markdown-text th, .prose th {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.2), rgba(139, 92, 246, 0.2)) !important;
        color: #f1f5f9 !important;
        font-weight: 700 !important;
        padding: 16px 20px !important;
        text-align: left !important;
        border-bottom: 1px solid rgba(59, 130, 246, 0.3) !important;
    }
    
    .markdown-text td, .prose td {
        padding: 14px 20px !important;
        color: #cbd5e1 !important;
        border-bottom: 1px solid rgba(71, 85, 105, 0.3) !important;
    }
    
    .markdown-text tr:hover td, .prose tr:hover td {
        background: rgba(59, 130, 246, 0.1) !important;
    }
    
    /* Plot Container */
    .plot-container {
        background: rgba(15, 23, 42, 0.6) !important;
        border-radius: 16px !important;
        padding: 20px !important;
        border: 1px solid rgba(71, 85, 105, 0.3) !important;
    }
    
    /* File Upload/Download */
    .file-preview {
        background: rgba(15, 23, 42, 0.8) !important;
        border-radius: 12px !important;
        border: 1px dashed rgba(59, 130, 246, 0.5) !important;
    }
    
    /* Stat Cards */
    .stat-card {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.2) 0%, rgba(139, 92, 246, 0.2) 100%) !important;
        border: 1px solid rgba(59, 130, 246, 0.3) !important;
        border-radius: 16px !important;
        padding: 24px !important;
        text-align: center !important;
        transition: all 0.3s ease !important;
    }
    
    .stat-card:hover {
        transform: scale(1.05) !important;
        box-shadow: 0 10px 30px rgba(59, 130, 246, 0.3) !important;
    }
    
    /* Footer */
    .footer {
        background: linear-gradient(180deg, transparent, rgba(15, 23, 42, 0.9)) !important;
        border-top: 1px solid rgba(71, 85, 105, 0.3) !important;
        padding: 40px !important;
        margin-top: 40px !important;
        border-radius: 24px 24px 0 0 !important;
    }
    
    /* Animations */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .animate-fade-in {
        animation: fadeInUp 0.6s ease-out forwards;
    }
    
    /* Loading Spinner */
    .loading {
        background: linear-gradient(135deg, #3b82f6, #8b5cf6) !important;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: #0f172a;
        border-radius: 5px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #3b82f6, #8b5cf6);
        border-radius: 5px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, #2563eb, #7c3aed);
    }
    
    /* Metric Display */
    .metric-display {
        font-size: 3rem !important;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #3b82f6, #8b5cf6, #ec4899) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        text-align: center !important;
    }
    
    /* Badge */
    .badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .badge-success {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.2), rgba(5, 150, 105, 0.2));
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    .badge-warning {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.2), rgba(217, 119, 6, 0.2));
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
    
    .badge-danger {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.2), rgba(220, 38, 38, 0.2));
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    """
    
    with gr.Blocks(
        title="Genç İşsizlik Tahmin Sistemi | ML Dashboard",
        theme=TUIK_THEME,
        css=CUSTOM_CSS
    ) as demo:
        
        # Premium Header
        gr.HTML("""
        <div class="main-header" style="text-align: center; padding: 50px 40px; background: linear-gradient(135deg, rgba(30, 58, 138, 0.95) 0%, rgba(59, 130, 246, 0.85) 50%, rgba(139, 92, 246, 0.75) 100%); backdrop-filter: blur(20px); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 24px; margin-bottom: 30px; box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5), 0 0 50px rgba(59, 130, 246, 0.3); position: relative; overflow: hidden;">
            
            <div style="position: relative; z-index: 1;">
                <div style="display: flex; align-items: center; justify-content: center; gap: 15px; margin-bottom: 20px;">
                    <h1 style="font-size: 2.8rem; font-weight: 800; background: linear-gradient(135deg, #ffffff, #e2e8f0); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0; letter-spacing: -1px;">
                        Genç İşsizlik Tahmin Sistemi
                    </h1>
                </div>
                
                <p style="font-size: 1.2rem; color: rgba(255, 255, 255, 0.9); margin-bottom: 25px; font-weight: 400;">
                    TÜİK Verilerine Dayalı Makine Öğrenmesi Uygulaması
                </p>
                
                <div style="display: flex; justify-content: center; gap: 20px; flex-wrap: wrap;">
                    <div style="background: rgba(255, 255, 255, 0.1); backdrop-filter: blur(10px); padding: 12px 24px; border-radius: 30px; border: 1px solid rgba(255, 255, 255, 0.2);">
                        <span style="color: rgba(255, 255, 255, 0.7); font-size: 0.85rem;">📊 Veri Aralığı</span>
                        <span style="color: white; font-weight: 700; margin-left: 8px;">2005-2025</span>
                    </div>
                    <div style="background: rgba(255, 255, 255, 0.1); backdrop-filter: blur(10px); padding: 12px 24px; border-radius: 30px; border: 1px solid rgba(255, 255, 255, 0.2);">
                        <span style="color: rgba(255, 255, 255, 0.7); font-size: 0.85rem;">🤖 Model Sayısı</span>
                        <span style="color: white; font-weight: 700; margin-left: 8px;">4 Farklı Model</span>
                    </div>
                    <div style="background: rgba(255, 255, 255, 0.1); backdrop-filter: blur(10px); padding: 12px 24px; border-radius: 30px; border: 1px solid rgba(255, 255, 255, 0.2);">
                        <span style="color: rgba(255, 255, 255, 0.7); font-size: 0.85rem;">🎯 Hedef Yaş Grubu</span>
                        <span style="color: white; font-weight: 700; margin-left: 8px;">15-24 Yaş</span>
                    </div>
                </div>
            </div>
            
            <div style="position: absolute; top: -50%; right: -20%; width: 60%; height: 200%; background: radial-gradient(circle, rgba(255,255,255,0.05) 0%, transparent 60%); pointer-events: none;"></div>
        </div>
        """)
        
        with gr.Tabs() as tabs:
            
            # ===== TAB 1: PREDICTION =====
            with gr.TabItem("🔮 Tahmin", id=1):
                gr.Markdown("### İşsizlik Oranı Tahmini\nModel ve tarih seçerek gelecekteki genç işsizlik oranını tahmin edin.")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        pred_model = gr.Dropdown(
                            choices=get_available_models(),
                            value=config.get('model_name', 'Random Forest') if config else 'Random Forest',
                            label="🤖 Model Seçin",
                            info="Tahmin için kullanılacak model"
                        )
                    
                    with gr.Column(scale=1):
                        pred_year = gr.Dropdown(
                            choices=[str(y) for y in range(2026, 2036)],
                            value="2026",
                            label="📅 Yıl",
                            info="Hedef yıl"
                        )
                    
                    with gr.Column(scale=1):
                        pred_month = gr.Dropdown(
                            choices=MONTH_LIST,
                            value="January",
                            label="📅 Ay",
                            info="Hedef ay"
                        )
                
                predict_btn = gr.Button("🔮 Tahmin Yap", variant="primary", size="lg")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        prediction_output = gr.Markdown(label="Tahmin Sonucu")
                    with gr.Column(scale=1):
                        gauge_output = gr.Plot(label="Tahmin Göstergesi")
                
                predict_btn.click(
                    fn=predict_with_model,
                    inputs=[pred_model, pred_year, pred_month],
                    outputs=[prediction_output, gauge_output]
                )
                
                # Report Download Section
                gr.Markdown("---\n### 📥 Rapor İndir")
                
                with gr.Row():
                    pdf_btn = gr.Button("📄 PDF Raporu İndir", variant="secondary")
                    excel_btn = gr.Button("📊 Excel Raporu İndir", variant="secondary")
                
                with gr.Row():
                    pdf_output = gr.File(label="PDF Raporu")
                    pdf_status = gr.Textbox(label="Durum", interactive=False)
                
                with gr.Row():
                    excel_output = gr.File(label="Excel Raporu")
                    excel_status = gr.Textbox(label="Durum", interactive=False)
                
                pdf_btn.click(
                    fn=generate_pdf_report,
                    inputs=[pred_model, pred_year, pred_month],
                    outputs=[pdf_output, pdf_status]
                )
                
                excel_btn.click(
                    fn=generate_excel_report,
                    inputs=[pred_model, pred_year, pred_month],
                    outputs=[excel_output, excel_status]
                )
            
            # ===== TAB 2: SCENARIO MODE =====
            with gr.TabItem("🧪 Senaryo Modu", id=2):
                gr.Markdown("""### "Ya Öyle Olursa?" Senaryo Analizi
                
Ekonomik parametreleri değiştirerek işsizlik oranının nasıl etkileneceğini simüle edin.

⚠️ *Not: Bu analiz basitleştirilmiş ekonomik modellere dayanmaktadır.*
                """)
                
                with gr.Row():
                    with gr.Column(scale=1):
                        scenario_year = gr.Dropdown(
                            choices=[str(y) for y in range(2026, 2036)],
                            value="2026",
                            label="📅 Hedef Yıl"
                        )
                        scenario_month = gr.Dropdown(
                            choices=MONTH_LIST,
                            value="January",
                            label="📅 Hedef Ay"
                        )
                    
                    with gr.Column(scale=2):
                        inflation_slider = gr.Slider(
                            minimum=5, maximum=100, value=40, step=1,
                            label="📈 Enflasyon Oranı (%)",
                            info="Yıllık TÜFE enflasyon oranı"
                        )
                        gdp_slider = gr.Slider(
                            minimum=-10, maximum=15, value=3, step=0.5,
                            label="📊 GSYİH Değişimi (%)",
                            info="Yıllık ekonomik büyüme oranı"
                        )
                        dollar_slider = gr.Slider(
                            minimum=20, maximum=80, value=35, step=0.5,
                            label="💵 Dolar Kuru (TL)",
                            info="USD/TRY döviz kuru"
                        )
                
                scenario_btn = gr.Button("🧪 Senaryo Analizi Yap", variant="primary", size="lg")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        scenario_output = gr.Markdown(label="Analiz Sonucu")
                    with gr.Column(scale=1):
                        scenario_plot = gr.Plot(label="Karşılaştırma Grafiği")
                
                scenario_btn.click(
                    fn=run_scenario_analysis,
                    inputs=[scenario_year, scenario_month, inflation_slider, gdp_slider, dollar_slider],
                    outputs=[scenario_output, scenario_plot]
                )
            
            # ===== TAB 3: MODEL ANALYSIS =====
            with gr.TabItem("🔍 Model Analizi", id=3):
                gr.Markdown("### Model Detayları ve Performans Analizi")
                
                analysis_model = gr.Dropdown(
                    choices=get_available_models(),
                    value=config.get('model_name', 'Random Forest') if config else 'Random Forest',
                    label="🤖 Analiz Edilecek Model"
                )
                
                model_details_output = gr.Markdown(
                    value=get_model_details(config.get('model_name', 'Random Forest') if config else 'Random Forest')
                )
                
                analysis_model.change(
                    fn=get_model_details,
                    inputs=analysis_model,
                    outputs=model_details_output
                )
            
            # ===== TAB 4: PERFORMANCE COMPARISON =====
            with gr.TabItem("📊 Performans Karşılaştırma", id=4):
                gr.Markdown("### Tüm Modellerin Performans Metrikleri")
                
                metrics_output = gr.Markdown(get_performance_metrics_table())
                
                gr.Markdown("---\n### 📈 İnteraktif Model Karşılaştırması")
                comparison_plot = gr.Plot(
                    value=create_interactive_model_comparison(),
                    label="Model Karşılaştırması"
                )
            
            # ===== TAB 5: DATA ANALYSIS =====
            with gr.TabItem("📋 Veri Analizi", id=5):
                gr.Markdown("### Tarihsel Veri Keşfi")
                
                stats_output = gr.Markdown(get_data_statistics())
                
                gr.Markdown("---\n### 📈 İnteraktif Trend Grafiği")
                trend_plot = gr.Plot(
                    value=create_interactive_trend_plot(),
                    label="İşsizlik Trendi"
                )
                
                gr.Markdown("---\n### 📊 Yıllık ve Aylık Dağılımlar")
                
                with gr.Row():
                    with gr.Column():
                        yearly_plot = gr.Plot(
                            value=create_interactive_yearly_boxplot(),
                            label="Yıllık Dağılım"
                        )
                    with gr.Column():
                        monthly_plot = gr.Plot(
                            value=create_interactive_monthly_pattern(),
                            label="Aylık Patern"
                        )
        
        # Premium Footer
        gr.HTML("""
        <div style="margin-top: 50px; padding: 40px; background: linear-gradient(180deg, rgba(15, 23, 42, 0.8) 0%, rgba(30, 41, 59, 0.9) 100%); border-radius: 24px 24px 0 0; border-top: 1px solid rgba(59, 130, 246, 0.3);">
            
            <div style="text-align: center; margin-bottom: 30px;">
                <h3 style="font-size: 1.5rem; font-weight: 700; color: #f1f5f9; margin-bottom: 15px;">
                    📚 Proje Hakkında
                </h3>
                <p style="color: #94a3b8; font-size: 1rem; max-width: 600px; margin: 0 auto; line-height: 1.7;">
                    Bu uygulama <strong style="color: #3b82f6;">Makine Öğrenmesi Final Projesi</strong> kapsamında geliştirilmiştir.
                    TÜİK verileri kullanılarak Türkiye'deki genç işsizlik oranları tahmin edilmektedir.
                </p>
            </div>
            
            <div style="display: flex; justify-content: center; gap: 15px; flex-wrap: wrap; margin-bottom: 30px;">
                <div style="background: linear-gradient(135deg, rgba(59, 130, 246, 0.15), rgba(59, 130, 246, 0.05)); padding: 10px 20px; border-radius: 25px; border: 1px solid rgba(59, 130, 246, 0.3);">
                    <span style="color: #3b82f6; font-weight: 600;">🐍 Python</span>
                </div>
                <div style="background: linear-gradient(135deg, rgba(245, 158, 11, 0.15), rgba(245, 158, 11, 0.05)); padding: 10px 20px; border-radius: 25px; border: 1px solid rgba(245, 158, 11, 0.3);">
                    <span style="color: #f59e0b; font-weight: 600;">📊 scikit-learn</span>
                </div>
                <div style="background: linear-gradient(135deg, rgba(139, 92, 246, 0.15), rgba(139, 92, 246, 0.05)); padding: 10px 20px; border-radius: 25px; border: 1px solid rgba(139, 92, 246, 0.3);">
                    <span style="color: #8b5cf6; font-weight: 600;">📈 Plotly</span>
                </div>
                <div style="background: linear-gradient(135deg, rgba(16, 185, 129, 0.15), rgba(16, 185, 129, 0.05)); padding: 10px 20px; border-radius: 25px; border: 1px solid rgba(16, 185, 129, 0.3);">
                    <span style="color: #10b981; font-weight: 600;">🎨 Gradio</span>
                </div>
                <div style="background: linear-gradient(135deg, rgba(236, 72, 153, 0.15), rgba(236, 72, 153, 0.05)); padding: 10px 20px; border-radius: 25px; border: 1px solid rgba(236, 72, 153, 0.3);">
                    <span style="color: #ec4899; font-weight: 600;">📉 ARIMA</span>
                </div>
            </div>
            
            <div style="text-align: center; padding-top: 20px; border-top: 1px solid rgba(71, 85, 105, 0.3);">
                <p style="color: #64748b; font-size: 0.9rem; margin: 0;">
                    <strong style="color: #94a3b8;">Veri Kaynağı:</strong> TÜİK (Türkiye İstatistik Kurumu)
                </p>
                <p style="color: #475569; font-size: 0.85rem; margin-top: 10px;">
                    Eğitim amaçlı geliştirilmiştir • © 2024
                </p>
            </div>
        </div>
        """)
    
    return demo


# =========================================================================
# Main Entry Point
# =========================================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  GENÇ İŞSİZLİK TAHMİN SİSTEMİ - GRADIO APP")
    print("="*60 + "\n")
    
    demo = create_interface()
    
    print("Starting Gradio server...")
    print("Access the app at: http://localhost:7860")
    print("Press Ctrl+C to stop the server.\n")
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True
    )
