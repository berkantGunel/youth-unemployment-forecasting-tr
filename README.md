---
title: Youth Unemployment Forecasting Turkey
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
license: mit
---

# 🇹🇷 Youth Unemployment Forecasting Using TÜİK Data

A machine learning project that predicts **future youth unemployment rates (ages 15-24)** in Turkey using TÜİK (Turkish Statistical Institute) monthly data from 2023-2025.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)
![Gradio](https://img.shields.io/badge/Gradio-4.0+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 📋 Project Overview

This project was developed as a **Machine Learning Final Project** to demonstrate:
- Supervised learning regression models
- Time series feature engineering
- Model evaluation and selection
- Web deployment with Gradio on HuggingFace Spaces

### Key Features

- **Data Processing**: Extracts and preprocesses TÜİK Excel data
- **Multiple Models**: Trains and compares Linear Regression, Random Forest, and Gradient Boosting
- **Feature Engineering**: Creates cyclical encodings (sin/cos) for seasonality
- **Evaluation Metrics**: MAE, RMSE, R² Score
- **Web Interface**: User-friendly Gradio app for predictions
- **Visualizations**: Professional charts for trend analysis and model comparison

## 📊 Dataset

- **Source**: TÜİK (Turkish Statistical Institute)
- **Time Range**: January 2023 - October 2025
- **Frequency**: Monthly
- **Target Variable**: Youth unemployment rate (ages 15-24)
- **Total Records**: 34 monthly observations

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone the repository** (or download the files):

```bash
git clone <repository-url>
cd Youth-Unemployment-Forecasting-Using-TUIK
```

2. **Install dependencies**:

```bash
pip install -r requirements.txt
```

### Training the Model

Run the training script to process data, train models, and save the best one:

```bash
python train.py
```

This will:
- Extract data from the TÜİK Excel file
- Create features from dates (year, month, cyclical encodings)
- Train 3 different regression models
- Evaluate and compare model performance
- Save the best model to `models/best_model.joblib`
- Generate visualizations in `figures/`

### Running the Gradio App

After training, start the web interface:

```bash
python app.py
```

The app will be available at: **http://localhost:7860**

## 📁 Project Structure

```
Youth-Unemployment-Forecasting-Using-TUIK/
├── data/
│   └── tuik_youth_unemployment_2023_2025.csv  # Cleaned dataset
├── models/
│   ├── best_model.joblib                       # Trained model
│   └── model_config.json                       # Model configuration
├── figures/
│   ├── unemployment_trend.png                  # Trend visualization
│   ├── monthly_pattern.png                     # Seasonal patterns
│   ├── real_vs_predicted.png                   # Model predictions
│   └── residual_plot.png                       # Residual analysis
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py                   # Data extraction & cleaning
│   ├── feature_engineering.py                  # Feature creation
│   ├── model_training.py                       # Model training
│   └── evaluation.py                           # Metrics & visualizations
├── app.py                                      # Gradio application
├── train.py                                    # Training script
├── requirements.txt                            # Dependencies
├── README.md                                   # This file
└── REPORT.md                                   # Project report
```

## 🤖 Models

Three regression models are trained and compared:

| Model | Description |
|-------|-------------|
| **Linear Regression** | Simple baseline model for trend analysis |
| **Random Forest** | Ensemble of 100 decision trees |
| **Gradient Boosting** | Sequential ensemble with boosting |

The best model is selected based on **Mean Absolute Error (MAE)** on the test set.

## 📈 Features

Features extracted from dates for model training:

| Feature | Description |
|---------|-------------|
| `year` | Numeric year (2023, 2024, 2025, ...) |
| `month` | Numeric month (1-12) |
| `quarter` | Quarter of the year (1-4) |
| `time_index` | Continuous index for trend |
| `month_sin` | Sine of month (cyclical encoding) |
| `month_cos` | Cosine of month (cyclical encoding) |

## 🌐 Deployment on HuggingFace Spaces

### Steps to Deploy

1. **Create a new Space** on [HuggingFace Spaces](https://huggingface.co/spaces)
   - Select "Gradio" as the SDK
   - Choose a name for your Space

2. **Upload project files**:
   - `app.py` (main entry point)
   - `requirements.txt`
   - `models/` folder (with trained model and config)
   - `src/` folder (source modules)

3. **The Space will automatically build and deploy**

### Required Files for Deployment

```
app.py
requirements.txt
models/
  ├── best_model.joblib
  └── model_config.json
src/
  └── (all Python modules)
```

## 📝 Grading Rubric

This project is graded on the following criteria (30 points total):

| Component | Points |
|-----------|--------|
| Live Demo Functionality | 10 |
| Deployment Quality (UI, stability) | 5 |
| Report Quality & Depth | 10 |
| Model Accuracy & Justification | 5 |

## ⚠️ Constraints

- ✅ Custom ML pipeline implementation (no AutoML)
- ✅ Libraries: pandas, NumPy, scikit-learn, matplotlib, Gradio
- ✅ Original work

## 📚 References

- [TÜİK - Turkish Statistical Institute](https://data.tuik.gov.tr/)
- [scikit-learn Documentation](https://scikit-learn.org/)
- [Gradio Documentation](https://gradio.app/)
- [HuggingFace Spaces](https://huggingface.co/spaces)

## 📄 License

This project is developed for educational purposes as part of a university course.

---

*Developed with ❤️ for Machine Learning Final Project*
