# Youth Unemployment Forecasting Using TÜİK 2023-2025 Data

## Supervised Learning Model & Deployment Report

**Course:** Machine Learning Final Project  
**Date:** December 2024  
**Author:** [Student Name]

---

## A. Introduction

### Objective

The objective of this project is to build a **supervised learning regression model** that predicts **future youth unemployment rates (ages 15-24)** in Turkey. The model is trained on official TÜİK (Turkish Statistical Institute) data and deployed as an interactive web application on HuggingFace Spaces using Gradio.

### Dataset Overview

| Property | Value |
|----------|-------|
| **Source** | TÜİK (Turkish Statistical Institute) |
| **Data Type** | Seasonally Adjusted Labour Force Indicators |
| **Age Group** | 15-24 years (Youth) |
| **Time Range** | January 2023 - October 2025 |
| **Frequency** | Monthly |
| **Total Records** | 34 observations |

### Target Variable

- **Youth Unemployment Rate (%)**: The percentage of the labor force aged 15-24 that is unemployed
- Range in dataset: 14.6% (minimum) to 20.1% (maximum)
- Mean: ~16.5%

---

## B. Data Preparation

### B.1 Data Extraction

The original data was provided in Excel format (`seasonally adjusted main labour force indicators (15-24 age).xls`). The data extraction process:

1. Read the Excel file using pandas with xlrd engine
2. Identified relevant columns:
   - Column 0: Year (appears in January rows)
   - Column 1: Month (Turkish-English format, e.g., "Ocak - January")
   - Column 9: Youth unemployment rate (Total, ages 15-24)
3. Extracted records for years 2023, 2024, and 2025
4. Converted to clean CSV format

### B.2 Trend Visualization

The unemployment trend over the study period shows:

![Unemployment Trend](figures/unemployment_trend.png)

**Key Observations:**
- **2023**: Started high (~19%) with a peak in March (20.1%), then declined through the year
- **2024**: Lower overall average (~16%), with seasonal variations
- **2025**: Relatively stable around 15-16%

### B.3 Seasonal Patterns

![Monthly Pattern](figures/monthly_pattern.png)

**Seasonal Findings:**
- Higher unemployment rates observed in **early months (January-March)**
- Lower rates typically in **late summer/fall (August-October)**
- This pattern aligns with seasonal employment cycles in Turkey

### B.4 Preprocessing Steps

#### Missing Value Handling

- **Method:** Linear interpolation for any missing unemployment rates
- **Result:** No missing values detected in the 2023-2025 dataset

#### Date Feature Engineering

The date column was converted into multiple numerical features:

| Feature | Description | Purpose |
|---------|-------------|---------|
| `year` | Numeric year (2023, 2024, 2025) | Captures long-term trend |
| `month` | Numeric month (1-12) | Basic temporal information |
| `quarter` | Quarter (1-4) | Quarterly patterns |
| `time_index` | Sequential index (0, 1, 2, ...) | Linear trend component |
| `month_sin` | sin(2π × month/12) | Cyclical seasonality |
| `month_cos` | cos(2π × month/12) | Cyclical seasonality |

**Why Cyclical Encoding?**

Using sine and cosine transformations for the month ensures that:
- December (12) is close to January (1) in feature space
- The model can capture smooth seasonal transitions
- No artificial boundaries between months

#### Scaling

- **Method:** StandardScaler (z-score normalization)
- **Applied to:** All feature columns
- **Reason:** Ensures all features contribute equally to the model, especially important for Random Forest and Gradient Boosting

---

## C. Model Development

### C.1 Algorithms Used

Three regression algorithms were implemented and compared:

#### 1. Linear Regression

```python
LinearRegression()
```

- **Type:** Simple linear model
- **Strengths:** Interpretable, fast, baseline performance
- **Weaknesses:** Cannot capture non-linear patterns

#### 2. Random Forest Regressor

```python
RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
)
```

- **Type:** Ensemble of decision trees
- **Strengths:** Handles non-linearity, robust to outliers
- **Weaknesses:** May overfit on small datasets

#### 3. Gradient Boosting Regressor

```python
GradientBoostingRegressor(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42
)
```

- **Type:** Sequential boosting ensemble
- **Strengths:** Often achieves best performance, handles complex patterns
- **Weaknesses:** Sensitive to hyperparameters

### C.2 Hyperparameter Choices

| Model | Parameter | Value | Justification |
|-------|-----------|-------|---------------|
| Random Forest | n_estimators | 100 | Standard default, good balance |
| Random Forest | max_depth | 10 | Prevents overfitting on small data |
| Gradient Boosting | n_estimators | 100 | Standard default |
| Gradient Boosting | learning_rate | 0.1 | Conservative learning rate |
| Gradient Boosting | max_depth | 5 | Shallower trees for boosting |

### C.3 Training and Evaluation Procedure

#### Data Split

- **Method:** Time-based split (preserves temporal order)
- **Training set:** 80% (first 27 observations)
- **Test set:** 20% (last 7 observations)
- **Training period:** 2023-01 to 2025-03
- **Test period:** 2025-04 to 2025-10

**Why Time-Based Split?**

For time series data, random splitting would cause data leakage (future information leaking into training). A temporal split ensures:
- The model is trained only on past data
- Evaluation reflects real-world forecasting scenarios

---

## D. Performance Results

### D.1 Evaluation Metrics Summary

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Linear Regression | 0.7986 | 0.8854 | -4.3954 |
| **Random Forest** | **0.7159** | **0.8362** | **-3.8526** |
| Gradient Boosting | 0.7463 | 0.8630 | -4.2167 |

**Best Model:** Random Forest

**Selection Criteria:** Lowest MAE (Mean Absolute Error), as it directly measures average prediction error in percentage points. Random Forest achieved the best MAE of **0.72%**, meaning predictions are on average within 0.72 percentage points of the actual unemployment rate.

### D.2 Metric Interpretation

- **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual values. Lower is better.
- **RMSE (Root Mean Squared Error):** Similar to MAE but penalizes larger errors more heavily. Lower is better.
- **R² Score:** Proportion of variance explained by the model. Higher is better (max = 1.0).

### D.3 Real vs Predicted Comparison

![Real vs Predicted](figures/real_vs_predicted.png)

**Interpretation:**

The plot shows:
- Black line: Actual unemployment rates in the test period
- Colored lines: Predictions from each model

A good model should track the black line closely.

### D.4 Residual Analysis

![Residual Plot](figures/residual_plot.png)

**Residual Plot Interpretation:**

- **Left panel (Residuals over time):** Residuals should be centered around zero with no clear pattern
- **Right panel (Residuals vs Predicted):** Residuals should show constant variance (homoscedasticity)

Good residual patterns indicate:
- No systematic bias in predictions
- No unexplained patterns in errors

---

## E. Final Deployed System

### E.1 Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    HuggingFace Spaces                       │
│  ┌─────────────────────────────────────────────────────┐   │
│  │                   Gradio Interface                   │   │
│  │  ┌───────────────┐      ┌───────────────────────┐   │   │
│  │  │  User Input   │      │   Prediction Output   │   │   │
│  │  │  - Year       │  →   │   - Unemployment %    │   │   │
│  │  │  - Month      │      │   - Confidence ±MAE   │   │   │
│  │  └───────────────┘      └───────────────────────┘   │   │
│  └─────────────────────────────────────────────────────┘   │
│                              ↑                              │
│                     ┌────────┴────────┐                     │
│                     │  Trained Model   │                     │
│                     │  (best_model.joblib)                  │
│                     └─────────────────┘                     │
└─────────────────────────────────────────────────────────────┘
```

### E.2 Deployment Files

| File | Purpose |
|------|---------|
| `app.py` | Main Gradio application (entry point) |
| `models/best_model.joblib` | Trained scikit-learn pipeline |
| `models/model_config.json` | Configuration (feature names, MAE, etc.) |
| `requirements.txt` | Python dependencies |
| `src/` | Supporting modules |

### E.3 User Interface

The Gradio interface provides:

1. **Year Dropdown:** Select future year (2026-2035)
2. **Month Dropdown:** Select month (January-December)
3. **Predict Button:** Generate prediction
4. **Output Display:**
   - Predicted unemployment rate
   - Confidence interval (±MAE)
   - Model information

### E.4 Live Demo

**HuggingFace Space URL:** _[To be filled after deployment]_

### E.5 Example Predictions

| Date | Predicted Rate | Confidence Interval |
|------|---------------|---------------------|
| January 2026 | _[Example]_ | ±_[MAE]_% |
| June 2026 | _[Example]_ | ±_[MAE]_% |
| December 2026 | _[Example]_ | ±_[MAE]_% |

---

## F. Conclusion

### Key Findings

1. **Trend:** Youth unemployment in Turkey showed a declining trend from 2023 to 2025
2. **Seasonality:** Clear seasonal patterns exist, with higher rates in early months
3. **Model Performance:** [Best model] achieved the lowest MAE of [value]%

### Limitations

1. **Small Dataset:** Only 34 monthly observations limit model complexity
2. **External Factors:** Economic policies, global events, and other factors not captured
3. **Short History:** 3 years may not capture long-term cycles
4. **No Confidence Bounds:** Point predictions without proper uncertainty quantification

### Suggestions for Improvement

1. **More Data:** Extend the dataset to earlier years (2005-2022)
2. **Additional Features:**
   - GDP growth rate
   - Education enrollment rates
   - Industry employment shares
   - Global economic indicators
3. **Advanced Models:**
   - ARIMA/SARIMA for time series
   - LSTM neural networks
   - Prophet for trend + seasonality
4. **Ensemble Methods:** Combine predictions from multiple models
5. **Cross-Validation:** Use time series cross-validation for more robust evaluation

---

## References

1. TÜİK (Turkish Statistical Institute) - Labour Force Statistics
   - https://data.tuik.gov.tr/

2. scikit-learn: Machine Learning in Python
   - https://scikit-learn.org/

3. Gradio: Build Machine Learning Web Apps
   - https://gradio.app/

4. HuggingFace Spaces
   - https://huggingface.co/spaces

---

*This report was generated as part of a Machine Learning Final Project.*
