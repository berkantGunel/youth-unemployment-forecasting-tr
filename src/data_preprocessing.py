"""
Data Preprocessing Module
=========================

This module handles the extraction and preprocessing of TÜİK youth unemployment data
from the Excel file. It provides functions for:
- Converting Excel data to a clean CSV format
- Parsing date columns
- Handling missing values
- Data validation

Author: Student Project
Course: Machine Learning Final Project
"""

import pandas as pd
import numpy as np
import os
import re
from typing import Tuple, Optional


# Month name mapping (Turkish to English to number)
MONTH_MAPPING = {
    'Ocak': 1, 'January': 1,
    'Şubat': 2, 'February': 2,
    'Mart': 3, 'March': 3,
    'Nisan': 4, 'April': 4,
    'Mayıs': 5, 'May': 5,
    'Haziran': 6, 'June': 6,
    'Temmuz': 7, 'July': 7,
    'Ağustos': 8, 'August': 8,
    'Eylül': 9, 'September': 9,
    'Ekim': 10, 'October': 10,
    'Kasım': 11, 'November': 11,
    'Aralık': 12, 'December': 12
}


def extract_month_number(month_str: str) -> int:
    """
    Extract the month number from a TÜİK month string.
    
    TÜİK format examples:
    - "Ocak - January"
    - "Ocak - January (r)"
    
    Args:
        month_str: Month string in TÜİK format
        
    Returns:
        Month number (1-12)
    """
    if pd.isna(month_str):
        return None
    
    # Clean the string and extract month name
    month_str = str(month_str).strip()
    
    # Try to find any known month name in the string
    for month_name, month_num in MONTH_MAPPING.items():
        if month_name.lower() in month_str.lower():
            return month_num
    
    return None


def convert_excel_to_csv(
    excel_path: str,
    output_path: str,
    start_year: int = 2005,
    end_year: int = 2025
) -> pd.DataFrame:
    """
    Convert TÜİK Excel file to a clean CSV format.
    
    The TÜİK Excel file has a specific structure:
    - Column 0: Year (only appears in January rows)
    - Column 1: Month (Turkish - English format)
    - Column 9: Youth unemployment rate (Total, ages 15-24)
    
    Args:
        excel_path: Path to the TÜİK Excel file
        output_path: Path to save the CSV file
        start_year: First year to extract (default: 2023)
        end_year: Last year to extract (default: 2025)
        
    Returns:
        DataFrame with cleaned data
    """
    print(f"Reading Excel file: {excel_path}")
    
    # Read the Excel file without header
    df_raw = pd.read_excel(excel_path, header=None)
    
    # Initialize lists to store extracted data
    dates = []
    unemployment_rates = []
    years = []
    months = []
    
    current_year = None
    
    # Iterate through rows to extract relevant data
    for idx in range(len(df_raw)):
        year_val = df_raw.iloc[idx, 0]
        month_val = df_raw.iloc[idx, 1]
        rate_val = df_raw.iloc[idx, 9]
        
        # Update current year if a new year is found
        if pd.notna(year_val) and isinstance(year_val, (int, float)):
            current_year = int(year_val)
        
        # Skip rows outside our year range
        if current_year is None or current_year < start_year or current_year > end_year:
            continue
        
        # Extract month number
        month_num = extract_month_number(month_val)
        if month_num is None:
            continue
        
        # Skip if unemployment rate is not valid
        if pd.isna(rate_val) or rate_val == '-':
            continue
        
        # Try to convert rate to float
        try:
            rate = float(rate_val)
        except (ValueError, TypeError):
            continue
        
        # Create date string in YYYY-MM format
        date_str = f"{current_year}-{month_num:02d}"
        
        dates.append(date_str)
        years.append(current_year)
        months.append(month_num)
        unemployment_rates.append(rate)
    
    # Create DataFrame
    df = pd.DataFrame({
        'date': dates,
        'year': years,
        'month': months,
        'unemployment_rate': unemployment_rates
    })
    
    # Remove duplicates (if any)
    df = df.drop_duplicates(subset=['date'])
    
    # Sort by date
    df = df.sort_values('date').reset_index(drop=True)
    
    # Save to CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved cleaned data to: {output_path}")
    print(f"Total records: {len(df)}")
    print(f"Date range: {df['date'].iloc[0]} to {df['date'].iloc[-1]}")
    
    return df


def load_data(csv_path: str) -> pd.DataFrame:
    """
    Load the cleaned CSV data.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        DataFrame with the unemployment data
    """
    df = pd.read_csv(csv_path)
    
    # Ensure date column is string type
    df['date'] = df['date'].astype(str)
    
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in the dataset.
    
    Strategy:
    - For unemployment_rate: Use linear interpolation (suitable for time series)
    - For year/month: These should never be missing (drop if they are)
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with missing values handled
    """
    df = df.copy()
    
    # Check for missing values
    missing_counts = df.isnull().sum()
    
    if missing_counts.sum() > 0:
        print("Missing values detected:")
        print(missing_counts[missing_counts > 0])
        
        # Drop rows with missing date components
        df = df.dropna(subset=['date', 'year', 'month'])
        
        # Interpolate missing unemployment rates
        if df['unemployment_rate'].isnull().any():
            df['unemployment_rate'] = df['unemployment_rate'].interpolate(method='linear')
            print("Applied linear interpolation for missing unemployment rates.")
    else:
        print("No missing values detected.")
    
    return df


def validate_data(df: pd.DataFrame) -> bool:
    """
    Validate the dataset for common issues.
    
    Checks:
    - No missing values
    - Unemployment rate is within reasonable range (0-100)
    - Dates are properly formatted
    - No duplicate dates
    
    Args:
        df: Input DataFrame
        
    Returns:
        True if validation passes, False otherwise
    """
    is_valid = True
    
    # Check for missing values
    if df.isnull().any().any():
        print("❌ Validation failed: Missing values present")
        is_valid = False
    
    # Check unemployment rate range
    if (df['unemployment_rate'] < 0).any() or (df['unemployment_rate'] > 100).any():
        print("❌ Validation failed: Unemployment rate out of range (0-100)")
        is_valid = False
    
    # Check for duplicates
    if df['date'].duplicated().any():
        print("❌ Validation failed: Duplicate dates found")
        is_valid = False
    
    # Check date format
    try:
        pd.to_datetime(df['date'], format='%Y-%m')
    except Exception as e:
        print(f"❌ Validation failed: Invalid date format - {e}")
        is_valid = False
    
    if is_valid:
        print("✅ Data validation passed")
    
    return is_valid


def get_data_summary(df: pd.DataFrame) -> dict:
    """
    Generate a summary of the dataset.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with summary statistics
    """
    return {
        'total_records': len(df),
        'date_range': f"{df['date'].iloc[0]} to {df['date'].iloc[-1]}",
        'years_covered': df['year'].unique().tolist(),
        'unemployment_mean': df['unemployment_rate'].mean(),
        'unemployment_std': df['unemployment_rate'].std(),
        'unemployment_min': df['unemployment_rate'].min(),
        'unemployment_max': df['unemployment_rate'].max()
    }


if __name__ == "__main__":
    # Test the data preprocessing functions
    import os
    
    # Get the project root directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    excel_path = os.path.join(project_root, "seasonally adjusted main labour force indicators (15-24 age).xls")
    csv_path = os.path.join(project_root, "data", "tuik_youth_unemployment_2023_2025.csv")
    
    # Convert Excel to CSV
    df = convert_excel_to_csv(excel_path, csv_path)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Validate data
    validate_data(df)
    
    # Print summary
    summary = get_data_summary(df)
    print("\nData Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
