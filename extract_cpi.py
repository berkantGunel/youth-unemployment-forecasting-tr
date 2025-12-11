import pandas as pd
import numpy as np

# Read TUFE (CPI) data
df = pd.read_excel('tuik-tufe.xls', header=None)

# Month mapping - handle (r) suffix for revised data
MONTH_MAPPING = {
    'Ocak': 1, 'Şubat': 2, 'Mart': 3, 'Nisan': 4,
    'Mayıs': 5, 'Haziran': 6, 'Temmuz': 7, 'Ağustos': 8,
    'Eylül': 9, 'Ekim': 10, 'Kasim': 11, 'Kasım': 11, 'Aralık': 12
}

def extract_month(month_str):
    """Extract month number from string like 'Ocak (r)' or 'Ekim(r)'"""
    if pd.isna(month_str):
        return None
    month_str = str(month_str).strip()
    # Remove (r) suffix and extra spaces
    month_str = month_str.replace('(r)', '').replace('( r)', '').strip()
    return MONTH_MAPPING.get(month_str, None)

# Extract CPI data from row 8 (General CPI)
cpi_data = []
current_year = None

for col in range(3, 254):
    year_val = df.iloc[5, col]
    month_val = df.iloc[6, col]
    cpi_val = df.iloc[8, col]
    
    if pd.notna(year_val):
        current_year = int(year_val)
    
    if current_year is None or pd.isna(month_val) or pd.isna(cpi_val):
        continue
    
    month_num = extract_month(month_val)
    if month_num is None:
        continue
    
    date_str = f'{current_year}-{month_num:02d}'
    cpi_data.append({
        'date': date_str,
        'cpi': float(cpi_val)
    })

cpi_df = pd.DataFrame(cpi_data)
print(f'CPI records extracted: {len(cpi_df)}')
print(f'Date range: {cpi_df["date"].iloc[0]} to {cpi_df["date"].iloc[-1]}')
print()

# Load unemployment data
unemp_df = pd.read_csv('data/tuik_youth_unemployment_2023_2025.csv')
print(f'Unemployment records: {len(unemp_df)}')
print(f'Unemployment date range: {unemp_df["date"].iloc[0]} to {unemp_df["date"].iloc[-1]}')
print()

# Merge datasets
merged_df = pd.merge(unemp_df, cpi_df, on='date', how='inner')
print(f'Merged records: {len(merged_df)}')
print()

# Calculate inflation rate (year-over-year % change)
merged_df = merged_df.sort_values('date').reset_index(drop=True)
merged_df['cpi_lag12'] = merged_df['cpi'].shift(12)
merged_df['inflation'] = ((merged_df['cpi'] - merged_df['cpi_lag12']) / merged_df['cpi_lag12']) * 100

# Save merged dataset
merged_df.to_csv('data/tuik_unemployment_with_cpi.csv', index=False)
print('Saved merged dataset to: data/tuik_unemployment_with_cpi.csv')
print()
print('Sample merged data:')
print(merged_df[['date', 'unemployment_rate', 'cpi', 'inflation']].head(15).to_string())
print('...')
print(merged_df[['date', 'unemployment_rate', 'cpi', 'inflation']].tail(5).to_string())
