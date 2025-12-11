import pandas as pd
df = pd.read_excel('tuik-tufe.xls', header=None)

print('Last 15 columns data:')
print('Col\tYear\tMonth\tCPI')
for c in range(240, 254):
    year = df.iloc[5, c]
    month = df.iloc[6, c]
    cpi = df.iloc[8, c]
    print(f'{c}\t{year}\t{month}\t{cpi}')
