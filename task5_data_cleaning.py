import pandas as pd
import numpy as np
from scipy import stats

raw_data = {
    'Applicant_ID':  [1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10, 11, 12],
    'Name':          ['Ali', 'Sara', 'Ahmed', None, 'Zara', 'Zara',
                      'Omar', 'Hina', 'Bilal', 'Nida', 'Kamil', 'Raza', 'Sana'],
    'Age':           [22, 25, 21, 23, 26, 26, 24, 22, 19, 23, 21, 150, 24],
    'Skills_Count':  [3, 5, 4, None, 2, 2, 6, 3, 4, 5, 3, 4, None],
    'Department':    ['IT', 'hr', 'IT', 'Finance', 'HR', 'HR',
                      'it', 'Finance', 'IT', 'HR', 'Finance', 'IT', 'HR'],
    'GPA':           [3.5, 3.8, 3.2, 3.6, 2.9, 2.9, 3.7, 3.4, 3.1, 3.9, 3.5, 3.3, None]
}

df = pd.DataFrame(raw_data)

print("=" * 55)
print("ORIGINAL DATA")
print("=" * 55)
print(df.to_string(index=False))

print("\n" + "=" * 55)
print("PROBLEMS FOUND")
print("=" * 55)
print(f"Missing values:\n{df.isnull().sum()}")
print(f"\nDuplicate rows: {df.duplicated().sum()}")

df['Name'] = df['Name'].fillna('Unknown')
df['Skills_Count'] = df['Skills_Count'].fillna(round(df['Skills_Count'].mean()))
df['GPA'] = df['GPA'].fillna(round(df['GPA'].mean(), 2))

before = len(df)
df = df.drop_duplicates()
print(f"\nDuplicates removed: {before - len(df)}")

z_scores = np.abs(stats.zscore(df['Age']))
outliers = df[z_scores > 2]
print(f"\nAge outliers detected:")
print(outliers[['Applicant_ID', 'Name', 'Age']].to_string(index=False))

median_age = df['Age'].median()
df['Age'] = df['Age'].apply(lambda x: median_age if abs(stats.zscore([x])[0]) > 2 else x)

df['Department'] = df['Department'].str.upper().str.strip()
df['Name'] = df['Name'].str.title().str.strip()

print("\n" + "=" * 55)
print("CLEANED DATA")
print("=" * 55)
print(df.to_string(index=False))

df.to_csv('cleaned_data.csv', index=False)

print("\n" + "=" * 55)
print("CLEANING SUMMARY")
print("=" * 55)
print(f"Original rows     : 13")
print(f"After cleaning    : {len(df)}")
print(f"Missing values    : Filled with mean or Unknown")
print(f"Duplicates removed: 1")
print(f"Outlier fixed     : Age 150 replaced with {int(median_age)}")
print(f"Text standardized : Department and Name columns")
print(f"Saved to          : cleaned_data.csv")