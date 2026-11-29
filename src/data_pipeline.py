import pandas as pd 

df = pd.read_csv("data/patient_records.csv")
print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("Dataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())
print("\nPrior Reaction Values:")
print(df['Prior_Reaction_History'].value_counts(dropna=False))

# ==================================
# Missing Values Handling
# ==================================

# Biomarker_Level: Median Imputation
df["Biomarker_Level"] = df["Biomarker_Level"].fillna(
    df["Biomarker_Level"].median()
)

# Prior_Reaction_History: Mode Imputation
df["Prior_Reaction_History"] = df["Prior_Reaction_History"].fillna(
    df["Prior_Reaction_History"].mode()[0]
)

# Save Cleaned Dataset
df.to_csv("data/patient_records_clean.csv", index=False)

# Check Missing Values After Cleaning
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nCleaned Dataset Shape:")
print(df.shape)