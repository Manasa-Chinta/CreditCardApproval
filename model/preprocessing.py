import pandas as pd

# Load Dataset
df = pd.read_csv("dataset/creditcard.csv")

# Display first 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Dataset shape after removing duplicates
print("\nShape After Removing Duplicates:")
print(df.shape)

# Save cleaned dataset
df.to_csv("dataset/creditcard_cleaned.csv", index=False)

print("\nData preprocessing completed successfully!")