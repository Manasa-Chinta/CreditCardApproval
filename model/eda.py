import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("dataset/creditcard_cleaned.csv")

# Dataset shape
print("Dataset Shape:", df.shape)

# Descriptive statistics
print("\nDescriptive Statistics")
print(df.describe())

# Class Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Class", data=df)
plt.title("Class Distribution")
plt.savefig("static/images/class_distribution.png")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(15,10))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("static/images/correlation_heatmap.png")
plt.show()

# Amount Distribution
plt.figure(figsize=(8,5))
plt.hist(df["Amount"], bins=50)
plt.title("Transaction Amount Distribution")
plt.xlabel("Amount")
plt.ylabel("Frequency")
plt.savefig("static/images/amount_distribution.png")
plt.show()

# Time Distribution
plt.figure(figsize=(8,5))
plt.hist(df["Time"], bins=50)
plt.title("Transaction Time Distribution")
plt.xlabel("Time")
plt.ylabel("Frequency")
plt.savefig("static/images/time_distribution.png")
plt.show()

print("\nEDA Completed Successfully!")