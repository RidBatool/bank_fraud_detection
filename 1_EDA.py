import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("../data/creditcard.csv")

# Basic info
print(df.shape)
print(df.info())
print(df['Class'].value_counts())

# Plot class distribution
sns.countplot(x='Class', data=df)
plt.title("Fraud vs Non-Fraud Transactions")
plt.show()

# Separate fraud and normal
fraud = df[df['Class'] == 1]
normal = df[df['Class'] == 0]

# Plot transaction amount
plt.hist(fraud['Amount'], bins=50, alpha=0.7, label='Fraud')
plt.hist(normal['Amount'], bins=50, alpha=0.7, label='Normal')
plt.legend()
plt.show()

# Correlation heatmap
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), cmap='coolwarm', linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.show()
