import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE  # for handling imbalance
from collections import Counter

df = pd.read_csv(r"D:\ai_projects\Bank_fraud_detection\data\creditcard.csv")  # Update your path


X = df.drop('Class', axis=1)  # all features
y = df['Class']               # target


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# FIRST split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# THEN apply SMOTE ONLY on training data
sm = SMOTE(random_state=42)
X_train, y_train = sm.fit_resample(X_train, y_train)



import joblib

# Save scaler
joblib.dump(scaler, r"D:\ai_projects\Bank_fraud_detection\models\scaler.pkl")

# Save train/test sets
np.save(r"D:\ai_projects\Bank_fraud_detection\models\X_train.npy", X_train)
np.save(r"D:\ai_projects\Bank_fraud_detection\models\X_test.npy", X_test)
np.save(r"D:\ai_projects\Bank_fraud_detection\models\y_train.npy", y_train)

np.save(r"D:\ai_projects\Bank_fraud_detection\models\y_test.npy", y_test)
