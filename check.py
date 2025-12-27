import numpy as np
import joblib
from sklearn.metrics import confusion_matrix, classification_report

model = joblib.load(
    r"D:\ai_projects\Bank_fraud_detection\models\fraud_model.pkl"
)

X_test = np.load(
    r"D:\ai_projects\Bank_fraud_detection\models\X_test.npy"
)
y_test = np.load(
    r"D:\ai_projects\Bank_fraud_detection\models\y_test.npy"
)

y_probs = model.predict_proba(X_test)[:, 1]
y_pred = (y_probs >= 0.3).astype(int)  # threshold from Module 5

print("Confusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))
