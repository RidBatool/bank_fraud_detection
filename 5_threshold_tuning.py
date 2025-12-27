import numpy as np
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve
)


#load model
model = joblib.load(
    r"D:\ai_projects\Bank_fraud_detection\models\fraud_model.pkl"
)

X_test = np.load(
    r"D:\ai_projects\Bank_fraud_detection\models\X_test.npy"
)
y_test = np.load(
    r"D:\ai_projects\Bank_fraud_detection\models\y_test.npy"
)

#get prediction prob 
y_probs = model.predict_proba(X_test)[:, 1]

#default threshold 0.5
y_pred_default = (y_probs >= 0.5).astype(int)

print("Default Threshold = 0.5")
print(confusion_matrix(y_test, y_pred_default))
print(classification_report(y_test, y_pred_default))

#precision recall tradeoff
precisions, recalls, thresholds = precision_recall_curve(
    y_test, y_probs
)


#choosing fraud-friendly threshold
custom_threshold = 0.3  # aggressive fraud detection

y_pred_custom = (y_probs >= custom_threshold).astype(int)

print(f"Custom Threshold = {custom_threshold}")
print(confusion_matrix(y_test, y_pred_custom))
print(classification_report(y_test, y_pred_custom))

#here we noticed that recall and false positive increases

#finding best threshold 
best_threshold = thresholds[np.argmax(recalls[:-1])]
print("Best threshold based on recall:", best_threshold)


#business cost estimation
cost_fn = 500   # cost of missing fraud
cost_fp = 10    # cost of false alarm

total_cost = 0

for actual, pred in zip(y_test, y_pred_custom):
    if actual == 1 and pred == 0:
        total_cost += cost_fn
    elif actual == 0 and pred == 1:
        total_cost += cost_fp

print("Estimated Business Cost:", total_cost)
