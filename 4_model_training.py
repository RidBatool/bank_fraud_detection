import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)


#loading processed data 
X_train = np.load(r"D:\ai_projects\Bank_fraud_detection\models\X_train.npy")
X_test  = np.load(r"D:\ai_projects\Bank_fraud_detection\models\X_test.npy")
y_train = np.load(r"D:\ai_projects\Bank_fraud_detection\models\y_train.npy")
y_test  = np.load(r"D:\ai_projects\Bank_fraud_detection\models\y_test.npy")


#model 1 logistic Regression
lr= LogisticRegression(max_iter=500)
lr.fit(X_train, y_train)
y_pred_lr= lr.predict(X_test)
y_prob_lr= lr.predict_proba(X_test)[:,1]
print("Logistic Regression Report")
print(classification_report(y_test, y_pred_lr))
print("ROC-AUC:", roc_auc_score(y_test, y_prob_lr))

#model 2: Random Forest Classifier
rf = RandomForestClassifier(
    n_estimators=30,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)


rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]

print("Random Forest Report")
print(classification_report(y_test, y_pred_rf))
print("ROC-AUC:", roc_auc_score(y_test, y_prob_rf))


#confusion matrix of both models
print("Logistic Regression Confusion Matrix")
print(confusion_matrix(y_test, y_pred_lr))

print("\nRandom Forest Confusion Matrix")
print(confusion_matrix(y_test, y_pred_rf))


joblib.dump(
    rf,
    r"D:\ai_projects\Bank_fraud_detection\models\fraud_model.pkl"
)
