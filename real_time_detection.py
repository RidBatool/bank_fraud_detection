import numpy as np
import joblib

# ------------------------------
# 1️⃣ LOAD MODEL AND TEST DATA
# ------------------------------
model = joblib.load(r"D:\ai_projects\Bank_fraud_detection\models\fraud_model.pkl")
X_test = np.load(r"D:\ai_projects\Bank_fraud_detection\models\X_test.npy")
y_test = np.load(r"D:\ai_projects\Bank_fraud_detection\models\y_test.npy")

# ------------------------------
# 2️⃣ PICK FRAUD TRANSACTIONS
# ------------------------------
# Select first 3 fraud transactions from X_test
fraud_examples_scaled = X_test[y_test == 1][:3]
print(fraud_examples_scaled)
# ------------------------------
# 3️⃣ PREDICT FRAUD
# ------------------------------
prediction_probs = model.predict_proba(fraud_examples_scaled)[:,1]
prediction_classes = model.predict(fraud_examples_scaled)

# ------------------------------
# 4️⃣ PRINT RESULTS
# ------------------------------
for i in range(len(fraud_examples_scaled)):
    print(f"\nTransaction {i+1}:")
    print(f"Fraud Probability: {prediction_probs[i]*100:.2f}%")
    print(f"Predicted Class: {prediction_classes[i]}")
    if prediction_probs[i] >= 0.5:
        print("⚠️ ALERT: This transaction is flagged as FRAUD!")
    else:
        print("✅ Transaction seems normal.")
