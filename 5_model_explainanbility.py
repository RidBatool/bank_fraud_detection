import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# ------------------------------
# 1️⃣ LOAD MODEL
# ------------------------------
model = joblib.load(r"D:\ai_projects\Bank_fraud_detection\models\fraud_model.pkl")

# ------------------------------
# 2️⃣ LOAD TEST DATA
# ------------------------------
X_test = np.load(r"D:\ai_projects\Bank_fraud_detection\models\X_test.npy")
y_test = np.load(r"D:\ai_projects\Bank_fraud_detection\models\y_test.npy")

# ------------------------------
# 3️⃣ LOAD FEATURE NAMES
# ------------------------------
df = pd.read_csv(r"D:\ai_projects\Bank_fraud_detection\data\creditcard.csv")
feature_names = df.drop("Class", axis=1).columns

# ------------------------------
# 4️⃣ TAKE ONLY 5 SAMPLES
# ------------------------------
X_sample = pd.DataFrame(X_test[:5], columns=feature_names)

# ------------------------------
# 5️⃣ CREATE SHAP EXPLAINER
# ------------------------------
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

# ------------------------------
# 6️⃣ HANDLE BINARY CLASSIFICATION SHAP VALUES
# ------------------------------
# For binary classification, shap_values is usually a list of two arrays
if isinstance(shap_values, list):
    shap_values_for_fraud = shap_values[1]  # fraud class
    expected_value_for_fraud = explainer.expected_value[1]
else:
    shap_values_for_fraud = shap_values
    expected_value_for_fraud = explainer.expected_value

# ------------------------------
# 7️⃣ GLOBAL FEATURE IMPORTANCE
# ------------------------------
shap.summary_plot(
    shap_values_for_fraud,
    X_sample,
    feature_names=feature_names,
    plot_type="bar"
)

# ------------------------------
# 8️⃣ DETAILED FEATURE IMPACT
# ------------------------------
shap.summary_plot(
    shap_values_for_fraud,
    X_sample,
    feature_names=feature_names
)

# ------------------------------
# 9️⃣ SINGLE TRANSACTION EXPLANATION
# ------------------------------
index = 0  # first sample
shap.force_plot(
    expected_value_for_fraud,
    shap_values_for_fraud[index],
    X_sample.iloc[index],
    feature_names=feature_names,
    matplotlib=True
)

# ------------------------------
# 🔟 TOP FEATURES (TEXT EXPLANATION)
# ------------------------------
feature_importance = np.abs(shap_values_for_fraud[index])
top_features = feature_importance.argsort()[-5:][::-1]  # top 5 features

print("Top reasons this transaction was flagged:")
for f in top_features:
    print(f"{feature_names[f]} contributed significantly")
