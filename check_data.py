import joblib

# Load model
model = joblib.load(r"D:\ai_projects\Bank_fraud_detection\models\fraud_model.pkl")

# Check type
print(model)  # e.g., <class 'sklearn.ensemble._forest.RandomForestClassifier'>
