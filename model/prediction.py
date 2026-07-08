import joblib
import numpy as np

# Load trained model and scaler
model = joblib.load("model/credit_card_model.pkl")
scaler = joblib.load("model/scaler.pkl")

def predict_transaction(features):
    """
    Predict whether a transaction is Normal or Fraud.
    features: list containing 30 values
    """

    data = np.array(features).reshape(1, -1)

    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 0:
        return "Normal Transaction"
    else:
        return "Fraudulent Transaction"