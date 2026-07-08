from flask import Flask, render_template, request
from model.prediction import predict_transaction

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict")
def predict():
    return render_template("predict.html")

@app.route("/result", methods=["POST"])
def result():

    values = []

    for i in range(30):
        values.append(float(request.form[f"feature{i}"]))

    prediction = predict_transaction(values)

    return render_template("result.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)