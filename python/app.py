from flask import Flask, render_template, request
import pandas as pd
import joblib  # <-- use joblib, not pickle

app = Flask(__name__)

# Load model pipeline
model = joblib.load("model.pkl")   # <-- FIXED


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # Reading input from HTML form
    name = request.form.get("name")
    company = request.form.get("company")
    year = int(request.form.get("year"))
    kms_driven = int(request.form.get("kms_driven"))
    fuel_type = request.form.get("fuel_type")

    # Creating DataFrame in SAME ORDER as trained model
    input_df = pd.DataFrame([[name, company, year, kms_driven, fuel_type]],
                            columns=['name', 'company', 'year', 'kms_driven', 'fuel_type'])

    # Predict using full pipeline
    prediction = model.predict(input_df)[0]

    # Round result
    prediction = round(prediction, 2)

    return render_template("result.html", price=prediction)


if __name__ == "__main__":
    app.run(debug=True)
