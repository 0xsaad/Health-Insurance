from flask import Flask, request, jsonify, send_from_directory
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# ── Load model & preprocessors ──────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

model       = joblib.load(os.path.join(BASE, "best_model.pkl"))
scaler      = joblib.load(os.path.join(BASE, "scaler.pkl"))
le_gender   = joblib.load(os.path.join(BASE, "label_encoder_gender.joblib"))
le_diabetic = joblib.load(os.path.join(BASE, "label_encoder_diabetic.joblib"))
le_smoker   = joblib.load(os.path.join(BASE, "label_encoder_smoker.joblib"))

# ── Serve frontend ───────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)), "index.html")

# ── Prediction endpoint ──────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    try:
        d = request.get_json()

        # Build DataFrame (same column order as training)
        df = pd.DataFrame([{
            "age":           float(d["age"]),
            "gender":        d["gender"],
            "bmi":           float(d["bmi"]),
            "bloodpressure": float(d["bloodpressure"]),
            "diabetic":      d["diabetic"],
            "children":      float(d["children"]),
            "smoker":        d["smoker"],
        }])

        # Encode categorical columns
        df["gender"]   = le_gender.transform(df["gender"])
        df["diabetic"] = le_diabetic.transform(df["diabetic"])
        df["smoker"]   = le_smoker.transform(df["smoker"])

        # Scale numeric columns
        num_cols = ["age", "bmi", "bloodpressure", "children"]
        df[num_cols] = scaler.transform(df[num_cols])

        # Predict
        prediction = model.predict(df)[0]

        return jsonify({
            "success": True,
            "predicted_claim": round(float(prediction), 2)
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == "__main__":
    print("✅  Server running → http://127.0.0.1:5000")
    app.run(debug=True)