
from pathlib import Path
import math

import joblib
import pandas as pd

from flask import Flask, request, jsonify
from flask_cors import CORS

# Initialize Flask
app = Flask(__name__)
CORS(app)

# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "wine_quality_model.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "cleaned_wine_quality.csv"

# Check required files
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset file not found: {DATASET_PATH}")

# Load trained model and dataset
model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATASET_PATH)

# Get feature names from the trained model
FEATURES = list(model.feature_names_in_)

# Check that all model features exist in dataset
missing_features = [feature for feature in FEATURES if feature not in df.columns]

if missing_features:
    raise ValueError(f"Missing dataset columns: {missing_features}")


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "success": True,
        "message": "Wine Quality Prediction API is running"
    })


@app.route("/api/features", methods=["GET"])
def get_features():
    features = {}

    for column in FEATURES:
        if column == "color":
            features[column] = {
                "min": 0,
                "max": 1,
                "step": 1,
                "label": "Wine Color",
                "options": {
                    "0": "Red",
                    "1": "White"
                }
            }
        else:
            features[column] = {
                "min": float(df[column].min()),
                "max": float(df[column].max()),
                "step": 0.01
            }

    return jsonify({
        "success": True,
        "features": features
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "success": False,
                "error": "Please send valid JSON input."
            }), 400

        values = {}

        for feature in FEATURES:

            if feature not in data:
                return jsonify({
                    "success": False,
                    "error": f"Missing input: {feature}"
                }), 400

            try:
                value = float(data[feature])
            except (ValueError, TypeError):
                return jsonify({
                    "success": False,
                    "error": f"{feature} must be a number."
                }), 400

            if not math.isfinite(value):
                return jsonify({
                    "success": False,
                    "error": f"{feature} must be a finite number."
                }), 400

            if feature == "color":
                if value not in (0, 1):
                    return jsonify({
                        "success": False,
                        "error": "Color must be 0 (Red) or 1 (White)."
                    }), 400

            else:
                minimum = float(df[feature].min())
                maximum = float(df[feature].max())

                if value < minimum or value > maximum:
                    return jsonify({
                        "success": False,
                        "error": (
                            f"{feature} must be between "
                            f"{minimum} and {maximum}."
                        )
                    }), 400

            values[feature] = value

        # Arrange inputs in the same order as model training
        input_data = pd.DataFrame(
            [[values[feature] for feature in FEATURES]],
            columns=FEATURES
        )

        # Predict wine quality
        prediction = float(model.predict(input_data)[0])

        return jsonify({
            "success": True,
            "predicted_quality": round(prediction, 2),
            "message": "Wine quality prediction completed successfully."
        })

    except Exception:
        app.logger.exception("Prediction failed")

        return jsonify({
            "success": False,
            "error": "Prediction failed. Check the backend."
        }), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
