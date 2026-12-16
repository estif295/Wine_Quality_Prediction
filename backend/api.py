
from pathlib import Path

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

# Load trained model and dataset
model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATASET_PATH)

FEATURES = list(model.feature_names_in__)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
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
                "step": 1
            }
        else:
            features[column] = {
                "min": float(df[column].min()),
                "max": float(df[column].max()),
                "step": 0.01
            }

    return jsonify(features)


@app.route("/api/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        if not isinstance(data, dict):
            return jsonify({"error": "Invalid request data"}), 400

        values = {}

        for feature in FEATURES:

            if feature not in data:
                return jsonify({
                    "error": f"Missing input: {feature}"
                }), 400

            value = float(data[feature])

            if not pd.notna(value):
                return jsonify({
                    "error": f"Invalid value: {feature}"
                }), 400

            if feature == "color":

                if value not in (0, 1):
                    return jsonify({
                        "error": "Color must be 0 (Red) or 1 (White)"
                    }), 400

            else:

                minimum = float(df[feature].min())
                maximum = float(df[feature].max())

                if value < minimum or value > maximum:
                    return jsonify({
                        "error": f"{feature} must be between {minimum} and {maximum}"
                    }), 400

            values[feature] = value

        input_data = pd.DataFrame(
            [values],
            columns=FEATURES
        )

        prediction = float(model.predict(input_data)[0])

        return jsonify({
            "success": True,
            "predicted_quality": round(prediction, 2)
        })

    except (ValueError, TypeError):
        return jsonify({
            "error": "Please provide valid numerical inputs."
        }), 400

    except Exception:
        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed. Check the backend."
        }), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
