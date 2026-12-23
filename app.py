
import os
import pickle
import numpy as np

from pathlib import Path
from flask import Flask, request, jsonify

# ==========================================
# 1. INITIALIZE FLASK APPLICATION
# ==========================================

app = Flask(__name__)

# ==========================================
# 2. LOAD RANDOM FOREST MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "random_forest_transition_model.pkl"

try:
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    print("Random Forest model loaded successfully!")

except Exception as e:
    raise RuntimeError(
        f"Failed to load ML model from {MODEL_PATH}: {e}"
    )


# ==========================================
# 3. EXPECTED INPUT FEATURES
# ==========================================

FEATURES = [
    "fuel_density",
    "moisture",
    "slope_deg",
    "wind_toward_target_ms",
    "distance_m"
]


# ==========================================
# 4. HOME ROUTE
# ==========================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "status": "success",
        "message": "Wildfire ML Prediction API is running!",
        "model": "Random Forest",
        "endpoint": "/predict",
        "method": "POST",
        "features": FEATURES
    })


# ==========================================
# 5. HEALTH CHECK
# ==========================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None
    })


# ==========================================
# 6. WILDFIRE PREDICTION API
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Read JSON input
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "status": "error",
                "message": "Please provide valid JSON input."
            }), 400

        # Check missing features
        missing_features = [
            feature for feature in FEATURES
            if feature not in data
        ]

        if missing_features:
            return jsonify({
                "status": "error",
                "message": "Missing required features.",
                "missing_features": missing_features
            }), 400

        # Extract and validate feature values
        features = []

        for feature in FEATURES:

            try:
                value = float(data[feature])
            except (ValueError, TypeError):
                return jsonify({
                    "status": "error",
                    "message": f"{feature} must be a valid number."
                }), 400

            if not np.isfinite(value):
                return jsonify({
                    "status": "error",
                    "message": f"{feature} must be finite."
                }), 400

            features.append(value)

        # Convert inputs into NumPy array
        features_arr = np.array(
            [features],
            dtype=float
        )

        # Check expected feature count
        if hasattr(model, "n_features_in_"):
            if model.n_features_in_ != len(FEATURES):
                raise ValueError(
                    "Model expects "
                    f"{model.n_features_in_} features, "
                    f"but API provides {len(FEATURES)}."
                )

        # Make prediction
        prediction = model.predict(features_arr)[0]

        # Convert prediction into Python integer
        prediction = int(prediction)

        # Calculate prediction probabilities
        probabilities = model.predict_proba(features_arr)[0]

        # Get actual model class ordering
        classes = model.classes_

        probability_result = {}

        for class_label, probability in zip(classes, probabilities):

            probability_result[f"class_{int(class_label)}_prob"] = float(
                probability
            )

        # Final response
        return jsonify({

            "status": "success",

            "prediction": prediction,

            "probabilities": probability_result,

            "input_features": {
                feature: value
                for feature, value in zip(FEATURES, features)
            }

        }), 200

    except Exception as e:

        app.logger.exception("Prediction failed")

        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# ==========================================
# 7. LOCAL DEVELOPMENT SERVER
# ==========================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
