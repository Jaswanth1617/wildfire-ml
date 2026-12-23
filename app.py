import pickle
import threading
import time
import requests
from flask import Flask, request, jsonify
import numpy as np

# Initialize Flask application
app = Flask(__name__)

# Path to the exported model
MODEL_PATH = '/content/random_forest_transition_model.pkl'

# Load the trained Random Forest model
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from request
        data = request.get_json(force=True)
        
        # Extract features in correct order
        # Expected features: ['fuel_density', 'moisture', 'slope_deg', 'wind_toward_target_ms', 'distance_m']
        features = [
            float(data['fuel_density']),
            float(data['moisture']),
            float(data['slope_deg']),
            float(data['wind_toward_target_ms']),
            float(data['distance_m'])
        ]
        
        # Convert to numpy array and reshape for prediction
        features_arr = np.array([features])
        
        # Perform prediction
        prediction = int(model.predict(features_arr)[0])
        probability = model.predict_proba(features_arr)[0].tolist()
        
        return jsonify({
            'status': 'success',
            'prediction': prediction,
            'probabilities': {
                'class_0_prob': probability[0],
                'class_1_prob': probability[1]
            }
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 400

# Function to run Flask server
def run_flask():
    # Running on port 5000
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

# Start Flask in a background thread so the notebook remains interactive
flask_thread = threading.Thread(target=run_flask)
flask_thread.daemon = True
flask_thread.start()

# Give the server a couple of seconds to spin up
time.sleep(2)
print("Flask API is now running in the background!")
