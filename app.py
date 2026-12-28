from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS 
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)
CORS(app)

# Load the model and encoders
MODEL_PATH = 'models/autism_model.joblib'
ENCODERS_PATH = 'models/encoders.joblib'
FEATURES_PATH = 'models/feature_names.joblib'

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model file not found. Run train_model.py first.")

model = joblib.load(MODEL_PATH)
encoders = joblib.load(ENCODERS_PATH)
feature_names = joblib.load(FEATURES_PATH)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({
                'success': False,
                'error': 'Request body must be a valid JSON object.'
            }), 400

        missing_features = [col for col in feature_names if col not in data]
        if missing_features:
            return jsonify({
                'success': False,
                'error': f"Missing required features: {', '.join(missing_features)}"
            }), 400

        binary_features = {f'a{i}' for i in range(1, 11)}
        prepared_data = {}

        for col in feature_names:
            raw_val = data[col]

            if col in encoders and col != 'class':
                encoder = encoders[col]
                allowed_map = {str(c).lower(): c for c in encoder.classes_}
                allowed_display = ', '.join(sorted(allowed_map.keys()))

                if not isinstance(raw_val, str):
                    return jsonify({
                        'success': False,
                        'error': f"Invalid value for '{col}'. Allowed values: {allowed_display}."
                    }), 400

                normalized_val = raw_val.strip().lower()
                if normalized_val not in allowed_map:
                    return jsonify({
                        'success': False,
                        'error': f"Invalid value for '{col}': '{raw_val}'. Allowed values: {allowed_display}."
                    }), 400

                prepared_data[col] = int(encoder.transform([allowed_map[normalized_val]])[0])
            elif col in binary_features:
                if isinstance(raw_val, bool) or not isinstance(raw_val, int) or raw_val not in (0, 1):
                    return jsonify({
                        'success': False,
                        'error': f"Invalid value for '{col}': expected binary integer 0 or 1."
                    }), 400

                prepared_data[col] = raw_val
            else:
                prepared_data[col] = raw_val

        # Prepare input data with column order matching training
        input_df = pd.DataFrame([prepared_data], columns=feature_names)

        # Make prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1] # Probability of YES
        
        # Invert target encoding to get human-readable result
        target_encoder = encoders['class']
        result_label = target_encoder.inverse_transform([prediction])[0]

        import shap
        
        # Initialize SHAP explainer if not exists
        if not hasattr(app, 'explainer'):
            app.explainer = shap.TreeExplainer(model)
            
        shap_values = app.explainer.shap_values(input_df)

        # For RandomForest, shap_values is typically a list of arrays (one per class) 
        # or a 3D array (n_samples, n_features, n_classes) in newer versions.
        class_idx = model.predict(input_df)[0]
        
        if isinstance(shap_values, list):
            sv_single = shap_values[class_idx][0]
        else:
            if len(shap_values.shape) == 3:
                sv_single = shap_values[0, :, class_idx]
            elif len(shap_values.shape) == 2:
                # If only one class is returned
                sv_single = shap_values[0]
            else:
                sv_single = shap_values

        feature_names_readable = {
            'a1': 'Social Interaction', 'a2': 'Shared Attention', 'a3': 'Social Communication',
            'a4': 'Imagination', 'a5': 'Repetitive Behavior', 'a6': 'Social Interest',
            'a7': 'Attention to Detail', 'a8': 'Communication', 'a9': 'Play Patterns',
            'a10': 'Understanding Others', 'sex': 'Gender', 'jaundice': 'Jaundice History', 'family_asd': 'Family History of ASD'
        }
        
        # We want to show top features contributing to THIS specific prediction reaching its conclusion
        impacts = []
        for i in range(len(feature_names)):
            feat_name = feature_names_readable.get(feature_names[i], feature_names[i])
            val = sv_single[i]
            # Extra safety, if it's still an array, take the first element
            if hasattr(val, '__len__'):
                val = val[0]
            
            impacts.append({
                "feature": feat_name,
                "impact": float(val) # how much it pushed towards the predicted class
            })
            
        # Sort by absolute impact to find "top contributing factors"
        sorted_impacts = sorted(impacts, key=lambda x: abs(x["impact"]), reverse=True)[:5]

        return jsonify({
            'success': True,
            'prediction': result_label,
            'probability': float(probability),
            'factors': sorted_impacts,
            'message': 'Autism Screening Completed'
        })


    except Exception:
        app.logger.exception('Unexpected error during prediction')
        return jsonify({
            'success': False,
            'error': 'An internal server error occurred.'
        }), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'})

@app.route('/')
def home():
    return send_from_directory('.', 'index.html')

@app.route('/style.css')
def serve_css():
    return send_from_directory('.', 'style.css')

@app.route('/script.js')
def serve_js():
    return send_from_directory('.', 'script.js')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
