from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)  # React se connection allow karta hai

# Model load karo
with open("heart_model.pkl", "rb") as f:
    model = pickle.load(f)

# Feature order exactly model ke train order mein
FEATURES = ["age","sex","cp","trtbps","chol","fbs",
            "restecg","thalachh","exng","oldpeak","slp","caa","thall"]

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Form se values uthao correct order mein
        values = [float(data[f]) for f in FEATURES]
        input_array = np.array(values).reshape(1, -1)

        # Real model se prediction lo
        prediction = int(model.predict(input_array)[0])
        probability = float(model.predict_proba(input_array)[0][1])

        return jsonify({
            "prediction": prediction,        # 0 ya 1
            "probability": round(probability * 100, 1)  # e.g. 73.4%
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "Heart Disease API running"})

if __name__ == "__main__":
    app.run(debug=True, port=5000)