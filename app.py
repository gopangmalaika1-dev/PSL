
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

model = joblib.load("psl_model.pkl")
encoder = joblib.load("labels.pkl")

print("MODEL LOADED SUCCESSFULLY")
print("MODEL EXPECTED FEATURES:", model.n_features_in_)

@app.route("/")
def home():
    return "PSL Translator ML Server is Running!"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        features = np.array(
            data["features"], dtype=float
        ).reshape(1, -1)

        received = features.shape[1]
        expected = model.n_features_in_

        print("RECEIVED FEATURES:", received)
        print("EXPECTED FEATURES:", expected)

        if received != expected:
            return jsonify({
                "error": "Feature count mismatch",
                "received": received,
                "expected": expected
            }), 400

        prediction = model.predict(features)[0]
        label = encoder.inverse_transform([prediction])[0]

        try:
            label = label.encode("cp437").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass

        print("PREDICTION:", label)

        return jsonify({
            "prediction": str(label)
        })

    except Exception as e:
        print("ERROR:", str(e))
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
