from flask import Flask, request, jsonify
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

@app.route("/")
def home():
    return "ML Model API is running"


@app.route("/predict", methods=['POST'])
def predict():
    data = request.json

    features = [
        data['Pclass'],
        data['Sex'],
        data['Age'],
        data['Fare'],
        data['Embarked_Q'],
        data['Embarked_S']
    ]

    features = np.array(features).reshape(1, -1)
    features = scaler.transform(features)

    prediction = model.predict(features)

    return jsonify({
        "Survived": int(prediction[0])
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
