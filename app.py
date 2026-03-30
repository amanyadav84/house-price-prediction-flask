from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # User inputs
        area = float(request.form['area'])
        bedrooms = float(request.form['bedrooms'])
        bathrooms = float(request.form['bathrooms'])
        age = float(request.form['age'])
        location = request.form['location']

        # 🔥 Convert to model features (approx mapping)

        MedInc = 3.0 if location == "rural" else 5.0 if location == "semi" else 8.0
        HouseAge = age
        AveRooms = area / 100   # approx rooms
        AveBedrms = bedrooms / 2
        Population = 1000 if location == "rural" else 3000 if location == "semi" else 5000
        AveOccup = bedrooms + 1
        Latitude = 34.0
        Longitude = -118.0

        features = [[
            MedInc, HouseAge, AveRooms, AveBedrms,
            Population, AveOccup, Latitude, Longitude
        ]]

        prediction = model.predict(features)
        output = round(prediction[0], 3)

        return render_template(
            'index.html',
            prediction_text=f"Estimated Price: {output} (in $100k)"
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction_text="❌ Error in input"
        )

if __name__ == "__main__":
    app.run(debug=True)