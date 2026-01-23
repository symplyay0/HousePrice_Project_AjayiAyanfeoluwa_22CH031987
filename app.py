from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("model/house_price_model.pkl")
scaler = joblib.load("model/scaler.pkl")

@app.route('/')
def home():
    return render_template("index.html")  # We'll create this next

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get features from form
        features = [float(x) for x in request.form.values()]
        
        # Convert to 2D array for model
        final_features = np.array(features).reshape(1, -1)
        
        # Scale features
        scaled_features = scaler.transform(final_features)
        
        # Predict
        prediction = model.predict(scaled_features)
        # Round prediction and add commas
        output = "${:,.2f}".format(prediction[0])

        return render_template("index.html", prediction_text=f"Predicted House Price: ${output}")
    
    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
