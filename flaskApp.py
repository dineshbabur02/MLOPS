from flask import Flask, jsonify, request
# Flask is used to create web applications in Python.
# jsonify is used to convert Python dictionaries to JSON format for API responses.
# request is used to handle incoming HTTP requests.
import joblib
# joblib is used for loading and saving machine learning models efficiently.

app = Flask(__name__)
# Create a Flask application instance.
# __name__ is a special variable in Python that represents the name of the current module.
# It is used here to determine the root path of the application.
# server == app
# load the pre-trained machine learning model
model = joblib.load('house_price_model.pkl')
# model loads only once when the server starts, improving performance for subsequent requests.
@app.route('/')
def home():
    return "Welcome to the House Price Prediction API!"

@app.route('/predict', methods=['POST'])
# Define a route for the API endpoint '/predict' that accepts POST requests.
def predict():
    data = request.get_json()
    # Get the JSON data sent in the POST request.
    # This data should contain the features required for prediction.
    
    # Extract features from the JSON data
    features = [
        data['bedrooms'],
        data['size']
    ]
    # Create a list of features in the order expected by the model.
    
    # Make prediction using the pre-trained model
    prediction = model.predict([features])
    # Use the model to predict the house price based on the input features.
    
    # Return the prediction as a JSON response
    return jsonify({'predicted_price': prediction[0]})
    # Convert the prediction result to JSON format and return it to the client.

if __name__ == '__main__':
    app.run(debug=True)
    # Run the Flask application in debug mode.
    # Debug mode provides detailed error messages and auto-reloads the server on code changes.
    # auto-reload is useful during development but should be disabled in production.