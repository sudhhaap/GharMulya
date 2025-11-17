

from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import pickle

app = Flask(__name__, template_folder='templates', static_folder='static')

# Load model
pipe = pickle.load(open('random_forest_model.pkl', 'rb'))

# Load data for dropdowns
data = pd.read_csv('newdata3.csv')

# Landing page (scrollable homepage)
@app.route('/')
def index():
    return render_template('index.html')

# Prediction form page
@app.route('/predict-form')
def predict_form():
    locations = sorted(data['City'].dropna().unique())
    road_types = sorted(data['Road Type'].dropna().unique())
    return render_template('home.html', locations=locations, road_types=road_types)

# Prediction API
@app.route('/predict', methods=['POST'])
def predict():
    location = request.form.get('location')
    floors = float(request.form.get('floors', 0))
    area = float(request.form.get('total_aana', 0))
    road_type = request.form.get('road_type')
    road_width = float(request.form.get('road_width', 0))

    # Prepare input for model
    input_data = pd.DataFrame({
        'Floors':[floors],
        'Area':[area],
        'Road_Width':[road_width],
        'City_Bhaktapur':[1 if location=='Bhaktapur' else 0],
        'City_Kathmandu':[1 if location=='Kathmandu' else 0],
        'City_Lalitpur':[1 if location=='Lalitpur' else 0],
        'Road_Type_Blacktopped':[1 if road_type=='Blacktopped' else 0],
        'Road_Type_Gravelled':[1 if road_type=='Gravelled' else 0],
        'Road_Type_Soil Stabilized':[1 if road_type=='Soil Stabilized' else 0]
    })

    feature_order = ['Floors','Area','Road_Width',
                     'City_Bhaktapur','City_Kathmandu','City_Lalitpur',
                     'Road_Type_Blacktopped','Road_Type_Gravelled','Road_Type_Soil Stabilized']

    input_data = input_data[feature_order]
    scaled_prediction = pipe.predict(input_data)[0]*10000000
    return str(np.round(scaled_prediction,2))

if __name__ == "__main__":
    app.run(debug=True)

