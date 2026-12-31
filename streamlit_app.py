import streamlit as st
import pandas as pd
import joblib
import sklearn
# Load  trained model
model = joblib.load('model.joblib')

# Load encoder if used during training
encoder = joblib.load('type_encoder.joblib')
failure_encoder = joblib.load('failure_encoder.joblib')
st.set_page_config(page_title="Predictive Maintenance",)
st.title("Predictive Maintenance Ml model")
st.subheader("Enter Machine details")

# User Input
machine_type = st.selectbox('Machine Type',["L","M","H"])

air_temperature = st.number_input('Air Temperature [K]',min_value=250.0,max_value=350.0, value=300.0)

process_temp = st.number_input('Process temperature [K]',min_value=305.0,max_value=320.0, value=310.0)

rotational_speed = st.number_input('Rotational speed [rpm]',min_value=1160,max_value=2990,value=1200)

torque = st.number_input('Torque [Nm]',min_value=3,max_value=78,value=40)

tool_wear = st.number_input('Tool wear [min]',min_value=0,max_value=255,value=50)

# Prediction

if st.button('Predict Machine Failure'):
    machine_encoded = encoder.transform([machine_type])[0]

    input_data = pd.DataFrame([[
        machine_encoded,
        air_temperature,
        process_temp,
        rotational_speed,
        torque,
        tool_wear
    ]],columns = ['Type',
    'Air temperature [K]',
    'Process temperature [K]',
    'Rotational speed [rpm]',
    'Torque [Nm]',
    'Tool wear [min]'

    ])
    prediction = model.predict(input_data)
    failure_classes = {
    0: "No Failure",
    1: "Heat Dissipation Failure",
    2: "Power Failure",
    3: "Overstrain Failure",
    4: "Tool Wear Failure",
    5: "Random Failures"
    }
    result = failure_classes.get(int(prediction[0]),'Unknown Failure')
    st.subheader("Prediction Result")
    if result == 'No Failure':
        st.success('Machine Status : No Failure')
    else:
        st.error(f'Machine Detected fault at point : {result}')
    st.info(f'Predicted Class: {prediction[0]}')
