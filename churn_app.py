import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("model.keras")
    scaler = joblib.load("scaler.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, scaler, feature_columns
model, scaler, feature_columns = load_artifacts()
st.title("Customer Churn Prediction")

CustomerId = st.text_input("Customer ID")
CustomerName = st.text_input("Customer Name")
CreditScore = st.number_input("CreditScore", min_value=300, max_value=900)
Age = st.number_input("Age", min_value=18, max_value=100)
Tenure = st.number_input("Tenure", min_value=0, max_value=10)
Balance = st.number_input("Balance", min_value=0.0)
NumOfProducts = st.number_input("NumberOfProducts", min_value=1, max_value=4)
HasCrCard = st.selectbox("HasCrCard", [0, 1])
IsActiveMember = st.selectbox("IsActiveMember", [0, 1])
EstimatedSalary = st.number_input("EstimatedSalary", min_value=0.0)

Geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
Gender = st.selectbox("Gender", ["Female", "Male"])
input_data = {
    "CreditScore": CreditScore,
    "Age": Age,
    "Tenure": Tenure,
    "Balance": Balance,
    "NumOfProducts": NumOfProducts,
    "HasCrCard": HasCrCard,
    "IsActiveMember": IsActiveMember,
    "EstimatedSalary": EstimatedSalary,
    "Geography": Geography,
    "Gender": Gender
}

input_df = pd.DataFrame([input_data])
input_df = pd.get_dummies(input_df, drop_first=True)
input_df = input_df.reindex(columns=feature_columns, fill_value=0)
if st.button("Predict"):
    input_scaled = scaler.transform(input_df)
    prob = model.predict(input_scaled)[0][0]
    prediction = int(prob >= 0.5)

    st.subheader("Prediction Result")
    st.write("Customer ID:", CustomerId)
    st.write("Customer Name:", CustomerName)
    st.write("Churn Probability:", round(prob,4))

    if prediction == 1:
        st.error("Customer is likely to EXIT")
    else:
        st.success("Customer is NOT likely to exit")


