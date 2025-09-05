import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("titanic_model.pkl")

st.title(" Titanic Survival Prediction App")
st.write("Enter passenger details to predict survival")

# Inputs
pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3])
sex = st.selectbox("Sex", ["Male", "Female"])
age = st.slider("Age", 0, 80, 25)
sibsp = st.number_input("Number of Siblings/Spouses aboard", 0, 10, 0)
parch = st.number_input("Number of Parents/Children aboard", 0, 10, 0)
fare = st.slider("Fare", 0.0, 500.0, 32.0)
embarked = st.selectbox("Port of Embarkation", ["C", "Q", "S"])

# Encode categorical variables
sex = 1 if sex == "Male" else 0
embarked_C = 1 if embarked == "C" else 0
embarked_S = 1 if embarked == "S" else 0
# Embarked_Q is redundant (handled by dummy variable trap)

# Arrange features in same order as training
features = np.array([[pclass, sex, age, sibsp, parch, fare, embarked_C, embarked_S]])

if st.button("Predict Survival"):
    prediction = model.predict(features)[0]
    result = "Survived " if prediction == 1 else "Did not survive "
    st.success(f"Prediction: {result}")
