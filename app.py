import streamlit as st
import pickle
import tempfile
import os

# Load the saved model + vectorizer
temp_dir = tempfile.gettempdir()
model_path = os.path.join(temp_dir, "spam_model.pkl")

with open(model_path, "rb") as f:
    model, vectorizer = pickle.load(f)

# UI
st.title("📧 Email Spam Detection")
st.write("Enter an email text below and check if it's spam or not.")

# Input box
user_input = st.text_area("Email content:", height=200)

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        input_vectorized = vectorizer.transform([user_input])
        prediction = model.predict(input_vectorized)[0]

        if prediction == 1:
            st.error("🚨 This email is classified as **SPAM**")
        else:
            st.success("✅ This email is classified as **NOT SPAM**")
