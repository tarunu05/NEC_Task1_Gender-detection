import streamlit as st
import joblib
import os
from src.features import extract_name_features
from src.data_generator import generate_clean_dataset
from src.train import train_pipeline

# Page Setup
st.set_page_config(page_title="Gender Detection AI", page_icon="🧑‍🔬", layout="centered")

st.title("🧑‍💻 Gender Detection System Using ML")
st.write("Enter a name below, and the Machine Learning model will predict the gender based on character linguistic patterns.")

MODEL_PATH = "data/gender_model.pkl"
DATA_PATH = "data/names_dataset.csv"

# Background check to see if model exists, if not train it automatically
if not os.path.exists(MODEL_PATH):
    st.info("Initializing system for the first time... please wait.")
    generate_clean_dataset(DATA_PATH)
    train_pipeline(DATA_PATH, MODEL_PATH)
    st.success("System ready!")

# Load the trained model pipeline
pipeline = joblib.load(MODEL_PATH)

# Interface Input
user_name = st.text_input("Enter Name Here:", placeholder="e.g., Sneha, Rahul, Mary")

if st.button("Predict Gender"):
    if user_name.strip() == "":
        st.warning("Please enter a valid name!")
    else:
        # Predict using features framework
        features = extract_name_features(user_name)
        prediction = pipeline.predict([features])[0]
        probabilities = pipeline.predict_proba([features])[0]
        confidence = max(probabilities) * 100
        
        # UI Display Box
        st.markdown("### --- Prediction Result ---")
        if prediction.lower() == "female":
            st.success(f"👩 **Gender:** Female")
        else:
            st.info(f"👨 **Gender:** Male")
            
        st.metric(label="Confidence Level", value=f"{confidence:.1f}%")