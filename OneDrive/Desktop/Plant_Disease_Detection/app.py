import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import json

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="centered"
)

model = tf.keras.models.load_model("model/plant_disease_model.h5")

with open("model/class_names.json", "r") as f:
    class_names = json.load(f)

disease_info = {
    "Apple___Black_rot": {
        "description": "Fungal disease causing dark rotten spots on apple leaves and fruits.",
        "solution": "Remove infected leaves and use fungicide spray."
    },
    "Apple___healthy": {
        "description": "The apple plant appears healthy.",
        "solution": "Maintain proper watering and sunlight."
    },
    "Corn_(maize)___Common_rust_": {
        "description": "Corn rust causes reddish-brown pustules on leaves.",
        "solution": "Use resistant hybrids and fungicides."
    },
    "Corn_(maize)___healthy": {
        "description": "The corn plant appears healthy.",
        "solution": "Continue regular crop maintenance."
    },
    "Pepper__bell___healthy": {
        "description": "The pepper plant appears healthy.",
        "solution": "Maintain balanced nutrients and irrigation."
    },
    "Potato___Early_blight": {
        "description": "Early blight causes dark circular spots on potato leaves.",
        "solution": "Apply fungicides and avoid excessive moisture."
    },
    "Potato___healthy": {
        "description": "The potato plant appears healthy.",
        "solution": "Continue healthy farming practices."
    },
    "Tomato___Tomato_mosaic_virus": {
        "description": "Virus causing mosaic-like discoloration in tomato leaves.",
        "solution": "Remove infected plants and disinfect tools."
    },
    "Tomato___healthy": {
        "description": "The tomato plant appears healthy.",
        "solution": "Maintain proper care and monitoring."
    }
}

def preprocess_image(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

def clean_class_name(name):
    return name.replace("___", " - ").replace("_", " ")

st.title("🌱 Plant Disease Detection System")
st.write("Upload a plant leaf image to detect disease and get useful care suggestions.")

uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Leaf Image",
        width=500
    )

    processed_image = preprocess_image(image)
    prediction = model.predict(processed_image)

    predicted_index = np.argmax(prediction)
    confidence = float(np.max(prediction) * 100)
    predicted_class = class_names[predicted_index]
    clean_name = clean_class_name(predicted_class)

    st.markdown("---")
    st.subheader("🔍 Detailed Plant Health Report")

    crop_name = clean_name.split(" - ")[0]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Crop", crop_name)

    with col2:
        st.metric("Detected Condition", clean_name)

    with col3:
        st.metric("Confidence", f"{confidence:.2f}%")

    if "healthy" in predicted_class.lower():
        st.success("✅ Status: Healthy Plant")
        st.write("No major visible disease symptoms detected.")
    else:
        st.warning("⚠️ Status: Disease Detected")
        st.write("Disease symptoms are detected in the uploaded leaf image.")

    st.subheader("🩺 Disease Description")
    st.write(disease_info[predicted_class]["description"])

    st.subheader("💊 Suggested Treatment")
    st.write(disease_info[predicted_class]["solution"])

    st.subheader("🛡 Prevention Tips")
    st.write(
        "Maintain proper watering, avoid excess moisture, remove infected leaves, "
        "ensure good air circulation, and regularly monitor plant health."
    )

    st.subheader("📊 Top Prediction Scores")

    top_indices = np.argsort(prediction[0])[-3:][::-1]

    for i in top_indices:
        name = clean_class_name(class_names[i])
        score = prediction[0][i] * 100
        st.write(f"**{name}** : {score:.2f}%")

    if confidence > 90:
        st.success("Model prediction is highly confident.")
    elif confidence > 70:
        st.warning("Prediction confidence is moderate.")
    else:
        st.error("Prediction confidence is low. Please upload a clearer leaf image.")

    st.caption(
        "Disclaimer: This application is for educational and agricultural assistance only. "
        "Please consult an agriculture expert for final confirmation."
    )

else:
    st.info("Please upload a clear plant leaf image to begin analysis.")