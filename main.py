
import os
import urllib.request
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Fruit Recognition AI",
    page_icon="🍎",
    layout="centered"
)

# Model download settings
MODEL_URL = "https://github.com/putflx/FruitRecognition/releases/download/v1.0/fruit_model.keras"
MODEL_PATH = "model/fruit_model.keras"

# Download model automatically
@st.cache_resource
def load_model():
    os.makedirs("model", exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading AI model..."):
            urllib.request.urlretrieve(
                MODEL_URL,
                MODEL_PATH
            )

    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()

class_names = [
    "Apple",
    "Banana",
    "Grape",
    "Mango",
    "Orange"
]

st.title("🍎 Fruit Recognition AI")
st.write(
    "Upload an image of a fruit and let AI "
    "identify the fruit for you!"
)

st.divider()

uploaded_file = st.file_uploader(
    "Choose a fruit image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Fruit Image",
        use_container_width=True
    )

    if st.button("🔍 Recognize Fruit", type="primary"):

        with st.spinner("AI is analyzing your image..."):

            resized_image = image.resize((180, 180))
            image_array = np.array(resized_image)
            image_array = np.expand_dims(image_array, axis=0)

            predictions = model.predict(
                image_array,
                verbose=0
            )

            predicted_index = np.argmax(predictions[0])
            predicted_fruit = class_names[predicted_index]

            confidence = float(
                predictions[0][predicted_index]
            ) * 100

        st.divider()
        st.success("Recognition Completed!")

        st.subheader(
            f"Detected Fruit: {predicted_fruit}"
        )

        st.metric(
            "Model Confidence Score",
            f"{confidence:.2f}%"
        )

        st.write("### Prediction Results")

        for fruit, score in zip(
            class_names,
            predictions[0]
        ):
            st.write(f"{fruit}: {score * 100:.2f}%")
            st.progress(float(score))

st.divider()

st.caption(
    "Fruit Recognition AI | Powered by Python & TensorFlow"
)
