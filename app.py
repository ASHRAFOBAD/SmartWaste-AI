
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
import os
import time
# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SmartWaste AI",
    page_icon="♻️",
    layout="wide"
)

st.title("♻️ SmartWaste AI")
st.subheader("AI-Based Waste Classification System")

st.write(
    "Upload an image of waste and let our deep learning "
    "models identify its category."
)

# ==========================================
# 2. PROJECT CONFIGURATION
# ==========================================

# ==========================================
# 2. PROJECT CONFIGURATION
# ==========================================

from huggingface_hub import hf_hub_download

REPO_ID = "STRONGAS7RAF132/smartwaste-ai-models"

IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

MODEL_PATHS = {
    "Custom CNN": "custom_cnn_best.keras",
    "VGG16": "vgg16_best.keras",
    "MobileNetV2": "mobilenetv2_best.keras"
}

# ==========================================
# 3. LOAD TRAINED MODELS FROM HUGGING FACE
# ==========================================

@st.cache_resource
def load_model(model_filename):
    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=model_filename,
        repo_type="model"
    )

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )

# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image, model_name):

    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    if model_name == "Custom CNN":

        image_array = image_array / 255.0

    elif model_name == "VGG16":

        image_array = (
            tf.keras.applications.vgg16.preprocess_input(
                image_array
            )
        )

    elif model_name == "MobileNetV2":

        image_array = (
            tf.keras.applications.mobilenet_v2.preprocess_input(
                image_array
            )
        )

    return image_array

# ==========================================
# 5. DASHBOARD SIDEBAR
# ==========================================

st.sidebar.header("Model Selection")

selected_model = st.sidebar.selectbox(
    "Choose a Deep Learning Model",
    [
        "Custom CNN",
        "VGG16",
        "MobileNetV2"
    ]
)

st.sidebar.info(
    "Select one of the three trained models "
    "to classify your waste image."
)

# ==========================================
# 6. IMAGE UPLOAD
# ==========================================

st.header("Waste Image Classification")

uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            image,
            caption="Uploaded Waste Image",
            use_container_width=True
        )

    with col2:

        st.subheader("Classification Result")

        if st.button(
            "Classify Waste",
            type="primary",
            use_container_width=True
        ):

            try:

                model_path = MODEL_PATHS[
                    selected_model
                ]



                with st.spinner(
                    f"Loading {selected_model}..."
                ):

                    model = load_model(model_path)

                processed_image = preprocess_image(
                    image,
                    selected_model
                )

                with st.spinner(
                    "Analyzing image..."
                ):

                    predictions = model.predict(
                        processed_image,
                        verbose=0
                    )

                predicted_index = int(
                    np.argmax(predictions[0])
                )

                predicted_class = CLASS_NAMES[
                    predicted_index
                ]

                confidence = float(
                    predictions[0][predicted_index]
                ) * 100

                st.success(
                    f"Predicted Category: {predicted_class.upper()}"
                )

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    float(confidence / 100)
                )

                st.write(
                    f"Selected Model: **{selected_model}**"
                )

                st.write("Class Probabilities:")

                for index, class_name in enumerate(
                    CLASS_NAMES
                ):

                    probability = float(
                        predictions[0][index]
                    )

                    st.write(
                        f"{class_name.capitalize()}: "
                        f"{probability * 100:.2f}%"
                    )

                    st.progress(probability)

            except Exception as error:

                st.error(
                    f"Classification failed: {error}"
                )

else:

    st.info(
        "Please upload a waste image to begin classification."
    )

# ==========================================


# ==========================================
# 7. MODEL PERFORMANCE COMPARISON
# ==========================================

st.divider()

st.header("📊 Model Performance Comparison")

st.write(
    "Compare the three trained deep learning models "
    "based on their classification performance and efficiency."
)

performance_data = {
    "Model": ["Custom CNN", "VGG16", "MobileNetV2"],
    "Accuracy (%)": [69.92, 82.85, 84.17],
    "Precision (%)": [74.84, 85.91, 84.68],
    "Recall (%)": [69.92, 82.85, 84.17],
    "F1-Score (%)": [70.39, 83.72, 84.30],
    "Model Size (MB)": [1.33, 57.74, 12.95],
    "Average Inference (ms)": [34.73, 35.88, 165.44]
}

performance_df = pd.DataFrame(performance_data)

st.subheader("Classification Performance")

st.dataframe(
    performance_df[
        [
            "Model",
            "Accuracy (%)",
            "Precision (%)",
            "Recall (%)",
            "F1-Score (%)"
        ]
    ],
    hide_index=True,
    use_container_width=True
)

st.subheader("Accuracy Comparison")

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(9, 4))

chart_data = performance_df.sort_values("Accuracy (%)")

bars = ax.barh(
    chart_data["Model"],
    chart_data["Accuracy (%)"]
)

ax.set_title("Test Accuracy Comparison")
ax.set_xlabel("Accuracy (%)")
ax.set_xlim(0, 100)
ax.grid(axis="x", alpha=0.3)
ax.set_axisbelow(True)

for bar, value in zip(bars, chart_data["Accuracy (%)"]):
    ax.text(
        value + 1,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.2f}%",
        va="center"
    )

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Model Efficiency")

st.dataframe(
    performance_df[
        [
            "Model",
            "Model Size (MB)",
            "Average Inference (ms)"
        ]
    ],
    hide_index=True,
    use_container_width=True
)

st.info(
    "MobileNetV2 achieved the highest test accuracy (84.17%), "
    "while Custom CNN had the smallest model size (1.33 MB) "
    "and the lowest average inference time (34.73 ms)."
)


# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "SmartWaste AI | Deep Learning Waste Classification "
    "| Custom CNN, VGG16 and MobileNetV2"
)
