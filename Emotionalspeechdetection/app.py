import streamlit as st
import librosa
import numpy as np
import tempfile
import joblib

from tensorflow.keras.models import load_model

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered"
)

# =====================================================
# LOAD MODEL & ENCODER
# =====================================================

@st.cache_resource
def load_resources():
    model = load_model("model/emotion_model.h5")
    encoder = joblib.load("model/label_encoder.pkl")
    return model, encoder

model, encoder = load_resources()

# =====================================================
# EMOJI MAP
# =====================================================

emoji_map = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😡",
    "neutral": "😐",
    "calm": "😌",
    "fearful": "😨",
    "disgust": "🤢",
    "surprised": "😲"
}

# =====================================================
# FEATURE EXTRACTION
# =====================================================

def extract_features(file_path):
    audio, sr = librosa.load(
        file_path,
        duration=3,
        offset=0.5
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    mfcc_scaled = np.mean(
        mfcc.T,
        axis=0
    )

    return mfcc_scaled

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:
    st.header("📌 Project Info")

    st.write("**Project:** Speech Emotion Recognition")

    st.write("**Dataset:** RAVDESS")

    st.write("**Model:** CNN + MFCC")

    st.write("**Accuracy:** 89.24%")

    st.write("**Emotions Detected:**")
    st.write("""
    - Neutral
    - Calm
    - Happy
    - Sad
    - Angry
    - Fearful
    - Disgust
    - Surprised
    """)

# =====================================================
# MAIN TITLE
# =====================================================

st.title("🎙️ Speech Emotion Recognition")

st.markdown(
    """
Upload a **WAV audio file** and the model will predict
the speaker's emotion using **MFCC features** and a
**Convolutional Neural Network (CNN)**.
"""
)

# =====================================================
# FILE UPLOAD
# =====================================================

uploaded_file = st.file_uploader(
    "Upload WAV File",
    type=["wav"]
)

# =====================================================
# PREDICTION
# =====================================================

if uploaded_file is not None:

    st.subheader("🎧 Uploaded Audio")

    st.audio(uploaded_file)

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".wav"
    ) as temp_audio:

        temp_audio.write(
            uploaded_file.read()
        )

        temp_path = temp_audio.name

    try:

        features = extract_features(
            temp_path
        )

        features = features.reshape(
            1,
            40,
            1
        )

        prediction = model.predict(
            features,
            verbose=0
        )

        predicted_index = np.argmax(
            prediction
        )

        emotion = encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = np.max(
            prediction
        ) * 100

        # ==========================================
        # RESULT
        # ==========================================

        st.subheader("📊 Prediction Result")

        st.success(
            f"{emoji_map.get(emotion,'🎙️')} {emotion.upper()}"
        )

        st.metric(
            label="Confidence",
            value=f"{confidence:.2f}%"
        )

        # ==========================================
        # PROBABILITIES
        # ==========================================

        st.subheader("📈 Emotion Probabilities")

        labels = encoder.classes_

        for i, prob in enumerate(prediction[0]):

            label = labels[i]

            col1, col2 = st.columns([2, 1])

            with col1:
                st.write(
                    f"{emoji_map.get(label,'🎙️')} {label.capitalize()}"
                )

            with col2:
                st.write(
                    f"{prob*100:.2f}%"
                )

            st.progress(float(prob))

    except Exception as e:

        st.error(
            f"Error processing audio file:\n\n{e}"
        )

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Built using Python, TensorFlow, Librosa, Streamlit, and the RAVDESS dataset."
)