import librosa
import numpy as np
import joblib

from tensorflow.keras.models import load_model

# Load trained model
model = load_model("model/emotion_model.h5")

# Load label encoder
encoder = joblib.load("model/label_encoder.pkl")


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

    return np.mean(mfcc.T, axis=0)


# Get audio file path
audio_file = input("Enter WAV file path: ")

# Extract features
features = extract_features(audio_file)

# Reshape for CNN
features = features.reshape(1, 40, 1)

# Predict
prediction = model.predict(features, verbose=0)

predicted_class = np.argmax(prediction)

emotion = encoder.inverse_transform([predicted_class])[0]

confidence = np.max(prediction) * 100

print("\n===== Prediction Result =====")
print(f"Emotion    : {emotion}")
print(f"Confidence : {confidence:.2f}%")

print("\nEmotion Probabilities:")
for idx, prob in enumerate(prediction[0]):
    label = encoder.inverse_transform([idx])[0]
    print(f"{label:10s} : {prob*100:.2f}%")