import os
import librosa
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    Flatten,
    Dense,
    Dropout
)

# ==================================================
# Emotion Mapping
# ==================================================

emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# ==================================================
# Feature Extraction
# ==================================================

def extract_features(file_path):
    try:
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

    except Exception as e:
        print(f"Error processing {file_path}")
        print(e)
        return None


# ==================================================
# Dataset Loading
# ==================================================

dataset_path = "dataset"

X = []
y = []

print("\nLoading Dataset...\n")

if not os.path.exists(dataset_path):
    raise FileNotFoundError(
        f"Dataset folder '{dataset_path}' not found."
    )

total_files = 0

for root, dirs, files in os.walk(dataset_path):

    for file in files:

        if not file.lower().endswith(".wav"):
            continue

        total_files += 1

        parts = file.split("-")

        if len(parts) < 3:
            print(f"Skipping invalid filename: {file}")
            continue

        emotion_code = parts[2]

        if emotion_code not in emotion_map:
            print(f"Unknown emotion code: {file}")
            continue

        emotion = emotion_map[emotion_code]

        file_path = os.path.join(
            root,
            file
        )

        features = extract_features(
            file_path
        )

        if features is not None:
            X.append(features)
            y.append(emotion)

print(f"\nTotal WAV Files Found: {total_files}")
print(f"Valid Samples Loaded: {len(X)}")

if len(X) == 0:
    raise ValueError(
        "No valid audio files were loaded."
    )

# ==================================================
# Convert to NumPy
# ==================================================

X = np.array(X)
y = np.array(y)

print("\nFeature Shape:", X.shape)
print("Label Shape:", y.shape)

# ==================================================
# Label Encoding
# ==================================================

encoder = LabelEncoder()

y = encoder.fit_transform(y)

os.makedirs("model", exist_ok=True)

joblib.dump(
    encoder,
    "model/label_encoder.pkl"
)

print("\nLabel Encoder Saved")

# ==================================================
# Train-Test Split
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==================================================
# Reshape for CNN
# ==================================================

X_train = X_train.reshape(
    X_train.shape[0],
    X_train.shape[1],
    1
)

X_test = X_test.reshape(
    X_test.shape[0],
    X_test.shape[1],
    1
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape :", X_test.shape)

# ==================================================
# CNN Model
# ==================================================

model = Sequential()

model.add(
    Conv1D(
        filters=64,
        kernel_size=3,
        activation='relu',
        input_shape=(40, 1)
    )
)

model.add(
    MaxPooling1D(
        pool_size=2
    )
)

model.add(
    Conv1D(
        filters=128,
        kernel_size=3,
        activation='relu'
    )
)

model.add(
    MaxPooling1D(
        pool_size=2
    )
)

model.add(
    Flatten()
)

model.add(
    Dense(
        128,
        activation='relu'
    )
)

model.add(
    Dropout(
        0.3
    )
)

model.add(
    Dense(
        len(np.unique(y)),
        activation='softmax'
    )
)

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel Summary:\n")
model.summary()

# ==================================================
# Training
# ==================================================

print("\nStarting Training...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=30,
    batch_size=32
)

# ==================================================
# Evaluation
# ==================================================

print("\nEvaluating Model...\n")

loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print(f"\nFinal Accuracy: {accuracy * 100:.2f}%")

# ==================================================
# Save Model
# ==================================================

model.save(
    "model/emotion_model.h5"
)

print("\nModel Saved Successfully")
print("Location: model/emotion_model.h5")