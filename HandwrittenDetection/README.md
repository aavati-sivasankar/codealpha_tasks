# ✍️ Handwritten Character Recognition using EMNIST

## Overview

This project is a Deep Learning-based Handwritten Character Recognition System developed using PyTorch and Streamlit.

The model is trained on the EMNIST Balanced dataset and can recognize:

* Digits (0–9)
* Uppercase Letters (A–Z)
* Selected Lowercase Letters (a, b, d, e, f, g, h, n, q, r, t)

Users can draw characters on an interactive canvas and receive real-time predictions with confidence scores.

---

## Features

* Interactive drawing canvas
* Real-time character prediction
* Confidence score display
* Top-3 prediction suggestions
* CNN-based deep learning model
* Streamlit web interface
* Trained on EMNIST Balanced dataset

---

## Dataset

Dataset: EMNIST Balanced

* Training Samples: 112,800
* Testing Samples: 18,800
* Classes: 47

Recognized Characters:

```text
0-9
A-Z
a b d e f g h n q r t
```

---

## Model Architecture

CNN Architecture:

```text
Input (1x28x28)
      ↓
Conv2D (32)
      ↓
BatchNorm
      ↓
ReLU
      ↓
Conv2D (64)
      ↓
BatchNorm
      ↓
ReLU
      ↓
MaxPool
      ↓
Conv2D (128)
      ↓
BatchNorm
      ↓
ReLU
      ↓
MaxPool
      ↓
Flatten
      ↓
Dense (256)
      ↓
Dropout (0.5)
      ↓
Output Layer (47 Classes)
```

---

## Project Structure

```text
HANDWRITTENDETECTION/
│
├── app.py
├── predict.py
├── model.py
├── best_emnist_model.pth
├── EMNIST_Training.ipynb
├── requirements.txt
├── README.md
│
├── venv/
└── __pycache__/
```

---

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd HandwrittenDetection
```

Create virtual environment:

```bash
python -m venv venv
```

Activate virtual environment:

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run the Application

```bash
streamlit run app.py
```

The application will open automatically in your browser.

---

## Technologies Used

* Python
* PyTorch
* Torchvision
* Streamlit
* PIL (Pillow)
* NumPy

---

## Future Improvements

* Support all EMNIST ByClass characters (62 classes)
* Improved preprocessing and character centering
* Model deployment on Streamlit Cloud
* Mobile-friendly interface
* Character probability visualization

---

## Author

Sivasankar Aavati

B.Tech Computer Science and Engineering

SASTRA University

---

## License

This project is developed for educational and learning purposes.
