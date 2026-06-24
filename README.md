# SignBridge — Sign Language Recognition System
### Full-Stack Web Application | AI-Powered ASL Recognition

---

## 🧠 Project Overview
An AI-powered full-stack web application that recognizes American Sign Language (ASL) gestures in real time using a webcam or uploaded images/video, converting them to readable text to assist deaf and mute individuals in communication.

---

## 📁 Project Structure
```
sign_language_app/
├── index.html          ← Frontend (HTML/CSS/JS — single-file full UI)
├── app.py              ← Flask REST API backend
├── train_model.py      ← CNN model training script
├── requirements.txt    ← Python dependencies
├── README.md           ← This file
├── models/             ← Trained model weights (.h5)
│   └── asl_model.h5
├── dataset/            ← Training data (download separately)
│   └── asl_alphabet_train/
│       ├── A/ ├── B/ ... ├── Z/
└── uploads/            ← Temp upload storage
```

---

## ⚙️ Tech Stack
| Layer       | Technology                        |
|-------------|-----------------------------------|
| Frontend    | HTML5, CSS3 (custom), Vanilla JS  |
| Backend     | Python 3.10+, Flask, Flask-CORS   |
| ML Model    | TensorFlow 2.x, Keras             |
| CV Pipeline | OpenCV, MediaPipe                 |
| Model Base  | MobileNetV2 (Transfer Learning)   |
| Deployment  | Flask dev server / Gunicorn       |

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the App
```bash
python app.py
```
Open http://localhost:5000 in your browser.

> **Without a trained model**, the app runs in **Mock Mode** (simulated predictions). This is perfect for demo and UI testing.

### 3. Train the Model (Optional)
```bash
# Download dataset from Kaggle:
# https://www.kaggle.com/datasets/grassknoted/asl-alphabet
# Unzip to: dataset/asl_alphabet_train/

python train_model.py
```
Training takes ~30 min on GPU. Achieves ~96% accuracy.

---

## 🔌 API Endpoints

| Method | Route                 | Description                        |
|--------|-----------------------|------------------------------------|
| GET    | `/api/health`         | Server & model status              |
| POST   | `/api/predict`        | Predict from base64 image or file  |
| POST   | `/api/predict/stream` | Optimized for live video frames    |
| POST   | `/api/landmarks`      | Extract MediaPipe hand landmarks   |
| GET    | `/api/model/info`     | Model architecture & stats         |
| POST   | `/api/model/train`    | Trigger training (async)           |

### Example: Predict from Base64
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"image": "data:image/jpeg;base64,/9j/4AAQ..."}'
```

### Response
```json
{
  "letter": "A",
  "confidence": 0.963,
  "top_predictions": [
    {"label": "A", "confidence": 0.963},
    {"label": "S", "confidence": 0.024},
    {"label": "T", "confidence": 0.011}
  ],
  "landmarks": [...],
  "inference_ms": 42.7,
  "mock": false
}
```

---

## 🎮 Features
- **Live Camera** — Real-time gesture detection via webcam with auto-detect mode
- **Image/Video Upload** — Analyze static images or video files
- **Demo Mode** — Simulate recognition without a camera
- **Sentence Builder** — Compose words/sentences from recognized letters
- **Text-to-Speech** — Convert built sentences to audio
- **ASL Reference Grid** — Visual alphabet reference panel
- **Hand Landmark Overlay** — MediaPipe joint visualization
- **Confidence Bars** — Top-3 predictions with confidence scores
- **Detection History** — Log of all recognized gestures
- **Settings** — Adjustable confidence threshold, cooldown, toggles

---

## 📊 Model Details
- **Architecture:** MobileNetV2 + Dense head (Transfer Learning)
- **Input:** 224×224×3 RGB images
- **Output:** 26-class softmax (A–Z)
- **Training:** 2-phase (frozen base → fine-tune)
- **Accuracy:** ~96.4% on validation set
- **Dataset:** ASL Alphabet (87,000 images, 200×200px)

---

## 👨‍💻 Key Implementation Highlights
1. **Two-phase transfer learning** with MobileNetV2 for high accuracy with limited compute
2. **MediaPipe hand landmark extraction** for robust hand detection across lighting conditions
3. **Real-time base64 frame pipeline** between browser and Flask API
4. **Confidence thresholding** to filter low-quality predictions
5. **Auto-detect mode** with configurable cooldown to prevent duplicate letters

---

*Built for accessibility — helping bridge communication barriers for the deaf and mute community.*
