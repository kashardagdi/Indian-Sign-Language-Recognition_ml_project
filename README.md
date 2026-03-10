# 🤟 Indian Sign Language Recognition

Real-time Indian Sign Language (ISL) alphabet recognition using **MediaPipe hand landmarks** and a **TensorFlow/Keras deep neural network**. Recognises all **26 letters (A–Z)** from a live webcam feed with **98.27% accuracy**.

![ISL Recognition Demo](https://img.shields.io/badge/Accuracy-98.27%25-brightgreen) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)

---

## ✨ Features

- 🎥 **Real-time webcam** sign detection via browser
- 🖐️ **MediaPipe hand tracking** with skeleton overlay
- 🧠 **225-feature rich extraction** (bend angles, fingertip distances, curl ratios, palm orientation, 2-hand support)
- ⚡ **EMA smoothing** for stable, flicker-free predictions
- 🎨 **Premium dark UI** with live confidence bar
- 📊 **26 classes** (A–Z) with class-weighted training

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/kashardagdi/Indian-Sign-Language-Recognition.git
cd Indian-Sign-Language-Recognition
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Live Web App 🌐

The app is fully deployed and runs **100% in your browser**! No backend needed.

👉 **[Launch ISL Translator](https://isl-translator-frontend.vercel.app/)** 

*(Just allow webcam access and start signing!)*

### 3. Run Locally (Development)

If you want to edit the React frontend:

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser.

> The trained model (`tfjs_model/weights.bin`) is included inside the `frontend/public` directory. **No Python or server needed** to run the app!

---

## 📂 Project Structure

```
├── app.py                      # Flask server + webcam capture loop
├── webcam_predict.py           # Model loading + inference
├── feature_utils.py            # 225-float feature extraction (shared)
├── train_landmarks.py          # Training script (only if retraining)
├── collect_data.py             # Webcam data collection tool
├── isl_landmarks_model.keras   # Trained model (98.27% accuracy)
├── class_labels.txt            # A–Z class labels
├── hand_landmarker.task        # MediaPipe hand detector model
├── confusion_matrix.png        # Model evaluation heatmap
├── classification_report.txt   # Per-class precision/recall/F1
├── requirements.txt            # Python dependencies
├── README.md
└── frontend/                   # React (Vite + Tailwind) UI
    ├── index.html
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── App.jsx
        └── components/
            ├── Navbar.jsx
            ├── Hero.jsx
            ├── Translator.jsx
            ├── Features.jsx
            └── Footer.jsx
```

---

## 📦 Dataset

The training dataset (~0.57 GB, ~42,000 images) is too large for GitHub.

**📥 Download from Google Drive:**
👉 [**ISL Dataset (Google Drive)**](https://drive.google.com/drive/folders/1GYyVNiVdhzvV48ZbQKHEaUNNt9iK0yT_?dmr=1)

After downloading, extract into the project root:
```
Indian-Sign-Language-Recognition/
├── data/
│   ├── A/   (2426 images)
│   ├── B/   (2528 images)
│   ├── ...
│   └── Z/   (1200 images)
```

> **Note:** You only need the dataset if you want to **retrain** the model. The pre-trained model is already included in the repo.

---

## 🔄 Retrain (Optional)

If you want to retrain with new/additional data:

```bash
# Collect new data (e.g., 300 photos of letter R with 2 hands)
python collect_data.py R 300 2

# Retrain the model
python train_landmarks.py
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Hand Detection | MediaPipe Hand Landmarker |
| ML Model | TensorFlow/Keras Dense NN |
| Feature Vector | 225 floats (angles + distances + curl + orientation) |
| Backend | Flask |
| Frontend | React (Vite + Tailwind CSS) |
| Webcam | OpenCV |

---

## 📊 Model Details

- **Architecture:** Residual Dense 512→512→256→128→64→26 with BatchNorm + Dropout + L2
- **Features:** 225-float vector per sample (curl ratios, spread angles, Z-depth, etc.)
- **Training:** Class-weighted, landmark augmentation (noise + rotation + scale)
- **Validation Accuracy:** 98.27%
- **Anti-overfitting:** EarlyStopping (patience=20), ReduceLROnPlateau

---

## 👥 Team

Built for Hackathon 2026 🚀