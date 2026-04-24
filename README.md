# 🏥 Disease Prediction from Symptoms Dashboard

An AI/ML web app that predicts diseases based on selected symptoms using a **Random Forest** classifier, built with **Streamlit**.

---

## 📁 Folder Structure

```
disease_prediction/
│
├── app.py              ← Main Streamlit application (all-in-one)
├── requirements.txt    ← Python dependencies
└── README.md           ← This file
```

> All dataset generation, model training, and UI code lives in `app.py` — no external CSV needed.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🤧 Symptom Selection | Grouped checkboxes (General, Respiratory, Pain, Digestive, Skin) |
| 🔍 Disease Prediction | Random Forest with 100 trees |
| 📊 Confidence Score | % probability for the predicted disease |
| ⚕️ Precautions | Disease-specific health advice |
| 📈 Analytics Tab | Disease frequency, symptom frequency, confusion matrix, F1 scores |
| 📋 Dataset Tab | Full dataset view with per-disease counts |

---

## 🚀 How to Run (Step-by-Step)

### Step 1 — Make sure Python is installed
```bash
python --version   # Should be 3.9 or higher
```

### Step 2 — Create a virtual environment (recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Run the app
```bash
streamlit run app.py
```

### Step 5 — Open in browser
Streamlit will print a local URL like:
```
Local URL:  http://localhost:8501
```
Open that link in your browser. ✅

---

## 🧠 How the ML Model Works

```
Raw Symptoms (checkboxes)
        ↓
Binary Feature Vector  [1, 0, 1, 0, 1, ...]  (20 features)
        ↓
Random Forest Classifier  (100 decision trees)
        ↓
Predicted Disease  +  Confidence Score
```

1. **Dataset** — 800 synthetic patient records, 10 diseases, 20 symptoms.
2. **Preprocessing** — Label encoding on target column, no scaling needed for trees.
3. **Split** — 80% train / 20% test (stratified).
4. **Model** — `RandomForestClassifier(n_estimators=100)`.
5. **Evaluation** — Accuracy, F1 score per class, confusion matrix.

---

## 🩺 Diseases Covered

Common Cold · Influenza · COVID-19 · Gastroenteritis · Pneumonia ·
Dengue Fever · Malaria · Typhoid · Chickenpox · Migraine

---

## ⚠️ Disclaimer

This project is **for educational purposes only**.  
Do **not** use it for real medical diagnosis. Always consult a licensed doctor.

---

## 🛠️ Tech Stack

- **Streamlit** — Web UI
- **scikit-learn** — Random Forest model
- **pandas / numpy** — Data handling
- **matplotlib / seaborn** — Charts
