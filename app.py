"""
Disease Prediction from Symptoms Dashboard
============================================
A beginner-friendly ML project using Streamlit + Random Forest
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report
)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# ── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Disease Prediction Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=DM+Sans:wght@300;400;600;700&display=swap');

    /* Background */
    .stApp {
        background: #0d1117;
        color: #e6edf3;
        font-family: 'DM Sans', sans-serif;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #161b22;
        border-right: 1px solid #21262d;
    }
    [data-testid="stSidebar"] * {
        color: #c9d1d9 !important;
    }

    /* Cards */
    .metric-card {
        background: #161b22;
        border: 1px solid #21262d;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 16px;
        transition: border-color 0.2s;
    }
    .metric-card:hover { border-color: #58a6ff; }

    .metric-label {
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #8b949e;
        font-family: 'IBM Plex Mono', monospace;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 32px;
        font-weight: 700;
        color: #58a6ff;
        font-family: 'IBM Plex Mono', monospace;
    }

    /* Prediction box */
    .prediction-box {
        background: linear-gradient(135deg, #0d2137 0%, #0d1117 100%);
        border: 2px solid #58a6ff;
        border-radius: 16px;
        padding: 28px 32px;
        text-align: center;
        margin: 20px 0;
    }
    .prediction-disease {
        font-size: 28px;
        font-weight: 700;
        color: #58a6ff;
        letter-spacing: -0.5px;
    }
    .confidence-badge {
        display: inline-block;
        background: #1f6feb;
        color: white;
        border-radius: 20px;
        padding: 4px 16px;
        font-size: 13px;
        font-family: 'IBM Plex Mono', monospace;
        margin-top: 8px;
    }

    /* Precaution list */
    .precaution-item {
        background: #161b22;
        border-left: 3px solid #3fb950;
        border-radius: 0 8px 8px 0;
        padding: 10px 16px;
        margin: 8px 0;
        font-size: 14px;
        color: #c9d1d9;
    }

    /* Section titles */
    .section-title {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 13px;
        text-transform: uppercase;
        letter-spacing: 2px;
        color: #58a6ff;
        border-bottom: 1px solid #21262d;
        padding-bottom: 8px;
        margin-bottom: 16px;
    }

    /* Warning */
    .warn-box {
        background: #2d1b00;
        border: 1px solid #d29922;
        border-radius: 8px;
        padding: 12px 16px;
        color: #e3b341;
        font-size: 13px;
        margin: 12px 0;
    }

    /* Multiselect tweaks */
    .stMultiSelect > div { border-radius: 8px !important; }

    /* Buttons */
    .stButton > button {
        background: #1f6feb !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 10px 28px !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 15px !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover {
        background: #388bfd !important;
        transform: translateY(-1px) !important;
    }

    h1, h2, h3 { font-family: 'DM Sans', sans-serif !important; }
    .stTabs [data-baseweb="tab"] { font-family: 'DM Sans', sans-serif; }
</style>
""", unsafe_allow_html=True)


# ── Dataset ──────────────────────────────────────────────────────────────────
@st.cache_data
def create_dataset():
    """
    Create a sample disease-symptom dataset.
    Each row = one patient's symptom profile (1 = has symptom, 0 = no symptom).
    """
    # List of all symptoms used
    all_symptoms = [
        "fever", "cough", "fatigue", "headache", "body_ache",
        "sore_throat", "runny_nose", "nausea", "vomiting", "diarrhea",
        "chest_pain", "shortness_of_breath", "rash", "joint_pain",
        "loss_of_appetite", "chills", "sweating", "dizziness",
        "abdominal_pain", "back_pain"
    ]

    # Disease → typical symptom pattern (probability of each symptom)
    disease_profiles = {
        "Common Cold":       [0.3, 0.8, 0.6, 0.5, 0.4, 0.8, 0.9, 0.2, 0.1, 0.1, 0.0, 0.1, 0.0, 0.1, 0.3, 0.2, 0.1, 0.2, 0.1, 0.1],
        "Influenza":         [0.9, 0.7, 0.9, 0.8, 0.9, 0.5, 0.4, 0.3, 0.2, 0.1, 0.1, 0.2, 0.0, 0.4, 0.5, 0.8, 0.6, 0.3, 0.1, 0.6],
        "COVID-19":          [0.7, 0.8, 0.8, 0.6, 0.6, 0.4, 0.3, 0.2, 0.2, 0.1, 0.2, 0.5, 0.0, 0.2, 0.6, 0.4, 0.3, 0.3, 0.1, 0.2],
        "Gastroenteritis":   [0.4, 0.1, 0.6, 0.4, 0.3, 0.1, 0.0, 0.9, 0.8, 0.9, 0.4, 0.1, 0.0, 0.1, 0.8, 0.3, 0.3, 0.4, 0.9, 0.3],
        "Pneumonia":         [0.8, 0.9, 0.8, 0.5, 0.5, 0.3, 0.2, 0.2, 0.1, 0.1, 0.6, 0.8, 0.0, 0.2, 0.5, 0.6, 0.4, 0.3, 0.1, 0.3],
        "Dengue Fever":      [0.9, 0.2, 0.7, 0.9, 0.9, 0.1, 0.0, 0.5, 0.4, 0.2, 0.2, 0.1, 0.6, 0.9, 0.5, 0.7, 0.5, 0.5, 0.3, 0.6],
        "Malaria":           [0.9, 0.2, 0.8, 0.7, 0.7, 0.1, 0.0, 0.5, 0.3, 0.2, 0.2, 0.2, 0.0, 0.5, 0.6, 0.9, 0.8, 0.5, 0.3, 0.5],
        "Typhoid":           [0.9, 0.2, 0.8, 0.8, 0.6, 0.2, 0.1, 0.5, 0.3, 0.4, 0.2, 0.1, 0.2, 0.3, 0.8, 0.6, 0.5, 0.4, 0.6, 0.3],
        "Chickenpox":        [0.7, 0.1, 0.7, 0.6, 0.5, 0.3, 0.1, 0.2, 0.1, 0.1, 0.1, 0.1, 0.9, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1, 0.2],
        "Migraine":          [0.1, 0.0, 0.5, 0.9, 0.3, 0.0, 0.0, 0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 0.1, 0.3, 0.1, 0.3, 0.7, 0.1, 0.1],
    }

    # Precautions for each disease
    precautions_dict = {
        "Common Cold":     ["Rest at home", "Stay hydrated", "Use steam inhalation", "Avoid cold drinks"],
        "Influenza":       ["Get bed rest", "Drink plenty of fluids", "Take antiviral if prescribed", "Avoid contact with others"],
        "COVID-19":        ["Isolate yourself", "Monitor oxygen levels", "Consult doctor if breathless", "Wear mask around others"],
        "Gastroenteritis": ["Drink ORS solution", "Eat bland food (BRAT diet)", "Avoid dairy and spicy food", "Wash hands frequently"],
        "Pneumonia":       ["Seek immediate medical care", "Take prescribed antibiotics", "Rest and stay warm", "Avoid smoking"],
        "Dengue Fever":    ["Avoid mosquito bites", "Stay hydrated", "Monitor platelet count", "Do not take aspirin"],
        "Malaria":         ["Take antimalarial medication", "Use mosquito nets", "Avoid outdoor activity at dusk", "Consult a doctor promptly"],
        "Typhoid":         ["Take prescribed antibiotics", "Drink boiled/filtered water", "Eat freshly cooked food", "Maintain hygiene"],
        "Chickenpox":      ["Avoid scratching blisters", "Apply calamine lotion", "Stay isolated", "Trim nails short"],
        "Migraine":        ["Rest in a dark quiet room", "Apply cold/warm compress", "Stay hydrated", "Identify and avoid triggers"],
    }

    np.random.seed(42)
    rows = []
    n_per_disease = 80  # 80 samples per disease → 800 total

    for disease, probs in disease_profiles.items():
        for _ in range(n_per_disease):
            # Generate symptom presence based on probability
            sample = [1 if np.random.random() < p else 0 for p in probs]
            sample.append(disease)
            rows.append(sample)

    columns = all_symptoms + ["disease"]
    df = pd.DataFrame(rows, columns=columns)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

    return df, all_symptoms, precautions_dict


# ── Model Training ────────────────────────────────────────────────────────────
@st.cache_resource
def train_model(df, all_symptoms):
    """
    Prepare data and train a Random Forest classifier.
    Returns model, test data, and accuracy.
    """
    X = df[all_symptoms]          # Feature matrix
    y = df["disease"]             # Target labels

    # Encode string labels to integers
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Split into 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Train Random Forest (n_estimators = number of trees)
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    return model, le, X_test, y_test, y_pred, accuracy, cm


# ── Helper: Predict Disease ───────────────────────────────────────────────────
def predict_disease(model, le, selected_symptoms, all_symptoms):
    """Convert selected symptoms to a feature vector and predict."""
    input_vector = [1 if s in selected_symptoms else 0 for s in all_symptoms]
    input_df = pd.DataFrame([input_vector], columns=all_symptoms)

    pred_encoded = model.predict(input_df)[0]
    pred_proba = model.predict_proba(input_df)[0]

    disease_name = le.inverse_transform([pred_encoded])[0]
    confidence = round(pred_proba[pred_encoded] * 100, 1)

    # All disease probabilities (sorted)
    all_diseases = le.inverse_transform(range(len(pred_proba)))
    prob_df = pd.DataFrame({
        "Disease": all_diseases,
        "Probability": (pred_proba * 100).round(1)
    }).sort_values("Probability", ascending=False)

    return disease_name, confidence, prob_df


# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA & TRAIN MODEL
# ─────────────────────────────────────────────────────────────────────────────
df, ALL_SYMPTOMS, PRECAUTIONS = create_dataset()
model, le, X_test, y_test, y_pred, accuracy, cm = train_model(df, ALL_SYMPTOMS)

# Pretty symptom names for display
SYMPTOM_LABELS = {s: s.replace("_", " ").title() for s in ALL_SYMPTOMS}


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 Disease Predictor")
    st.markdown("---")
    st.markdown("""
    <div style='font-size:13px; color:#8b949e; line-height:1.7'>
    Select symptoms you are experiencing.<br>
    The AI model will predict the most likely disease.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### 🔍 Select Your Symptoms")

    # Group symptoms into categories for easier browsing
    categories = {
        "🌡️ General": ["fever", "fatigue", "chills", "sweating", "loss_of_appetite"],
        "🤧 Respiratory": ["cough", "sore_throat", "runny_nose", "shortness_of_breath"],
        "🤕 Pain": ["headache", "body_ache", "chest_pain", "joint_pain", "back_pain", "abdominal_pain"],
        "🤢 Digestive": ["nausea", "vomiting", "diarrhea"],
        "🔴 Skin / Other": ["rash", "dizziness"],
    }

    selected_symptoms = []
    for cat, symptoms in categories.items():
        with st.expander(cat, expanded=True):
            for sym in symptoms:
                if st.checkbox(SYMPTOM_LABELS[sym], key=sym):
                    selected_symptoms.append(sym)

    st.markdown("---")
    predict_btn = st.button("🔎 Predict Disease", use_container_width=True)

    st.markdown(f"""
    <div style='margin-top:20px; font-size:12px; color:#484f58; text-align:center'>
        Model: Random Forest · Accuracy: {accuracy*100:.1f}%<br>
        Dataset: {len(df)} samples · {len(df['disease'].unique())} diseases
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='font-family: DM Sans; font-weight:700; font-size:32px;
    color:#e6edf3; margin-bottom:4px;'>
    🏥 Disease Prediction Dashboard
</h1>
<p style='color:#8b949e; font-size:15px; margin-bottom:28px;'>
    AI-powered symptom analysis using Random Forest classification
</p>
""", unsafe_allow_html=True)

# Top metrics row
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Model Accuracy</div>
        <div class='metric-value'>{accuracy*100:.1f}%</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Total Diseases</div>
        <div class='metric-value'>{len(df['disease'].unique())}</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Total Symptoms</div>
        <div class='metric-value'>{len(ALL_SYMPTOMS)}</div>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Training Samples</div>
        <div class='metric-value'>{len(df)}</div>
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Prediction", "📊 Analytics", "📋 Dataset"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if predict_btn or selected_symptoms:

        if len(selected_symptoms) == 0:
            st.markdown("""
            <div class='warn-box'>
                ⚠️ Please select at least one symptom from the sidebar to get a prediction.
            </div>
            """, unsafe_allow_html=True)
        else:
            # Run prediction
            disease, confidence, prob_df = predict_disease(
                model, le, selected_symptoms, ALL_SYMPTOMS
            )

            col_pred, col_prec = st.columns([1, 1])

            with col_pred:
                st.markdown("<div class='section-title'>Prediction Result</div>",
                            unsafe_allow_html=True)

                # Main prediction box
                st.markdown(f"""
                <div class='prediction-box'>
                    <div style='font-size:13px; color:#8b949e; margin-bottom:8px;
                        font-family: IBM Plex Mono, monospace; text-transform:uppercase;
                        letter-spacing:1.5px;'>Predicted Disease</div>
                    <div class='prediction-disease'>{disease}</div>
                    <div class='confidence-badge'>Confidence: {confidence}%</div>
                </div>
                """, unsafe_allow_html=True)

                # Selected symptoms chips
                st.markdown("<div class='section-title' style='margin-top:20px;'>Selected Symptoms</div>",
                            unsafe_allow_html=True)
                chips_html = " ".join([
                    f"<span style='background:#21262d; border:1px solid #30363d; "
                    f"border-radius:20px; padding:4px 12px; font-size:12px; "
                    f"color:#c9d1d9; margin:3px; display:inline-block;'>"
                    f"✓ {SYMPTOM_LABELS[s]}</span>"
                    for s in selected_symptoms
                ])
                st.markdown(chips_html, unsafe_allow_html=True)

                # Probability bar chart
                st.markdown("<div class='section-title' style='margin-top:20px;'>Disease Probabilities</div>",
                            unsafe_allow_html=True)

                fig, ax = plt.subplots(figsize=(6, 4))
                fig.patch.set_facecolor('#161b22')
                ax.set_facecolor('#161b22')

                top5 = prob_df.head(5)
                colors = ['#1f6feb' if d == disease else '#21262d'
                          for d in top5['Disease']]
                bars = ax.barh(top5['Disease'][::-1], top5['Probability'][::-1],
                               color=colors[::-1], edgecolor='none', height=0.6)

                # Add value labels
                for bar, val in zip(bars, top5['Probability'][::-1]):
                    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                            f"{val:.1f}%", va='center', color='#8b949e', fontsize=10)

                ax.set_xlabel("Probability (%)", color='#8b949e', fontsize=10)
                ax.tick_params(colors='#c9d1d9', labelsize=10)
                ax.spines[:].set_color('#21262d')
                ax.set_xlim(0, 115)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with col_prec:
                st.markdown("<div class='section-title'>Recommended Precautions</div>",
                            unsafe_allow_html=True)

                precautions = PRECAUTIONS.get(disease, ["Consult a doctor immediately."])
                for i, p in enumerate(precautions, 1):
                    st.markdown(f"""
                    <div class='precaution-item'>
                        <strong style='color:#3fb950;'>{i}.</strong> {p}
                    </div>""", unsafe_allow_html=True)

                # Disclaimer
                st.markdown("""
                <div class='warn-box' style='margin-top:24px;'>
                    ⚕️ <strong>Disclaimer:</strong> This tool is for educational purposes
                    only. Always consult a qualified medical professional for proper
                    diagnosis and treatment.
                </div>
                """, unsafe_allow_html=True)

    else:
        # Empty state
        st.markdown("""
        <div style='text-align:center; padding:60px 20px; color:#484f58;'>
            <div style='font-size:64px; margin-bottom:16px;'>🩺</div>
            <div style='font-size:18px; color:#8b949e; margin-bottom:8px;'>
                Select symptoms from the sidebar
            </div>
            <div style='font-size:14px;'>
                Check the symptoms you're experiencing and click <strong style='color:#58a6ff'>Predict Disease</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-title'>Model & Data Analytics</div>",
                unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    # ── Disease Frequency Chart ──────────────────────────────────────────────
    with col_a:
        st.markdown("**Disease Distribution in Dataset**")
        disease_counts = df["disease"].value_counts()

        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor('#161b22')
        ax.set_facecolor('#161b22')

        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(disease_counts)))[::-1]
        bars = ax.barh(disease_counts.index[::-1], disease_counts.values[::-1],
                       color=colors, edgecolor='none', height=0.65)

        for bar, val in zip(bars, disease_counts.values[::-1]):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    str(val), va='center', color='#8b949e', fontsize=9)

        ax.set_xlabel("Number of Samples", color='#8b949e', fontsize=10)
        ax.tick_params(colors='#c9d1d9', labelsize=9)
        ax.spines[:].set_color('#21262d')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # ── Symptom Frequency Chart ──────────────────────────────────────────────
    with col_b:
        st.markdown("**Top 10 Most Common Symptoms**")
        symptom_freq = df[ALL_SYMPTOMS].sum().sort_values(ascending=False).head(10)

        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor('#161b22')
        ax.set_facecolor('#161b22')

        colors = plt.cm.Greens(np.linspace(0.4, 0.9, len(symptom_freq)))[::-1]
        ax.bar(range(len(symptom_freq)), symptom_freq.values,
               color=colors, edgecolor='none', width=0.65)

        ax.set_xticks(range(len(symptom_freq)))
        ax.set_xticklabels(
            [s.replace("_", "\n") for s in symptom_freq.index],
            rotation=0, ha='center', color='#c9d1d9', fontsize=8
        )
        ax.set_ylabel("Frequency", color='#8b949e', fontsize=10)
        ax.tick_params(colors='#c9d1d9', labelsize=9)
        ax.spines[:].set_color('#21262d')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    col_c, col_d = st.columns(2)

    # ── Confusion Matrix ─────────────────────────────────────────────────────
    with col_c:
        st.markdown("**Confusion Matrix (Test Set)**")
        disease_names = le.classes_

        fig, ax = plt.subplots(figsize=(7, 6))
        fig.patch.set_facecolor('#161b22')
        ax.set_facecolor('#161b22')

        # Custom dark colormap
        cmap = sns.color_palette("Blues", as_cmap=True)
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=disease_names, yticklabels=disease_names,
            linewidths=0.5, linecolor='#0d1117',
            ax=ax, cbar_kws={'shrink': 0.8}
        )
        ax.set_xlabel("Predicted", color='#c9d1d9', fontsize=10)
        ax.set_ylabel("Actual", color='#c9d1d9', fontsize=10)
        ax.tick_params(colors='#c9d1d9', labelsize=7, rotation=45)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # ── Model Accuracy Gauge ─────────────────────────────────────────────────
    with col_d:
        st.markdown("**Model Performance Metrics**")

        # Per-class accuracy from classification report
        report = classification_report(
            y_test, y_pred,
            target_names=le.classes_,
            output_dict=True
        )
        report_df = pd.DataFrame(report).T
        report_df = report_df.drop(
            ["accuracy", "macro avg", "weighted avg"], errors="ignore"
        )
        per_class_f1 = report_df["f1-score"].sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor('#161b22')
        ax.set_facecolor('#161b22')

        bar_colors = ['#1f6feb' if v >= 0.9 else '#d29922' if v >= 0.7 else '#f85149'
                      for v in per_class_f1.values]
        ax.barh(per_class_f1.index, per_class_f1.values,
                color=bar_colors, edgecolor='none', height=0.6)
        ax.axvline(x=accuracy, color='#3fb950', linewidth=1.5,
                   linestyle='--', label=f"Overall: {accuracy*100:.1f}%")
        ax.set_xlabel("F1 Score", color='#8b949e', fontsize=10)
        ax.set_xlim(0, 1.1)
        ax.tick_params(colors='#c9d1d9', labelsize=9)
        ax.spines[:].set_color('#21262d')
        ax.legend(facecolor='#21262d', labelcolor='#c9d1d9', fontsize=9)

        # Add value labels
        for i, v in enumerate(per_class_f1.values):
            ax.text(v + 0.01, i, f"{v:.2f}", va='center',
                    color='#8b949e', fontsize=9)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Summary stats
        st.markdown(f"""
        <div style='margin-top:16px;'>
            <div class='precaution-item'>
                🎯 <strong>Overall Accuracy:</strong> {accuracy*100:.1f}%
            </div>
            <div class='precaution-item'>
                📊 <strong>Macro F1 Score:</strong> {report['macro avg']['f1-score']*100:.1f}%
            </div>
            <div class='precaution-item'>
                🌲 <strong>Model:</strong> Random Forest (100 trees)
            </div>
            <div class='precaution-item'>
                📁 <strong>Test Samples:</strong> {len(y_test)} ({int(len(y_test)/(len(df))*100)}% of data)
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: DATASET
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-title'>Dataset Overview</div>",
                unsafe_allow_html=True)

    col_f, col_g = st.columns([2, 1])
    with col_f:
        st.markdown(f"Showing first 20 rows of {len(df)} total records")
        # Style the dataframe
        st.dataframe(
            df.head(20),
            use_container_width=True,
            height=400
        )
    with col_g:
        st.markdown("**Dataset Statistics**")
        for disease in sorted(df['disease'].unique()):
            count = len(df[df['disease'] == disease])
            st.markdown(f"""
            <div style='background:#161b22; border:1px solid #21262d;
                border-radius:6px; padding:8px 14px; margin:4px 0;
                font-size:13px; color:#c9d1d9; display:flex;
                justify-content:space-between;'>
                <span>{disease}</span>
                <span style='color:#58a6ff; font-family: IBM Plex Mono, monospace;'>{count}</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**All Symptoms Used as Features**")
    cols = st.columns(4)
    for i, sym in enumerate(ALL_SYMPTOMS):
        with cols[i % 4]:
            freq = int(df[sym].sum())
            st.markdown(f"""
            <div style='background:#161b22; border:1px solid #21262d;
                border-radius:6px; padding:6px 12px; margin:3px 0;
                font-size:12px; color:#c9d1d9;'>
                {SYMPTOM_LABELS[sym]}
                <span style='color:#58a6ff; float:right;
                    font-family: IBM Plex Mono, monospace; font-size:11px;'>{freq}</span>
            </div>
            """, unsafe_allow_html=True)
