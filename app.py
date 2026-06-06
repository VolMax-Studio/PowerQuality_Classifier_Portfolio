import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
import os

# Konfiguracija stranice
st.set_page_config(page_title="Power Quality ML Dashboard", page_icon="⚡", layout="wide")

@st.cache_resource
def load_and_train_model():
    df = pd.read_csv("data/power_quality_fault_dataset.csv")
    X = df[['RMS_Voltage', 'Peak_Voltage', 'THD', 'DWT_Energy']]
    y = df['Fault_Type']
    
    # 100 estimatora je dovoljno brzo za interaktivni web prikaz, a daje istu tacnost
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X, y)
    
    return clf, X, y, df

st.title("⚡ Industrial Power Quality (PQ) Disturbance Classifier")
st.markdown("""
**Author:** Ivan Nestorov | Deep-Tech Embedded Architect & Energy ML Engineer  
*A domain-driven machine learning pipeline for real-time power grid anomaly detection.*
""")

try:
    with st.spinner("Training model on SEED-PQD Dataset (17,000 signals)..."):
        clf, X, y, df = load_and_train_model()
except FileNotFoundError:
    st.error("Dataset not found! Pokreni prvo `python feature_extractor.py`.")
    st.stop()

# Slajderi za unos korisnika (Simulacija)
st.sidebar.header("🎛️ Simulate Grid Disturbance")
st.sidebar.markdown("Adjust physical parameters to see how the ML model classifies the event.")

rms_val = st.sidebar.slider("RMS Voltage (Normalized)", float(X['RMS_Voltage'].min()), float(X['RMS_Voltage'].max()), float(X['RMS_Voltage'].mean()))
peak_val = st.sidebar.slider("Peak Voltage", float(X['Peak_Voltage'].min()), float(X['Peak_Voltage'].max()), float(X['Peak_Voltage'].mean()))
thd_val = st.sidebar.slider("THD (Total Harmonic Distortion)", 0.0, float(X['THD'].max()), float(X['THD'].mean()))
dwt_val = st.sidebar.slider("DWT Energy (Transients)", 0.0, float(X['DWT_Energy'].max()), float(X['DWT_Energy'].mean()))

# ML Predikcija na osnovu slajdera
input_data = pd.DataFrame([[rms_val, peak_val, thd_val, dwt_val]], columns=['RMS_Voltage', 'Peak_Voltage', 'THD', 'DWT_Energy'])
prediction = clf.predict(input_data)[0]
probabilities = clf.predict_proba(input_data)[0]

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📊 Live Classification Result")
    
    # Bojenje obavestenja u zavisnosti od ozbiljnosti kvara
    if prediction == "Pure_Sinusoidal":
        st.success(f"### ✅ Normal Grid Operation: {prediction}")
    elif "Harmonics" in prediction or "Flicker" in prediction:
        st.warning(f"### ⚠️ Power Quality Issue Detected: {prediction}")
    else:
        st.error(f"### 🚨 Critical Grid Disturbance: {prediction}")
        
    st.markdown("#### Prediction Confidence (Top 3 Matches)")
    prob_df = pd.DataFrame({'Class': clf.classes_, 'Probability': probabilities})
    prob_df = prob_df.sort_values(by='Probability', ascending=False).head(3)
    
    fig, ax = plt.subplots(figsize=(8, 3))
    sns.barplot(x='Probability', y='Class', data=prob_df, palette='viridis', ax=ax)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Confidence Score")
    st.pyplot(fig)

with col2:
    st.subheader("🧠 Physics-Based Feature Importance")
    st.markdown("Unlike black-box CNNs, this model relies on established electrical engineering parameters.")
    
    feat_df = pd.DataFrame({'Feature': X.columns, 'Importance': clf.feature_importances_})
    feat_df = feat_df.sort_values(by='Importance', ascending=False)
    
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.barplot(x='Importance', y='Feature', data=feat_df, palette='magma', ax=ax2)
    st.pyplot(fig2)

st.markdown("---")
st.markdown("### 💡 Why this matters for SCADA & Edge Integration")
st.markdown("""
Generic data science pipelines extract meaningless latent vectors. This domain-aware pipeline explicitly extracts **THD** for harmonics, **Wavelet Energy (DWT)** for oscillatory transients, and **RMS/Peak** for voltage sags and swells. 

This approach allows grid operators to set deterministic safety thresholds (e.g., analog veto layers) while keeping the Machine Learning layer fully interpretable, computationally lightweight, and compliant with industrial safety standards.
""")
