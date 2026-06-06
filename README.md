# Power Quality Disturbance Classifier

A domain-driven machine-learning pipeline that classifies **17 types of electrical power-quality (PQ) disturbances** — sags, swells, harmonics, transients, flicker, notches, and their combinations — from physics-based signal features, with an interactive dashboard.

**Author:** Ivan Nestorov — power-electronics & embedded engineer working in energy ML.

---

## Why this pipeline is different
Most ML pipelines push raw signals into a black box and learn uninterpretable latent vectors. This one extracts **established power-engineering features** — RMS and peak voltage, Total Harmonic Distortion (THD), and Discrete Wavelet Transform (DWT) energy — so every decision stays physically interpretable. The feature importance lines up with the physics: RMS and THD dominate the decisions, exactly as a power engineer would expect.

## Results (honest)
- 17 classes, 17,000 samples, balanced (1,000 per class).
- 5-fold cross-validation accuracy: **77.3% ± 1.1%**; held-out test accuracy: **77.9%**.
- The model is near-perfect on clean, separable classes (Pure Sinusoidal, Flicker, Harmonics, Interruption) and struggles most on **combined disturbances** — e.g. *Swell with Harmonics* vs. plain *Swell* — which is exactly where PQ classification is genuinely hard.
- That honest difficulty is the point: this is a realistic baseline with interpretable error modes, not an overfit demo that reports 99%.

## Dataset
A standard **17-class synthetic PQ disturbance dataset**, generated from IEEE-1159-style parametric disturbance models with added noise — the recognized format used in power-quality ML research. The pipeline transfers unchanged to measured field data.

## Pipeline
```
data/raw/*.csv  ──►  feature_extractor.py  ──►  power_quality_fault_dataset.csv  ──►  train.py  ──►  model
                                                                                          └────────►  app.py (dashboard)
```
1. **`python feature_extractor.py`** — reads raw waveform CSVs and extracts RMS, peak, THD, and DWT energy into a single feature table.
2. **`python train.py`** — trains the classifier; reports CV/test accuracy, per-class precision/recall, confusion matrix, and feature importance.
3. **`streamlit run app.py`** — interactive dashboard: adjust RMS / THD / DWT-energy sliders and watch the live classification and top-3 confidence.

## Why it matters for grid / edge integration
Interpretable, physics-based features let grid operators pair deterministic safety thresholds with an ML layer that stays lightweight and explainable — **suitable for** SCADA and edge deployment, where black-box models are hard to certify or trust. (Demonstration project; not a deployed SCADA component.)

## Tech
Python · scikit-learn · PyWavelets · Streamlit

## Roadmap
- Validate the pipeline on measured utility / field PQ data.
- Add a **NILM (load disaggregation)** module on the REDD / UK-DALE benchmarks.

---
*Built as a portfolio demonstration of domain-aware energy ML. Feedback welcome.*
