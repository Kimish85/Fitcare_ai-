"""
models.py
ML models for FitCare AI.
Primary model: PCOS Risk Predictor using logistic regression
with synthetic training data based on clinical literature.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pickle
import os

# ─── Synthetic Training Data ──────────────────────────────────────────────────
# Features: [bmi, cycle_irregular, acne_score, fatigue_score,
#            hair_thinning, weight_gain, mood_swings, cramp_severity]
# Labels: 0=Low risk, 1=Moderate risk, 2=High risk
# Based on clinical PCOS symptom patterns from literature

TRAINING_DATA = {
    "X": [
        # Low risk profiles
        [22, 0, 1, 2, 0, 0, 1, 2],
        [21, 0, 0, 1, 0, 0, 0, 1],
        [23, 0, 1, 2, 0, 0, 1, 2],
        [20, 0, 0, 1, 0, 0, 0, 1],
        [24, 0, 2, 2, 0, 0, 1, 2],
        [19, 0, 1, 1, 0, 0, 1, 1],
        [25, 0, 0, 2, 0, 1, 0, 2],
        [22, 1, 1, 2, 0, 0, 1, 1],
        [21, 0, 1, 1, 0, 0, 0, 2],
        [23, 0, 0, 2, 0, 0, 1, 1],
        # Moderate risk profiles
        [27, 1, 3, 4, 1, 1, 2, 3],
        [29, 1, 2, 3, 1, 1, 3, 3],
        [26, 1, 3, 4, 0, 1, 2, 4],
        [30, 1, 2, 3, 1, 2, 2, 3],
        [28, 1, 3, 3, 1, 1, 3, 2],
        [31, 1, 2, 4, 1, 1, 2, 3],
        [27, 0, 3, 4, 1, 2, 2, 3],
        [29, 1, 3, 3, 0, 1, 3, 3],
        [26, 1, 2, 3, 1, 1, 2, 4],
        [30, 1, 3, 4, 1, 1, 2, 2],
        # High risk profiles
        [33, 1, 5, 5, 2, 3, 4, 5],
        [35, 1, 4, 5, 2, 3, 5, 4],
        [32, 1, 5, 5, 2, 3, 4, 5],
        [36, 1, 4, 5, 2, 2, 5, 5],
        [34, 1, 5, 5, 2, 3, 4, 4],
        [37, 1, 4, 5, 2, 3, 5, 5],
        [33, 1, 5, 5, 2, 3, 4, 5],
        [35, 1, 4, 5, 2, 3, 5, 4],
        [32, 1, 5, 5, 2, 3, 5, 5],
        [36, 1, 5, 5, 2, 2, 4, 5],
    ],
    "y": [0]*10 + [1]*10 + [2]*10
}


def build_pcos_model() -> Pipeline:
    """
    Train a logistic regression PCOS risk classifier.
    Returns a fitted sklearn Pipeline.
    """
    X = np.array(TRAINING_DATA["X"])
    y = np.array(TRAINING_DATA["y"])

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=42
        ))
    ])
    pipeline.fit(X, y)
    return pipeline


# Train model at import time (fast with small dataset)
_PCOS_MODEL = build_pcos_model()


def predict_pcos_risk(
    weight: float,
    height: float,
    cycle_irregular: int,      # 0=no, 1=yes
    acne_score: int,           # 0-5
    fatigue_score: int,        # 0-5
    hair_thinning: int,        # 0=none, 1=mild, 2=significant
    weight_gain: int,          # 0=none, 1=mild, 2=significant, 3=severe
    mood_swings: int,          # 0-5
    cramp_severity: int,       # 0-5
) -> dict:
    """
    Predict PCOS risk given symptom inputs.
    Returns risk percentage, category, and recommendations.
    """
    # Calculate BMI
    height_m = height / 100
    bmi = weight / (height_m ** 2)

    features = np.array([[
        bmi,
        cycle_irregular,
        acne_score,
        fatigue_score,
        hair_thinning,
        weight_gain,
        mood_swings,
        cramp_severity
    ]])

    # Get probabilities for each class
    proba = _PCOS_MODEL.predict_proba(features)[0]
    predicted_class = int(np.argmax(proba))

    # Convert to risk percentage (weighted sum)
    risk_score = (proba[0] * 15 + proba[1] * 55 + proba[2] * 90)
    risk_pct = round(min(95, max(5, risk_score)), 1)

    risk_map = {0: "Low", 1: "Moderate", 2: "High"}
    color_map = {0: "#10b981", 1: "#f59e0b", 2: "#ef4444"}
    category = risk_map[predicted_class]
    color = color_map[predicted_class]

    recommendations = _get_pcos_recommendations(category, bmi, cycle_irregular)

    return {
        "risk_percentage": risk_pct,
        "risk_category": category,
        "color": color,
        "bmi": round(bmi, 1),
        "class_probabilities": {
            "low": round(proba[0] * 100, 1),
            "moderate": round(proba[1] * 100, 1),
            "high": round(proba[2] * 100, 1),
        },
        "recommendations": recommendations,
        "disclaimer": "This is an educational screening tool only. Please consult a gynecologist or endocrinologist for diagnosis.",
    }


def _get_pcos_recommendations(category: str, bmi: float, irregular: int) -> list:
    """Return lifestyle recommendations based on risk level."""
    base = [
        "Track your cycle consistently for 3+ months",
        "Prioritize quality sleep (7-9 hours)",
        "Manage stress through mindfulness or yoga",
    ]
    if category == "Low":
        return base + [
            "Maintain your current healthy lifestyle",
            "Annual gynecological checkups are sufficient",
        ]
    elif category == "Moderate":
        return base + [
            "Consider a low-glycemic diet to support insulin sensitivity",
            "Include anti-inflammatory foods (omega-3s, leafy greens)",
            "Discuss symptoms with your gynecologist at your next visit",
            "Regular moderate exercise (150 min/week) supports hormonal balance",
        ]
    else:
        return base + [
            "Schedule an appointment with a gynecologist or endocrinologist",
            "Ask about hormonal testing (FSH, LH, testosterone, insulin)",
            "Consider a low-GI diet — it significantly helps PCOS symptoms",
            "Regular strength training improves insulin resistance",
            "Inositol supplements may help (ask your doctor first)",
        ]
