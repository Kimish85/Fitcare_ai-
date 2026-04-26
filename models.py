"""
models.py
ML models for FitCare AI.
Primary model: PCOD Risk Predictor using logistic regression
with synthetic training data based on clinical literature.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ─── Synthetic Training Data ──────────────────────────────────────────────────
# Features: [bmi, cycle_irregular, acne_score, fatigue_score,
#            hair_thinning, weight_gain, mood_swings, cramp_severity]
# Labels: 0=Low risk, 1=Moderate risk, 2=High risk

TRAINING_DATA = {
    "X": [
        # Low risk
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

        # Moderate risk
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

        # High risk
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


def build_pcod_model() -> Pipeline:
    """Train PCOD risk model"""
    X = np.array(TRAINING_DATA["X"])
    y = np.array(TRAINING_DATA["y"])

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42))
    ])

    pipeline.fit(X, y)
    return pipeline


# Train model
_PCOD_MODEL = build_pcod_model()


def predict_pcod_risk(
    weight: float,
    height: float,
    cycle_irregular: int,
    acne_score: int,
    fatigue_score: int,
    hair_thinning: int,
    weight_gain: int,
    mood_swings: int,
    cramp_severity: int,
) -> dict:
    """Predict PCOD risk"""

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

    proba = _PCOD_MODEL.predict_proba(features)[0]
    predicted_class = int(np.argmax(proba))

    risk_score = (proba[0] * 15 + proba[1] * 55 + proba[2] * 90)
    risk_pct = round(min(95, max(5, risk_score)), 1)

    risk_map = {0: "Low", 1: "Moderate", 2: "High"}
    color_map = {0: "#10b981", 1: "#f59e0b", 2: "#ef4444"}

    category = risk_map[predicted_class]
    color = color_map[predicted_class]

    recommendations = _get_pcod_recommendations(category, bmi, cycle_irregular)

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
        "disclaimer": "This is an educational screening tool only. Please consult a doctor for proper diagnosis.",
    }


def _get_pcod_recommendations(category: str, bmi: float, irregular: int) -> list:
    base = [
        "Track your cycle consistently",
        "Get 7–9 hours of sleep",
        "Manage stress through yoga or meditation",
    ]

    if category == "Low":
        return base + [
            "Maintain your current healthy lifestyle",
        ]
    elif category == "Moderate":
        return base + [
            "Follow a low-glycemic diet",
            "Exercise regularly (150 min/week)",
            "Consult a doctor if symptoms persist",
        ]
    else:
        return base + [
            "Consult a gynecologist immediately",
            "Get hormonal tests done",
            "Follow a structured diet & workout plan",
        ]