# 💜 FitCare AI — Intelligent Health & Fitness Assistant

A modern, AI-powered women's health & fitness dashboard built with Streamlit, FastAPI, and OpenAI.

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd fitcare
pip install -r requirements.txt
```

### 2. Run the FastAPI Backend (optional — app works without it)

```bash
# From the fitcare/ directory
uvicorn backend.main:app --reload --port 8000
```

### 3. Run the Streamlit Frontend

```bash
# From the fitcare/ directory
streamlit run frontend/app.py
```

The app opens at **http://localhost:8501**

---

## 🔑 AI Chat Setup

1. Get an OpenAI API key from https://platform.openai.com
2. In the app, expand **🔑 OpenAI API Key** in the sidebar
3. Paste your key — it's stored in session state only (never saved to disk)

---

## 📁 Project Structure

```
fitcare/
├── frontend/
│   ├── app.py                  # Main Streamlit application
│   └── .streamlit/
│       └── config.toml         # Theme configuration
├── backend/
│   ├── main.py                 # FastAPI REST API
│   ├── models.py               # ML models (PCOS predictor)
│   └── __init__.py
├── utils/
│   ├── cycle_logic.py          # Cycle phase detection & recommendations
│   ├── recommendation.py       # AI prompt engineering & tips
│   └── __init__.py
├── requirements.txt
└── README.md
```

---

## ✨ Features

| Feature | Description |
|---|---|
| 🏠 **Dashboard** | Stats cards, progress bars, 14-day trends |
| 🌙 **Cycle Tracker** | Phase detection, visual cycle wheel, phase-specific advice |
| 🥗 **Diet Planner** | Phase-aware meal plans with macros & hydration targets |
| 🏋️ **Workout Planner** | Interactive checklist, energy-adaptive workouts |
| ⚕️ **PCOS Risk** | ML-powered risk assessment with gauge & recommendations |
| 🧠 **AI Coach** | GPT-4o-mini chatbot with cycle-phase context |
| 📈 **Analytics** | Plotly charts — weight trend, energy, radar, cycle map |
| ⚙️ **Profile** | BMI calculator, personalization settings |

---

## 🌐 Deployment

### Streamlit Cloud

1. Push to GitHub
2. Connect at https://share.streamlit.io
3. Set `frontend/app.py` as the main file
4. Add `OPENAI_API_KEY` in Streamlit secrets (optional)

### FastAPI on Render/Railway

1. Set start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
2. Update `API_BASE` in `frontend/app.py` to your deployed URL

---

## ⚠️ Disclaimer

FitCare AI is an educational tool only. The PCOS risk predictor is not a medical diagnostic tool.
Always consult qualified healthcare professionals for medical advice.

---

Built with 💜 using Streamlit · FastAPI · OpenAI · Scikit-learn · Plotly
