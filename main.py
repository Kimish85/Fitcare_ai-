"""
main.py — FitCare AI FastAPI Backend
Provides REST endpoints for PCOS prediction, diet plans, workouts, and AI chat.

Run with: uvicorn backend.main:app --reload --port 8000
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
from datetime import date

from models import predict_pcos_risk
from cycle_logic import get_cycle_phase, PHASE_DIET, PHASE_WORKOUT
from recommendation import build_health_coach_system_prompt

app = FastAPI(
    title="FitCare AI API",
    description="Backend API for FitCare AI — Intelligent Health & Fitness Assistant",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response Models ────────────────────────────────────────────────

class PCOSInput(BaseModel):
    weight: float = Field(..., ge=30, le=200, description="Weight in kg")
    height: float = Field(..., ge=100, le=250, description="Height in cm")
    cycle_irregular: int = Field(..., ge=0, le=1)
    acne_score: int = Field(..., ge=0, le=5)
    fatigue_score: int = Field(..., ge=0, le=5)
    hair_thinning: int = Field(..., ge=0, le=2)
    weight_gain: int = Field(..., ge=0, le=3)
    mood_swings: int = Field(..., ge=0, le=5)
    cramp_severity: int = Field(..., ge=0, le=5)


class DietRequest(BaseModel):
    phase_key: str = Field(default="follicular")
    calories_target: Optional[int] = None


class WorkoutRequest(BaseModel):
    phase_key: str = Field(default="follicular")
    energy_level: int = Field(default=5, ge=1, le=10)


class ChatMessage(BaseModel):
    message: str
    user_context: dict = {}
    conversation_history: list = []
    api_key: Optional[str] = None


class CycleRequest(BaseModel):
    last_period_date: str  # YYYY-MM-DD format
    cycle_length: int = Field(default=28, ge=21, le=35)


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "FitCare AI API is running 💪", "version": "1.0.0"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict-pcos")
def predict_pcos(data: PCOSInput):
    """
    Predict PCOS risk using ML model.
    Returns risk percentage, category, and recommendations.
    """
    try:
        result = predict_pcos_risk(
            weight=data.weight,
            height=data.height,
            cycle_irregular=data.cycle_irregular,
            acne_score=data.acne_score,
            fatigue_score=data.fatigue_score,
            hair_thinning=data.hair_thinning,
            weight_gain=data.weight_gain,
            mood_swings=data.mood_swings,
            cramp_severity=data.cramp_severity,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/get-diet-plan")
def get_diet_plan(data: DietRequest):
    """Returns phase-appropriate diet plan with meals and macros."""
    phase = data.phase_key if data.phase_key in PHASE_DIET else "follicular"
    plan = PHASE_DIET[phase].copy()
    return {"phase": phase, "plan": plan}


@app.post("/get-workout")
def get_workout(data: WorkoutRequest):
    """Returns phase-appropriate workout plan adjusted for energy level."""
    phase = data.phase_key if data.phase_key in PHASE_WORKOUT else "follicular"
    workout = PHASE_WORKOUT[phase].copy()

    # Adjust intensity based on energy
    if data.energy_level <= 3:
        workout["note"] = "⚡ Low energy detected — consider doing just 1-2 lighter exercises today."
    elif data.energy_level >= 8:
        workout["note"] = "🔥 High energy! Push yourself today — great time for extra sets."
    else:
        workout["note"] = "💪 Good energy level. Stick to your planned workout."

    return {"phase": phase, "energy_level": data.energy_level, "workout": workout}


@app.post("/cycle-info")
def get_cycle_info(data: CycleRequest):
    """Returns current cycle phase and associated recommendations."""
    try:
        last_date = date.fromisoformat(data.last_period_date)
        result = get_cycle_phase(last_date, data.cycle_length)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid date format: {e}")


@app.post("/chat")
async def chat(data: ChatMessage):
    """
    AI Health Coach chat endpoint.
    Proxies to OpenAI/Gemini API with prompt engineering.
    Requires user to provide their API key.
    """
    if not data.api_key:
        # Return a helpful mock response when no API key provided
        return {
            "reply": (
                "👋 Hi! I'm FitCare AI. To unlock my full AI capabilities, "
                "please enter your OpenAI API key in the sidebar settings. "
                "Without it, I can still show you cycle-based recommendations, "
                "diet plans, and workout suggestions throughout the app!"
            ),
            "source": "mock"
        }

    try:
        import openai
        client = openai.OpenAI(api_key=data.api_key)

        system_prompt = build_health_coach_system_prompt(data.user_context)

        messages = [{"role": "system", "content": system_prompt}]
        for msg in data.conversation_history[-10:]:  # last 10 messages for context
            messages.append(msg)
        messages.append({"role": "user", "content": data.message})

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.7,
            max_tokens=500,
        )
        reply = response.choices[0].message.content
        return {"reply": reply, "source": "openai"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI API error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
