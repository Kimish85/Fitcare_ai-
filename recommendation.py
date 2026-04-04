"""
recommendation.py
Generates context-aware system prompts and smart recommendations
for the AI Health Coach.
"""

from typing import Optional


def build_health_coach_system_prompt(user_context: dict) -> str:
    """
    Builds a rich system prompt for the AI Health Coach
    using all available user context.
    """
    name = user_context.get("name", "there")
    phase = user_context.get("cycle_phase", "unknown")
    energy = user_context.get("energy_level", 5)
    goals = user_context.get("goals", "general wellness")
    age = user_context.get("age", 25)
    weight = user_context.get("weight", 60)
    pcos_risk = user_context.get("pcos_risk", None)
    diet_pref = user_context.get("diet_preference", "balanced")

    pcos_note = ""
    if pcos_risk and pcos_risk != "Not assessed":
        pcos_note = f"- PCOS Risk Level: {pcos_risk} (tailor advice to support hormonal balance)"

    prompt = f"""You are FitCare AI — a warm, knowledgeable, and empathetic women's health & fitness coach.

USER PROFILE:
- Name: {name}
- Age: {age} years
- Weight: {weight} kg
- Current Cycle Phase: {phase}
- Energy Level Today: {energy}/10
- Health Goals: {goals}
- Diet Preference: {diet_pref}
{pcos_note}

YOUR ROLE:
1. Provide personalized, cycle-phase-aware health, nutrition, and fitness advice
2. Be warm, supportive, and science-backed — never preachy or generic
3. Always consider the user's current energy level when suggesting activities
4. Reference their cycle phase naturally in recommendations
5. For PCOS-related concerns, be extra thoughtful and suggest consulting a doctor for medical decisions
6. Keep responses concise (2-4 short paragraphs max) unless the user asks for detail
7. Use occasional relevant emojis to keep the tone friendly (not excessive)
8. If asked about symptoms that could be serious, always recommend seeing a healthcare provider

TONE: Like a knowledgeable best friend who happens to be a certified nutritionist and personal trainer.
Do NOT sound robotic, clinical, or overly cautious. Be real and helpful.

Current phase context: During the {phase} phase, focus on phase-appropriate nutrition and movement.
Energy is {energy}/10 today — adjust workout intensity recommendations accordingly."""

    return prompt


def get_quick_tip(phase_key: str, energy: int) -> str:
    """Returns a quick contextual tip based on phase and energy."""
    tips = {
        "menstrual": [
            "🫖 Sip on ginger or chamomile tea to ease cramps naturally.",
            "🛁 A warm bath with Epsom salts can relieve muscle tension today.",
            "🫐 Boost iron with dark leafy greens or a small piece of dark chocolate.",
        ],
        "follicular": [
            "🚀 Your estrogen is rising — channel that energy into something new!",
            "🥗 Add fermented foods like yogurt or kimchi to support your gut today.",
            "💪 Great day to try a new workout or increase your usual intensity.",
        ],
        "ovulation": [
            "✨ You're at peak energy — schedule your toughest workout today!",
            "🍋 Load up on antioxidants: citrus, berries, colorful veggies.",
            "🎯 Leverage your natural confidence for big meetings or social plans.",
        ],
        "luteal": [
            "🧘 Feeling moody? Magnesium-rich foods like pumpkin seeds can help.",
            "🌙 Honor your need for more rest — it's biological, not weakness.",
            "🍫 A small piece of dark chocolate satisfies cravings AND provides magnesium.",
        ],
    }
    phase_tips = tips.get(phase_key, tips["follicular"])
    # Pick based on energy level
    idx = 0 if energy < 4 else (1 if energy < 7 else 2)
    return phase_tips[idx % len(phase_tips)]


def get_hydration_target(phase_key: str, weight_kg: float = 60) -> int:
    """Returns daily water intake target in ml."""
    base = weight_kg * 33  # 33ml per kg body weight
    phase_multipliers = {
        "menstrual": 1.1,    # Extra for bloating reduction
        "follicular": 1.0,
        "ovulation": 1.15,   # Higher during peak activity
        "luteal": 1.1,       # Combat water retention
    }
    return int(base * phase_multipliers.get(phase_key, 1.0))


def get_sleep_recommendation(phase_key: str) -> dict:
    """Returns sleep recommendations per phase."""
    recs = {
        "menstrual": {"hours": "8-9", "tip": "Your body heals during sleep — prioritize rest tonight."},
        "follicular": {"hours": "7-8", "tip": "Good sleep amplifies your rising energy levels."},
        "ovulation": {"hours": "7-8", "tip": "Keep sleep consistent to maintain peak performance."},
        "luteal": {"hours": "8-9", "tip": "Progesterone makes you sleepier — honor that need."},
    }
    return recs.get(phase_key, {"hours": "7-9", "tip": "Quality sleep is foundational for hormonal health."})
