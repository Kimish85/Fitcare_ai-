"""
cycle_logic.py
Handles menstrual cycle phase detection and date calculations.
"""

from datetime import date, datetime, timedelta
from typing import Dict, Any


CYCLE_PHASES = {
    "menstrual": {
        "name": "Menstrual",
        "days": (1, 5),
        "emoji": "🌑",
        "color": "#e74c8b",
        "description": "Your body is shedding the uterine lining. Rest and gentle movement are key.",
    },
    "follicular": {
        "name": "Follicular",
        "days": (6, 13),
        "emoji": "🌒",
        "color": "#f59e0b",
        "description": "Estrogen rises, energy increases. Great time to start new goals.",
    },
    "ovulation": {
        "name": "Ovulation",
        "days": (14, 16),
        "emoji": "🌕",
        "color": "#10b981",
        "description": "Peak energy and confidence. You're at your most magnetic!",
    },
    "luteal": {
        "name": "Luteal",
        "days": (17, 28),
        "emoji": "🌘",
        "color": "#8b5cf6",
        "description": "Progesterone rises. Focus on self-care and winding down.",
    },
}

PHASE_DIET = {
    "menstrual": {
        "focus": "Iron-rich & anti-inflammatory",
        "foods": ["Dark leafy greens", "Lentils", "Dark chocolate", "Ginger tea", "Salmon", "Beets"],
        "avoid": ["Caffeine excess", "Alcohol", "Salty foods"],
        "meals": {
            "breakfast": "Oatmeal with banana & flaxseeds (320 kcal)",
            "lunch": "Lentil soup with spinach & whole grain bread (450 kcal)",
            "snack": "Dark chocolate & almonds (180 kcal)",
            "dinner": "Baked salmon with roasted beets & quinoa (520 kcal)",
        },
        "calories": 1470,
        "macros": {"protein": 85, "carbs": 165, "fat": 52},
    },
    "follicular": {
        "focus": "Light & energizing",
        "foods": ["Eggs", "Fermented foods", "Broccoli", "Avocado", "Seeds", "Berries"],
        "avoid": ["Heavy processed foods"],
        "meals": {
            "breakfast": "Scrambled eggs with avocado toast & berries (380 kcal)",
            "lunch": "Quinoa bowl with roasted veggies & tahini (490 kcal)",
            "snack": "Greek yogurt with pumpkin seeds (160 kcal)",
            "dinner": "Stir-fried tofu with broccoli & brown rice (480 kcal)",
        },
        "calories": 1510,
        "macros": {"protein": 90, "carbs": 170, "fat": 58},
    },
    "ovulation": {
        "focus": "Antioxidant-rich & light",
        "foods": ["Colorful veggies", "Lean protein", "Flaxseeds", "Leafy greens", "Berries", "Citrus"],
        "avoid": ["Heavy meals before exercise"],
        "meals": {
            "breakfast": "Smoothie bowl with spinach, mango & chia seeds (340 kcal)",
            "lunch": "Grilled chicken salad with citrus dressing (420 kcal)",
            "snack": "Hummus with rainbow veggie sticks (150 kcal)",
            "dinner": "Turkey stir-fry with bell peppers & wild rice (510 kcal)",
        },
        "calories": 1420,
        "macros": {"protein": 100, "carbs": 155, "fat": 45},
    },
    "luteal": {
        "focus": "Magnesium & B6 rich (reduce PMS)",
        "foods": ["Pumpkin seeds", "Sweet potato", "Bananas", "Chamomile tea", "Chickpeas", "Whole grains"],
        "avoid": ["Sugar spikes", "Caffeine", "Processed snacks"],
        "meals": {
            "breakfast": "Banana oat pancakes with almond butter (410 kcal)",
            "lunch": "Sweet potato & chickpea curry with brown rice (520 kcal)",
            "snack": "Pumpkin seeds & a banana (200 kcal)",
            "dinner": "Baked chicken thighs with roasted squash (490 kcal)",
        },
        "calories": 1620,
        "macros": {"protein": 88, "carbs": 195, "fat": 60},
    },
}

PHASE_WORKOUT = {
    "menstrual": {
        "focus": "Gentle & restorative",
        "intensity": "Low",
        "exercises": [
            {"name": "Gentle Yoga Flow", "duration": "20 min", "type": "flexibility", "done": False},
            {"name": "Walking", "duration": "25 min", "type": "cardio", "done": False},
            {"name": "Breathing Exercises", "duration": "10 min", "type": "mindfulness", "done": False},
            {"name": "Foam Rolling", "duration": "15 min", "type": "recovery", "done": False},
        ],
    },
    "follicular": {
        "focus": "Build strength & cardio",
        "intensity": "Moderate-High",
        "exercises": [
            {"name": "HIIT Cardio", "duration": "30 min", "type": "cardio", "done": False},
            {"name": "Upper Body Strength", "duration": "25 min", "type": "strength", "done": False},
            {"name": "Core Circuit", "duration": "15 min", "type": "strength", "done": False},
            {"name": "Cool Down Stretch", "duration": "10 min", "type": "flexibility", "done": False},
        ],
    },
    "ovulation": {
        "focus": "Peak performance",
        "intensity": "High",
        "exercises": [
            {"name": "Running / Sprint Intervals", "duration": "35 min", "type": "cardio", "done": False},
            {"name": "Full Body Strength", "duration": "30 min", "type": "strength", "done": False},
            {"name": "Plyometrics", "duration": "20 min", "type": "power", "done": False},
            {"name": "Dynamic Stretching", "duration": "10 min", "type": "flexibility", "done": False},
        ],
    },
    "luteal": {
        "focus": "Moderate & mood-boosting",
        "intensity": "Moderate",
        "exercises": [
            {"name": "Pilates", "duration": "30 min", "type": "strength", "done": False},
            {"name": "Power Walk", "duration": "30 min", "type": "cardio", "done": False},
            {"name": "Yin Yoga", "duration": "20 min", "type": "flexibility", "done": False},
            {"name": "Meditation", "duration": "10 min", "type": "mindfulness", "done": False},
        ],
    },
}


def get_cycle_phase(last_period_date: date, cycle_length: int = 28) -> Dict[str, Any]:
    """
    Given the last period start date, compute current cycle day and phase from today's date.
    Phases: days 1–5 menstrual, 6–13 follicular, 14–16 ovulation, 17+ luteal (through cycle_length).
    """
    if isinstance(last_period_date, datetime):
        last_period_date = last_period_date.date()

    today = datetime.today().date()
    days_passed = (today - last_period_date).days

    if days_passed < 0:
        days_passed = 0

    cycle_day = (days_passed % cycle_length) + 1

    if 1 <= cycle_day <= 5:
        phase_key = "menstrual"
    elif 6 <= cycle_day <= 13:
        phase_key = "follicular"
    elif 14 <= cycle_day <= 16:
        phase_key = "ovulation"
    else:
        phase_key = "luteal"

    phase_info = CYCLE_PHASES[phase_key]
    start_day, end_day = phase_info["days"]
    if phase_key == "luteal":
        end_day = cycle_length

    phase_duration = end_day - start_day + 1
    day_in_phase = cycle_day - start_day + 1
    phase_progress = min(100, int((day_in_phase / phase_duration) * 100))
    cycle_progress = int((cycle_day / cycle_length) * 100)

    # Next phase
    next_phase_map = {
        "menstrual": "follicular",
        "follicular": "ovulation",
        "ovulation": "luteal",
        "luteal": "menstrual",
    }
    next_phase_key = next_phase_map[phase_key]
    days_to_next = max(0, end_day - cycle_day + 1)

    days_to_next_period = cycle_length - cycle_day + 1

    return {
        "phase_key": phase_key,
        "phase_name": phase_info["name"],
        "emoji": phase_info["emoji"],
        "color": phase_info["color"],
        "description": phase_info["description"],
        "cycle_day": cycle_day,
        "cycle_length": cycle_length,
        "cycle_progress": cycle_progress,
        "phase_progress": phase_progress,
        "days_to_next": days_to_next,
        "days_to_next_period": days_to_next_period,
        "next_phase": CYCLE_PHASES[next_phase_key]["name"],
        "diet": PHASE_DIET[phase_key],
        "workout": PHASE_WORKOUT[phase_key],
    }
