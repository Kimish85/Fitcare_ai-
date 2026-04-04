"""
app.py — FitCare AI Streamlit Frontend
A modern, dashboard-style health & fitness assistant for women.

Run with: streamlit run frontend/app.py
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import requests
import json
from datetime import date, timedelta, datetime
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cycle_logic import get_cycle_phase, CYCLE_PHASES
from recommendation import get_quick_tip, get_hydration_target, get_sleep_recommendation
from models import predict_pcos_risk
def render_progress_bar(value, max_value, color, label):
    percent = min(value / max_value, 1.0)

    st.markdown(f"""
    <div style="margin-bottom:10px;">
        <div style="display:flex;justify-content:space-between;font-size:0.8rem;">
            <span style="color:#8888aa">{label}</span>
            <span style="font-weight:600">{int(value)}/{int(max_value)}</span>
        </div>
        <div style="background:#1e1e2a;border-radius:8px;height:8px;">
            <div style="width:{percent*100}%;background:{color};
                        height:100%;border-radius:8px;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)
# ─── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="FitCare AI",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://localhost:8000"

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Playfair+Display:ital,wght@0,700;1,600&display=swap');

/* ── Root variables ── */
:root {
    --bg: #0f0f17;
    --bg2: #16161f;
    --bg3: #1e1e2a;
    --card: #1a1a26;
    --card2: #22223a;
    --border: rgba(255,255,255,0.08);
    --text: #e8e8f0;
    --muted: #8888aa;
    --accent: #c084fc;
    --accent2: #f472b6;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --blue: #60a5fa;
}

/* ── Global reset ── */
.stApp { background: var(--bg); font-family: 'DM Sans', sans-serif; color: var(--text); }
.main .block-container { padding: 1.5rem 2rem; max-width: 1400px; }
h1,h2,h3,h4 { font-family: 'DM Sans', sans-serif; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg2) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stRadio > label { color: var(--muted) !important; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; }
[data-testid="stSidebar"] .stRadio [data-testid="stMarkdownContainer"] p { color: var(--text); }

/* ── Cards ── */
.fit-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s;
}
.fit-card:hover { border-color: rgba(192, 132, 252, 0.3); }

.stat-card {
    background: linear-gradient(135deg, var(--card) 0%, var(--card2) 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.2rem;
    text-align: center;
    height: 130px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    position: relative;
    overflow: hidden;
}
.stat-card::before {
    content: '';
    position: absolute;
    top: -30px; right: -30px;
    width: 80px; height: 80px;
    border-radius: 50%;
    opacity: 0.07;
}

/* ── KPI Cards ── */
.kpi-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.1rem 1.1rem;
    text-align: center;
    min-height: 110px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.kpi-value {
    font-size: 1.7rem;
    font-weight: 900;
    line-height: 1.05;
}
.kpi-label {
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 0.45rem;
    font-weight: 600;
    letter-spacing: 0.01em;
}

/* ── Typography ── */
.page-title {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #c084fc, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.25rem;
}
.page-subtitle { color: var(--muted); font-size: 0.9rem; margin-bottom: 1.5rem; }
.section-title { font-size: 1.1rem; font-weight: 600; color: var(--text); margin-bottom: 0.75rem; }
.stat-number { font-size: 1.8rem; font-weight: 700; line-height: 1; }
.stat-label { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; margin-top: 0.25rem; }
.stat-unit { font-size: 0.85rem; color: var(--muted); }

/* ── Phase badge ── */
.phase-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 14px;
    border-radius: 100px;
    font-size: 0.85rem;
    font-weight: 600;
    border: 1px solid;
}

/* ── Progress bar override ── */
.stProgress > div > div { border-radius: 8px; }
.stProgress > div { background: var(--bg3); border-radius: 8px; }

/* ── Risk meter ── */
.risk-meter {
    height: 12px;
    border-radius: 8px;
    background: linear-gradient(90deg, #34d399 0%, #fbbf24 50%, #f87171 100%);
    position: relative;
    margin: 0.5rem 0;
}
.risk-needle {
    position: absolute;
    top: -4px;
    width: 6px;
    height: 20px;
    background: white;
    border-radius: 3px;
    transform: translateX(-50%);
    box-shadow: 0 2px 8px rgba(0,0,0,0.5);
}

/* ── Chat UI ── */
.chat-container {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    max-height: 420px;
    overflow-y: auto;
}
.chat-msg-user {
    background: linear-gradient(135deg, #7c3aed, #a855f7);
    color: white;
    padding: 10px 16px;
    border-radius: 18px 18px 4px 18px;
    margin: 8px 0 8px 20%;
    font-size: 0.9rem;
    line-height: 1.5;
}
.chat-msg-ai {
    background: var(--bg3);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 10px 16px;
    border-radius: 18px 18px 18px 4px;
    margin: 8px 20% 8px 0;
    font-size: 0.9rem;
    line-height: 1.5;
}
.chat-avatar { font-size: 1.2rem; margin-bottom: 4px; }

/* ── Meal card ── */
.meal-card {
    background: var(--bg3);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 0.75rem;
}
.meal-time { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.1em; color: var(--accent); font-weight: 600; }
.meal-name { font-size: 0.95rem; font-weight: 500; margin-top: 0.25rem; }
.meal-calories { font-size: 0.8rem; color: var(--muted); margin-top: 0.25rem; }

/* ── Exercise card ── */
.exercise-item {
    background: var(--bg3);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
    display: flex;
    align-items: center;
    gap: 12px;
    transition: border-color 0.2s;
}
.exercise-item.done { border-color: var(--green); opacity: 0.7; }
.exercise-badge {
    padding: 3px 10px;
    border-radius: 100px;
    font-size: 0.7rem;
    font-weight: 600;
    background: rgba(192,132,252,0.15);
    color: var(--accent);
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg2);
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
    border: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: var(--muted);
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: var(--card2) !important;
    color: var(--text) !important;
}

/* ── Inputs ── */
.stSlider [data-baseweb="slider"] { color: var(--accent); }
[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input, textarea {
    background: var(--bg3) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 10px !important;
}
.stSelectbox [data-baseweb="select"] { background: var(--bg3) !important; border-color: var(--border) !important; }
.stDateInput input { background: var(--bg3) !important; border-color: var(--border) !important; color: var(--text) !important; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #a855f7) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.2rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* ── Metric ── */
[data-testid="stMetric"] { background: var(--card); border-radius: 12px; padding: 0.75rem 1rem; border: 1px solid var(--border); }

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }

/* ── Checkboxes ── */
.stCheckbox [data-baseweb="checkbox"] span { border-color: var(--accent) !important; }
</style>
""", unsafe_allow_html=True)


# ─── Session State Init ────────────────────────────────────────────────────────

def init_session():
    defaults = {
        "name": "Alex",
        "age": 27,
        "weight": 62.0,
        "height": 165.0,
        "goals": "Hormonal balance, weight management, energy",
        "diet_preference": "balanced",
        "last_period": date.today() - timedelta(days=10),
        "cycle_length": 28,
        "energy_level": 6,
        "steps": 7240,
        "calories_burned": 1820,
        "hydration_ml": 1400,
        "api_key": "",
        "chat_history": [],
        "workout_done": {},
        "pcos_result": None,
        "weight_log": [],
        "energy_log": [],
        "nav": "🏠 Dashboard",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Generate sample analytics data
    if not st.session_state.weight_log:
        today = date.today()
        wts = [62 + np.random.uniform(-0.5, 0.5) for _ in range(14)]
        engs = [np.random.randint(4, 9) for _ in range(14)]
        st.session_state.weight_log = [
            {"date": str(today - timedelta(days=13-i)), "weight": round(wts[i], 1)}
            for i in range(14)
        ]
        st.session_state.energy_log = [
            {"date": str(today - timedelta(days=13-i)), "energy": engs[i]}
            for i in range(14)
        ]


init_session()
if "daily_data" not in st.session_state:
    import pandas as pd
    from datetime import date, timedelta
    import random

    today = date.today()
    dates = [today - timedelta(days=13 - i) for i in range(14)]

    st.session_state.daily_data = pd.DataFrame({
        "date": dates,
        "steps": [random.randint(4000, 10000) for _ in range(14)],
        "calories": [random.randint(1500, 2500) for _ in range(14)],
        "water": [round(random.uniform(1.5, 3.5), 1) for _ in range(14)],
        "energy": [random.randint(4, 9) for _ in range(14)]
    })

# Compute cycle info
cycle_info = get_cycle_phase(st.session_state.last_period, st.session_state.cycle_length)
phase_key = cycle_info["phase_key"]
phase_name = cycle_info["phase_name"]
phase_color = cycle_info["color"]


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    # Logo
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 1.5rem;'>
        <div style='font-size:2.5rem'>💜</div>
        <div style='font-family: Playfair Display, serif; font-size:1.4rem; font-weight:700;
                    background: linear-gradient(135deg,#c084fc,#f472b6);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
            FitCare AI
        </div>
        <div style='font-size:0.75rem; color:#8888aa; margin-top:2px;'>Your Intelligent Health Coach</div>
    </div>
    """, unsafe_allow_html=True)

    # Current phase indicator
    st.markdown(f"""
    <div style='background:{phase_color}18; border:1px solid {phase_color}44; border-radius:12px;
                padding:0.75rem 1rem; margin-bottom:1.2rem; text-align:center;'>
        <div style='font-size:1.5rem'>{cycle_info["emoji"]}</div>
        <div style='font-size:0.8rem; font-weight:600; color:{phase_color}'>{phase_name} Phase</div>
        <div style='font-size:0.7rem; color:#8888aa'>Day {cycle_info["cycle_day"]} of {st.session_state.cycle_length}</div>
    </div>
    """, unsafe_allow_html=True)

    # Navigation
    nav_options = ["🏠 Dashboard", "🌙 Cycle Tracker", "🥗 Diet Planner",
                   "🏋️ Workout Planner", "⚕️ PCOS Risk", "🧠 AI Coach", "⚙️ Profile"]
    nav = st.radio("Navigation", nav_options, index=nav_options.index(st.session_state.nav),
                   label_visibility="collapsed")
    st.session_state.nav = nav

    st.markdown("---")

    # Quick stats
    st.markdown("<div style='font-size:0.7rem;color:#8888aa;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem'>Today's Snapshot</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='display:flex;flex-direction:column;gap:6px;font-size:0.85rem;'>
        <div style='display:flex;justify-content:space-between'>
            <span style='color:#8888aa'>👟 Steps</span>
            <span style='font-weight:600'>{st.session_state.steps:,}</span>
        </div>
        <div style='display:flex;justify-content:space-between'>
            <span style='color:#8888aa'>🔥 Calories</span>
            <span style='font-weight:600'>{st.session_state.calories_burned} kcal</span>
        </div>
        <div style='display:flex;justify-content:space-between'>
            <span style='color:#8888aa'>💧 Water</span>
            <span style='font-weight:600'>{st.session_state.hydration_ml} ml</span>
        </div>
        <div style='display:flex;justify-content:space-between'>
            <span style='color:#8888aa'>⚡ Energy</span>
            <span style='font-weight:600'>{st.session_state.energy_level}/10</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # API Key input
    with st.expander("🔑 OpenAI API Key"):
        api_key = st.text_input("API Key", value=st.session_state.api_key,
                                type="password", label_visibility="collapsed",
                                placeholder="sk-...")
        st.session_state.api_key = api_key
        if api_key:
            st.success("✓ Key saved")
        else:
            st.caption("Add key to enable AI chat")


# ─── Helper functions ──────────────────────────────────────────────────────────

def generate_dummy_data(days: int = 14):
    import pandas as pd
    from datetime import date, timedelta
    import random

    end_date = date.today()
    start_date = end_date - timedelta(days=days - 1)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")

    steps = []
    calories = []
    water = []
    energy = []

    for i in range(days):
        steps.append(random.randint(4000, 10000))
        calories.append(random.randint(1500, 2500))
        water.append(round(random.uniform(1.5, 3.5), 1))
        energy.append(random.randint(4, 9))

    return pd.DataFrame({
        "date": dates,
        "steps": steps,
        "calories": calories,
        "water": water,
        "energy": energy
    })

def update_data(new_steps: int, new_calories: int, new_water: float, new_energy: float) -> None:
    if "daily_data" not in st.session_state or st.session_state.daily_data.empty:
        st.session_state.daily_data = generate_dummy_data(14)

    df = st.session_state.daily_data.copy()
    today = date.today()

    new_row = {
        "date": today,
        "steps": int(new_steps),
        "calories": int(new_calories),
        "water": float(new_water),
        "energy": float(new_energy),
    }

    if (df["date"] == today).any():
        df.loc[df["date"] == today, ["steps", "calories", "water", "energy"]] = [
            new_row["steps"],
            new_row["calories"],
            new_row["water"],
            new_row["energy"],
        ]
    else:
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    df["date"] = pd.to_datetime(df["date"]).dt.date
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").tail(14).reset_index(drop=True)
    st.session_state.daily_data = df

def plot_trends(df: pd.DataFrame) -> go.Figure:
    if df is None or df.empty:
        df = generate_dummy_data(14)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["steps"],
            mode="lines+markers",
            name="Steps",
            line=dict(width=3, color="#4FC3F7"),
            marker=dict(size=7),
            hovertemplate="Date: %{x}<br>Steps: %{y}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["calories"],
            mode="lines+markers",
            name="Calories",
            line=dict(width=3, color="#FF8A65"),
            marker=dict(size=7),
            hovertemplate="Date: %{x}<br>Calories: %{y}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["water"],
            mode="lines+markers",
            name="Water (L)",
            line=dict(width=3, color="#81C784"),
            marker=dict(size=7),
            hovertemplate="Date: %{x}<br>Water: %{y} L<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["energy"],
            mode="lines+markers",
            name="Energy",
            line=dict(width=3, color="#BA68C8"),
            marker=dict(size=7),
            hovertemplate="Date: %{x}<br>Energy: %{y}/10<extra></extra>",
        )
    )

    # Improve readability on dark UI
    fig.update_traces(line=dict(width=3))
    fig.update_layout(
        title="Last 14 Days Progress",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        font=dict(color="white"),
        margin=dict(l=0, r=0, t=30, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(
            title="Date",
            tickformat="%b %d",
            showgrid=True,
            gridcolor="rgba(255,255,255,0.08)",
        ),
        yaxis=dict(
            title="Values",
            showgrid=True,
            gridcolor="rgba(255,255,255,0.08)",
        ),
    )

    return fig
def stat_card(icon, value, unit, label, color):
    return f"""
    <div style="
        background: linear-gradient(135deg, rgba(124,58,237,0.15), rgba(168,85,247,0.1));
        border: 1px solid rgba(168,85,247,0.3);
        border-radius: 14px;
        padding: 1rem;
        text-align: center;
    ">
        <div style="font-size: 1.5rem;">{icon}</div>
        <div style="font-size: 1.4rem; font-weight: 700; color: {color};">
            {value} {unit}
        </div>
        <div style="font-size: 0.85rem; color: #aaa;">
            {label}
        </div>
    </div>
    """


# ─── PAGE: DASHBOARD ──────────────────────────────────────────────────────────

def page_dashboard():
    st.markdown(f"<div class='page-title'>Good morning, {st.session_state.name} ✨</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='page-subtitle'>{date.today().strftime('%A, %B %d')} · {phase_name} Phase · {cycle_info['description'][:60]}...</div>", unsafe_allow_html=True)

    # Quick tip
    tip = get_quick_tip(phase_key, st.session_state.energy_level)
    st.markdown(f"""
    <div style='background:linear-gradient(135deg,rgba(124,58,237,0.15),rgba(168,85,247,0.1));
                border:1px solid rgba(168,85,247,0.3);border-radius:14px;padding:0.9rem 1.2rem;
                margin-bottom:1.5rem;font-size:0.92rem;'>
        💡 <strong>Today's Tip:</strong> {tip}
    </div>
    """, unsafe_allow_html=True)

    # Stat cards
    col1, col2, col3, col4 = st.columns(4)
    hydration_target = get_hydration_target(phase_key, st.session_state.weight)

    with col1:
        st.markdown(stat_card("👟", f"{st.session_state.steps:,}", "", "Steps Today", "#60a5fa"), unsafe_allow_html=True)
    with col2:
        st.markdown(stat_card("🔥", st.session_state.calories_burned, " kcal", "Calories Burned", "#f59e0b"), unsafe_allow_html=True)
    with col3:
        st.markdown(stat_card("⚡", f"{st.session_state.energy_level}", "/10", "Energy Score", "#c084fc"), unsafe_allow_html=True)
    with col4:
        st.markdown(stat_card("💧", st.session_state.hydration_ml, " ml", "Hydration", "#34d399"), unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # Two columns: Progress + Cycle
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>📊 Today's Progress</div>", unsafe_allow_html=True)
        render_progress_bar(st.session_state.steps, 10000, "#60a5fa", "👟 Steps")
        render_progress_bar(st.session_state.calories_burned, 2000, "#f59e0b", "🔥 Calories Burned")
        render_progress_bar(st.session_state.hydration_ml, hydration_target, "#34d399", "💧 Hydration")
        render_progress_bar(st.session_state.energy_level * 100, 1000, "#c084fc", "⚡ Energy")

        st.markdown("---")
        st.markdown("<div class='section-title'>Update Today's Stats</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.session_state.steps = st.number_input("Steps", 0, 30000, st.session_state.steps, 100)
            st.session_state.hydration_ml = st.number_input("Water (ml)", 0, 5000, st.session_state.hydration_ml, 50)
        with c2:
            st.session_state.calories_burned = st.number_input("Calories Burned", 0, 5000, st.session_state.calories_burned, 50)
            st.session_state.energy_level = st.slider("Energy Level", 1, 10, st.session_state.energy_level)

        st.markdown("</div>", unsafe_allow_html=True)
        if st.button("Save Today's Data"):
            update_data(
                st.session_state.steps,
                st.session_state.calories_burned,
                st.session_state.hydration_ml / 1000,
                st.session_state.energy_level
            )
    st.success("Today's stats updated.")

    with col_right:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🌙 Cycle Phase</div>", unsafe_allow_html=True)

        st.markdown(f"""
        <div style='text-align:center;padding:1rem 0'>
            <div style='font-size:3rem'>{cycle_info["emoji"]}</div>
            <div style='font-size:1.3rem;font-weight:700;color:{phase_color};margin:4px 0'>{phase_name}</div>
            <div style='font-size:0.8rem;color:#8888aa'>Day {cycle_info["cycle_day"]} of {st.session_state.cycle_length}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='font-size:0.8rem;color:#8888aa;margin-bottom:4px'>Cycle Progress</div>", unsafe_allow_html=True)
        st.progress(cycle_info["cycle_progress"] / 100)
        st.markdown(f"<div style='font-size:0.8rem;color:#8888aa;margin-top:4px'>{cycle_info['days_to_next']} days until {cycle_info['next_phase']} phase</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:0.85rem;color:#e8e8f0;line-height:1.6'>{cycle_info['description']}</div>", unsafe_allow_html=True)

        # Sleep rec
        sleep = get_sleep_recommendation(phase_key)
        st.markdown(f"""
        <div style='margin-top:1rem;background:#1e1e2a;border-radius:10px;padding:0.75rem;'>
            <div style='font-size:0.75rem;color:#8888aa'>😴 Sleep Target</div>
            <div style='font-size:1rem;font-weight:600'>{sleep["hours"]} hours</div>
            <div style='font-size:0.78rem;color:#8888aa;margin-top:2px'>{sleep["tip"]}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # KPI summary cards (above trend chart)
    if "daily_data" not in st.session_state or st.session_state.daily_data.empty:
        st.session_state.daily_data = generate_dummy_data(14)

    avg_steps = int(st.session_state.daily_data["steps"].mean())
    avg_calories = int(st.session_state.daily_data["calories"].mean())

    # Sleep Score is derived from recommended sleep hours (no actual sleep log exists)
    sleep_hours = sleep["hours"] if "sleep" in locals() and sleep else get_sleep_recommendation(phase_key)["hours"]
    sleep_score = round(min(max((float(sleep_hours) / 8.0) * 10.0, 0.0), 10.0), 1)

    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-value' style='color: #60a5fa;'>{avg_steps:,}</div><div class='kpi-label'>Average Steps</div></div>",
            unsafe_allow_html=True,
        )
    with kpi_cols[1]:
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-value' style='color: #f59e0b;'>{avg_calories:,} kcal</div><div class='kpi-label'>Average Calories</div></div>",
            unsafe_allow_html=True,
        )
    with kpi_cols[2]:
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-value' style='color: #34d399;'>{sleep_score}/10</div><div class='kpi-label'>Sleep Score</div></div>",
            unsafe_allow_html=True,
        )
    with kpi_cols[3]:
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-value' style='color: #c084fc;'>{st.session_state.energy_level}/10</div><div class='kpi-label'>Energy Level</div></div>",
            unsafe_allow_html=True,
        )

    # Analytics mini chart
    st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>📈 Last 14 Days Progress</div>", unsafe_allow_html=True)

    df = pd.DataFrame(st.session_state.weight_log)
    df_e = pd.DataFrame(st.session_state.energy_log)
    df["date"] = pd.to_datetime(df["date"])
    df_e["date"] = pd.to_datetime(df_e["date"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["weight"], name="Weight (kg)",
        line=dict(color="#c084fc", width=2.5), mode="lines+markers",
        marker=dict(size=5), yaxis="y1"
    ))
    fig.add_trace(go.Bar(
        x=df_e["date"], y=df_e["energy"], name="Energy",
        marker_color="rgba(96,165,250,0.3)", yaxis="y2"
    ))
    fig.update_traces(line=dict(width=3), selector=dict(type="scatter"))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white", family="DM Sans"),
        height=220, margin=dict(l=0, r=0, t=30, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    bgcolor="rgba(0,0,0,0)", font=dict(color="#e8e8f0")),
        xaxis=dict(showgrid=False, zeroline=False, color="#8888aa"),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", color="#8888aa", title="kg"),
        yaxis2=dict(overlaying="y", side="right", showgrid=False, color="#8888aa", title="energy"),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)


# ─── PAGE: CYCLE TRACKER ──────────────────────────────────────────────────────

def page_cycle():
    st.markdown("<div class='page-title'>🌙 Cycle Tracker</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Track your menstrual cycle and get phase-specific insights</div>", unsafe_allow_html=True)

    col1, col2 = st.columns([2, 3])

    with col1:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Cycle Settings</div>", unsafe_allow_html=True)
        last_period = st.date_input("Last period started", st.session_state.last_period,
                                    max_value=date.today())
        cycle_len = st.slider("Cycle length (days)", 21, 35, st.session_state.cycle_length)

        if st.button("Update Cycle Info"):
            st.session_state.last_period = last_period
            st.session_state.cycle_length = cycle_len
            st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

        # Phase descriptions
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>All Phases</div>", unsafe_allow_html=True)
        for pk, pinfo in CYCLE_PHASES.items():
            is_current = pk == phase_key
            border_style = f"border-left: 3px solid {pinfo['color']};"
            bg = f"background:{pinfo['color']}15;" if is_current else ""
            st.markdown(f"""
            <div style='{bg}{border_style}border-radius:8px;padding:0.7rem;margin-bottom:0.5rem;'>
                <div style='font-size:0.85rem;font-weight:600;color:{pinfo["color"]}'>
                    {pinfo["emoji"]} {pinfo["name"]}
                    {"<span style='font-size:0.7rem;background:{};color:white;padding:2px 8px;border-radius:100px;margin-left:6px'>Current</span>".format(pinfo["color"]) if is_current else ""}
                </div>
                <div style='font-size:0.75rem;color:#8888aa;margin-top:2px'>Days {pinfo["days"][0]}-{pinfo["days"][1]}</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        # Current phase hero
        st.markdown(f"""
        <div style='background:linear-gradient(135deg,{phase_color}20,{phase_color}08);
                    border:1px solid {phase_color}44;border-radius:20px;padding:2rem;
                    text-align:center;margin-bottom:1rem;'>
            <div style='font-size:4rem'>{cycle_info["emoji"]}</div>
            <div style='font-size:1.8rem;font-weight:700;color:{phase_color};margin:0.5rem 0'>{phase_name} Phase</div>
            <div style='font-size:0.9rem;color:#e8e8f0;max-width:400px;margin:0 auto;line-height:1.6'>{cycle_info["description"]}</div>
            <div style='margin-top:1.5rem;display:flex;justify-content:center;gap:2rem;'>
                <div><div style='font-size:1.5rem;font-weight:700;color:{phase_color}'>{cycle_info["cycle_day"]}</div>
                     <div style='font-size:0.75rem;color:#8888aa'>Cycle Day</div></div>
                <div><div style='font-size:1.5rem;font-weight:700;color:{phase_color}'>{cycle_info["days_to_next"]}</div>
                     <div style='font-size:0.75rem;color:#8888aa'>Days to Next Phase</div></div>
                <div><div style='font-size:1.5rem;font-weight:700;color:{phase_color}'>{cycle_info["cycle_progress"]}%</div>
                     <div style='font-size:0.75rem;color:#8888aa'>Cycle Complete</div></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Phase tabs
        tab1, tab2 = st.tabs(["🥗 Diet Recommendations", "🏋️ Workout Recommendations"])
        diet = cycle_info["diet"]
        workout = cycle_info["workout"]

        with tab1:
            st.markdown(f"**Focus:** {diet['focus']}")
            st.markdown("**Today's meals:**")
            for meal_time, meal_desc in diet["meals"].items():
                st.markdown(f"""
                <div class='meal-card'>
                    <div class='meal-time'>{meal_time.upper()}</div>
                    <div class='meal-name'>{meal_desc.split(' (')[0]}</div>
                    <div class='meal-calories'>{meal_desc.split('(')[-1].replace(')', '') if '(' in meal_desc else ''}</div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown(f"**Foods to focus on:** {', '.join(diet['foods'][:4])}")
            st.markdown(f"**Avoid:** {', '.join(diet['avoid'])}")

        with tab2:
            st.markdown(f"**Focus:** {workout['focus']} · **Intensity:** {workout['intensity']}")
            for ex in workout["exercises"]:
                type_colors = {"cardio": "#60a5fa", "strength": "#f472b6", "flexibility": "#34d399",
                               "mindfulness": "#c084fc", "recovery": "#fbbf24", "power": "#f87171"}
                c = type_colors.get(ex["type"], "#8888aa")
                st.markdown(f"""
                <div class='exercise-item'>
                    <div style='flex:1'>
                        <div style='font-weight:500'>{ex["name"]}</div>
                        <div style='font-size:0.78rem;color:#8888aa'>{ex["duration"]}</div>
                    </div>
                    <div class='exercise-badge' style='background:{c}20;color:{c}'>{ex["type"]}</div>
                </div>
                """, unsafe_allow_html=True)


# ─── PAGE: DIET PLANNER ────────────────────────────────────────────────────────

def page_diet():
    st.markdown("<div class='page-title'>🥗 Diet Planner</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Personalized nutrition tailored to your cycle phase</div>", unsafe_allow_html=True)

    diet = cycle_info["diet"]

    # Macro overview
    col1, col2, col3, col4 = st.columns(4)
    macros = diet["macros"]
    with col1:
        st.markdown(stat_card("🔥", diet["calories"], " kcal", "Daily Target", "#f59e0b"), unsafe_allow_html=True)
    with col2:
        st.markdown(stat_card("💪", macros["protein"], "g", "Protein", "#60a5fa"), unsafe_allow_html=True)
    with col3:
        st.markdown(stat_card("🌾", macros["carbs"], "g", "Carbohydrates", "#34d399"), unsafe_allow_html=True)
    with col4:
        st.markdown(stat_card("🥑", macros["fat"], "g", "Healthy Fats", "#f472b6"), unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown(f"<div class='section-title'>Today's Meal Plan · <span style='color:{phase_color}'>{phase_name} Phase</span></div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:0.85rem;color:#8888aa;margin-bottom:1rem'>Focus: {diet['focus']}</div>", unsafe_allow_html=True)

        meal_icons = {"breakfast": "☀️", "lunch": "🌤️", "snack": "🍎", "dinner": "🌙"}
        for meal_time, meal_desc in diet["meals"].items():
            name_part = meal_desc.split(" (")[0]
            cal_part = meal_desc.split("(")[-1].replace(")", "") if "(" in meal_desc else ""
            st.markdown(f"""
            <div class='meal-card'>
                <div style='display:flex;justify-content:space-between;align-items:flex-start'>
                    <div>
                        <div class='meal-time'>{meal_icons.get(meal_time, "🍽️")} {meal_time.upper()}</div>
                        <div class='meal-name'>{name_part}</div>
                    </div>
                    <div style='text-align:right'>
                        <div style='font-size:0.9rem;font-weight:600;color:#f59e0b'>{cal_part}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Macro Distribution</div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style='margin-top:0.9rem;display:grid;grid-template-columns:1fr;gap:0.4rem'>
            <div style='display:flex;justify-content:space-between;gap:1rem'>
                <span style='color:#8888aa'>Protein</span>
                <span style='font-weight:700;color:#60a5fa'>{macros["protein"]} g</span>
            </div>
            <div style='display:flex;justify-content:space-between;gap:1rem'>
                <span style='color:#8888aa'>Carbs</span>
                <span style='font-weight:700;color:#34d399'>{macros["carbs"]} g</span>
            </div>
            <div style='display:flex;justify-content:space-between;gap:1rem'>
                <span style='color:#8888aa'>Fat</span>
                <span style='font-weight:700;color:#f472b6'>{macros["fat"]} g</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # Foods to eat/avoid
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>✅ Foods to Prioritize</div>", unsafe_allow_html=True)
        for food in diet["foods"]:
            st.markdown(f"<div style='font-size:0.87rem;padding:4px 0;border-bottom:1px solid rgba(255,255,255,0.05)'>• {food}</div>", unsafe_allow_html=True)

        st.markdown("<div class='section-title' style='margin-top:1rem'>❌ Limit or Avoid</div>", unsafe_allow_html=True)
        for food in diet["avoid"]:
            st.markdown(f"<div style='font-size:0.87rem;color:#f87171;padding:4px 0;border-bottom:1px solid rgba(255,255,255,0.05)'>• {food}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Hydration
        hydration_target = get_hydration_target(phase_key, st.session_state.weight)
        st.markdown(f"""
        <div class='fit-card'>
            <div class='section-title'>💧 Hydration Target</div>
            <div style='font-size:1.5rem;font-weight:700;color:#34d399'>{hydration_target} ml</div>
            <div style='font-size:0.8rem;color:#8888aa'>≈ {round(hydration_target/250)} glasses of water</div>
        </div>
        """, unsafe_allow_html=True)


# ─── PAGE: WORKOUT PLANNER ────────────────────────────────────────────────────

def page_workout():
    st.markdown("<div class='page-title'>🏋️ Workout Planner</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Adaptive workouts aligned with your cycle phase and energy</div>", unsafe_allow_html=True)

    workout = cycle_info["workout"]

    # Energy selector
    col1, col2 = st.columns([3, 1])
    with col1:
        energy = st.slider("⚡ How's your energy today?", 1, 10, st.session_state.energy_level,
                           help="Workout suggestions adapt to your energy level")
        st.session_state.energy_level = energy
    with col2:
        intensity_color = "#34d399" if energy >= 7 else ("#f59e0b" if energy >= 4 else "#f87171")
        st.markdown(f"""
        <div style='background:{intensity_color}18;border:1px solid {intensity_color}44;border-radius:12px;
                    padding:0.75rem;text-align:center;margin-top:1rem'>
            <div style='font-size:1.3rem;font-weight:700;color:{intensity_color}'>{energy}/10</div>
            <div style='font-size:0.75rem;color:#8888aa'>{"High 🚀" if energy>=7 else "Medium 💪" if energy>=4 else "Low 🌙"}</div>
        </div>
        """, unsafe_allow_html=True)

    if energy <= 3:
        st.warning("⚡ Low energy detected — consider doing just 1-2 lighter exercises today. Listen to your body!")
    elif energy >= 8:
        st.success("🔥 High energy! Great day to push yourself — consider adding extra sets.")

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown(f"<div class='section-title'>Today's Workout · <span style='color:{phase_color}'>{workout['focus']}</span></div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:0.83rem;color:#8888aa;margin-bottom:1rem'>Intensity: <strong style='color:#e8e8f0'>{workout['intensity']}</strong> · Phase: {phase_name}</div>", unsafe_allow_html=True)

        total_done = 0
        type_icons = {"cardio": "🏃", "strength": "💪", "flexibility": "🧘", "mindfulness": "🧠", "recovery": "🛁", "power": "⚡"}
        type_colors = {"cardio": "#60a5fa", "strength": "#f472b6", "flexibility": "#34d399",
                       "mindfulness": "#c084fc", "recovery": "#fbbf24", "power": "#f87171"}

        for i, ex in enumerate(workout["exercises"]):
            key = f"workout_{phase_key}_{i}"
            if key not in st.session_state.workout_done:
                st.session_state.workout_done[key] = False

            col_check, col_info = st.columns([1, 10])
            with col_check:
                done = st.checkbox("", value=st.session_state.workout_done[key], key=f"chk_{key}")
                st.session_state.workout_done[key] = done
            with col_info:
                c = type_colors.get(ex["type"], "#8888aa")
                ico = type_icons.get(ex["type"], "🏃")
                opacity = "0.5" if done else "1"
                text_dec = "line-through" if done else "none"
                st.markdown(f"""
                <div style='opacity:{opacity};transition:opacity 0.2s'>
                    <div style='display:flex;align-items:center;gap:8px'>
                        <span style='font-weight:600;text-decoration:{text_dec}'>{ico} {ex["name"]}</span>
                        <span style='background:{c}20;color:{c};font-size:0.7rem;font-weight:600;
                                     padding:2px 10px;border-radius:100px'>{ex["type"]}</span>
                        {"<span style='color:#34d399;font-size:0.8rem'>✓ Done!</span>" if done else ""}
                    </div>
                    <div style='font-size:0.8rem;color:#8888aa'>⏱️ {ex["duration"]}</div>
                </div>
                """, unsafe_allow_html=True)
            if done:
                total_done += 1

        # Progress
        pct = int(total_done / len(workout["exercises"]) * 100)
        st.markdown(f"""
        <div style='margin-top:1rem'>
            <div style='display:flex;justify-content:space-between;font-size:0.85rem;margin-bottom:4px'>
                <span style='color:#8888aa'>Workout Progress</span>
                <span style='font-weight:600'>{total_done}/{len(workout["exercises"])} complete</span>
            </div>
            <div style='background:#1e1e2a;border-radius:8px;height:10px;overflow:hidden'>
                <div style='height:100%;width:{pct}%;background:linear-gradient(90deg,#7c3aed,#a855f7);
                            border-radius:8px;transition:width 0.5s ease'></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if pct == 100:
            st.success("🎉 Amazing! You completed your full workout today!")

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        # Weekly plan overview
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>📅 Weekly Overview</div>", unsafe_allow_html=True)

        days_data = [
            ("Mon", "Yoga", "#c084fc"),
            ("Tue", "HIIT", "#60a5fa"),
            ("Wed", "Strength", "#f472b6"),
            ("Thu", "Run", "#60a5fa"),
            ("Fri", "Pilates", "#34d399"),
            ("Sat", "Full Body", "#f472b6"),
            ("Sun", "Rest", "#8888aa"),
        ]
        today_dow = date.today().weekday()  # 0=Mon
        for i, (day, activity, color) in enumerate(days_data):
            is_today = i == today_dow
            bg = f"background:{color}15;border:1px solid {color}44;" if is_today else "background:#1e1e2a;border:1px solid rgba(255,255,255,0.05);"
            st.markdown(f"""
            <div style='{bg}border-radius:10px;padding:0.6rem 0.9rem;margin-bottom:0.5rem;
                         display:flex;justify-content:space-between;align-items:center;'>
                <div>
                    <span style='font-weight:{"700" if is_today else "500"};font-size:0.85rem'>{day}</span>
                    {"<span style='font-size:0.7rem;color:#c084fc;margin-left:6px'>Today</span>" if is_today else ""}
                </div>
                <span style='font-size:0.8rem;color:{color if is_today else "#8888aa"}'>{activity}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # Calories from workout
        st.markdown(f"""
        <div class='fit-card'>
            <div class='section-title'>🔥 Estimated Burn</div>
            <div style='font-size:2rem;font-weight:700;color:#f59e0b'>
                {180 + energy * 30} <span style='font-size:1rem;color:#8888aa'>kcal</span>
            </div>
            <div style='font-size:0.8rem;color:#8888aa'>Based on energy level {energy}/10</div>
        </div>
        """, unsafe_allow_html=True)


# ─── PAGE: PCOS RISK ──────────────────────────────────────────────────────────

def page_pcos():
    st.markdown("<div class='page-title'>⚕️ PCOS Risk Assessment</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>ML-powered screening tool — not a medical diagnosis</div>", unsafe_allow_html=True)

    st.markdown("""
    <div style='background:rgba(96,165,250,0.1);border:1px solid rgba(96,165,250,0.3);
                border-radius:12px;padding:0.9rem 1.2rem;margin-bottom:1.5rem;font-size:0.87rem;'>
        ℹ️ <strong>Disclaimer:</strong> This tool uses a machine learning model trained on symptom patterns for educational purposes only.
        It is NOT a medical diagnosis. Please consult a gynecologist or endocrinologist for proper evaluation.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([2, 3])

    with col1:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Enter Your Symptoms</div>", unsafe_allow_html=True)

        weight = st.number_input("Weight (kg)", 30.0, 200.0, float(st.session_state.weight), 0.5)
        height = st.number_input("Height (cm)", 100.0, 250.0, float(st.session_state.height), 0.5)

        st.markdown("**Symptom Ratings** (0 = None, 5 = Severe)")
        cycle_irr = st.selectbox("Cycle Irregularity", ["Regular (0)", "Irregular (1)"])
        cycle_irr_val = 1 if "Irregular" in cycle_irr else 0

        acne = st.slider("Acne Severity", 0, 5, 2)
        fatigue = st.slider("Fatigue Level", 0, 5, 2)
        hair_thin = st.select_slider("Hair Thinning", options=["None (0)", "Mild (1)", "Significant (2)"])
        hair_val = int(hair_thin.split("(")[1].replace(")", ""))

        weight_gain = st.select_slider("Unexplained Weight Gain",
                                       options=["None (0)", "Mild (1)", "Moderate (2)", "Severe (3)"])
        wg_val = int(weight_gain.split("(")[1].replace(")", ""))

        mood = st.slider("Mood Swings", 0, 5, 2)
        cramps = st.slider("Cramp Severity", 0, 5, 2)

        if st.button("🔍 Assess PCOS Risk", use_container_width=True):
            result = predict_pcos_risk(
                weight=weight, height=height,
                cycle_irregular=cycle_irr_val,
                acne_score=acne, fatigue_score=fatigue,
                hair_thinning=hair_val, weight_gain=wg_val,
                mood_swings=mood, cramp_severity=cramps
            )
            st.session_state.pcos_result = result

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        result = st.session_state.pcos_result

        if result is None:
            st.markdown("""
            <div style='display:flex;flex-direction:column;align-items:center;justify-content:center;
                        height:350px;text-align:center;color:#8888aa;'>
                <div style='font-size:4rem;margin-bottom:1rem'>⚕️</div>
                <div style='font-size:1.1rem;font-weight:500;color:#e8e8f0'>Complete the assessment</div>
                <div style='font-size:0.87rem;margin-top:0.5rem'>Fill in your symptoms and click Assess to see your results</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            risk_pct = result["risk_percentage"]
            risk_cat = result["risk_category"]
            risk_color = result["color"]

            # Risk gauge (chart removed)
            st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
            st.markdown(f"<div class='section-title'>Risk Assessment Result</div>", unsafe_allow_html=True)

            st.markdown(f"""
            <div style='text-align:center;margin:0.9rem 0 0.6rem 0;'>
                <div style='font-size:3rem;font-weight:800;color:{risk_color};line-height:1;'>
                    {risk_pct}%
                </div>
                <div style='font-size:0.85rem;color:#8888aa;margin-top:0.35rem;'>
                    Overall risk score
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Category badge
            st.markdown(f"""
            <div style='text-align:center;margin-bottom:1rem'>
                <div style='display:inline-block;background:{risk_color}20;border:1px solid {risk_color};
                             color:{risk_color};font-size:1.1rem;font-weight:700;
                             padding:8px 24px;border-radius:100px'>
                    {risk_cat} Risk
                </div>
                <div style='font-size:0.8rem;color:#8888aa;margin-top:0.5rem'>BMI: {result["bmi"]}</div>
            </div>
            """, unsafe_allow_html=True)

            # Probability breakdown
            proba = result["class_probabilities"]
            for label, val, color in [
                ("Low Risk", proba["low"], "#34d399"),
                ("Moderate Risk", proba["moderate"], "#fbbf24"),
                ("High Risk", proba["high"], "#f87171"),
            ]:
                st.markdown(f"""
                <div style='margin-bottom:0.5rem'>
                    <div style='display:flex;justify-content:space-between;font-size:0.8rem;margin-bottom:3px'>
                        <span style='color:#8888aa'>{label}</span>
                        <span style='color:{color};font-weight:600'>{val}%</span>
                    </div>
                    <div style='background:#1e1e2a;border-radius:6px;height:6px'>
                        <div style='width:{val}%;height:100%;background:{color};border-radius:6px'></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

            # Recommendations
            st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>💡 Recommendations</div>", unsafe_allow_html=True)
            for rec in result["recommendations"]:
                st.markdown(f"<div style='font-size:0.87rem;padding:5px 0;border-bottom:1px solid rgba(255,255,255,0.05)'>✓ {rec}</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:0.75rem;color:#8888aa;margin-top:0.75rem;font-style:italic'>{result['disclaimer']}</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)


# ─── PAGE: AI COACH ───────────────────────────────────────────────────────────

def page_ai_coach():
    st.markdown("<div class='page-title'>🧠 AI Health Coach</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Your personal AI-powered health assistant — context-aware and cycle-smart</div>", unsafe_allow_html=True)

    # Context panel
    with st.expander("👤 Current Context (used for personalization)", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"**Cycle Phase:** {phase_name}")
            st.markdown(f"**Energy:** {st.session_state.energy_level}/10")
        with c2:
            st.markdown(f"**Goals:** {st.session_state.goals[:40]}")
            st.markdown(f"**Diet Pref:** {st.session_state.diet_preference}")
        with c3:
            st.markdown(f"**Weight:** {st.session_state.weight} kg")
            st.markdown(f"**Age:** {st.session_state.age}")

    if not st.session_state.api_key:
        st.markdown("""
        <div style='background:rgba(251,191,36,0.1);border:1px solid rgba(251,191,36,0.3);
                    border-radius:12px;padding:1rem 1.2rem;margin-bottom:1rem;font-size:0.87rem;'>
            ⚠️ <strong>OpenAI API Key required</strong> for live AI responses.
            Add your key in the sidebar (🔑 OpenAI API Key section).
            You'll still see example responses below.
        </div>
        """, unsafe_allow_html=True)

    # Quick prompt buttons
    st.markdown("<div style='font-size:0.85rem;color:#8888aa;margin-bottom:0.5rem'>Quick questions:</div>", unsafe_allow_html=True)
    qcols = st.columns(4)
    quick_prompts = [
        "What should I eat today?",
        "Best workout for my phase?",
        "How to boost my energy?",
        "PCOS-friendly foods?",
    ]
    for i, (col, prompt) in enumerate(zip(qcols, quick_prompts)):
        with col:
            if st.button(prompt, key=f"qprompt_{i}", use_container_width=True):
                st.session_state._quick_prompt = prompt

    # Chat display
    st.markdown("<div class='chat-container'>", unsafe_allow_html=True)

    if not st.session_state.chat_history:
        st.markdown(f"""
        <div class='chat-msg-ai'>
            <div class='chat-avatar'>💜</div>
            Hi {st.session_state.name}! I'm your FitCare AI Health Coach. 
            I know you're in your <strong>{phase_name}</strong> phase (Day {cycle_info["cycle_day"]})
            and your energy is {st.session_state.energy_level}/10 today. 
            How can I help you? You can ask me about nutrition, workouts, cycle health, or anything wellness-related! 🌟
        </div>
        """, unsafe_allow_html=True)

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f"<div class='chat-msg-user'>{msg['content']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='chat-msg-ai'><div class='chat-avatar'>💜</div>{msg['content']}</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # Message input
    col_input, col_send = st.columns([5, 1])
    with col_input:
        # Check for quick prompt
        default_msg = ""
        if hasattr(st.session_state, "_quick_prompt"):
            default_msg = st.session_state._quick_prompt
            del st.session_state._quick_prompt

        user_msg = st.text_input("Message", value=default_msg, placeholder="Ask me anything about your health...",
                                 label_visibility="collapsed", key="chat_input")

    with col_send:
        send_clicked = st.button("Send 💬", use_container_width=True)

    if (send_clicked or user_msg) and user_msg:
        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": user_msg})

        # Build context for API
        user_context = {
            "name": st.session_state.name,
            "age": st.session_state.age,
            "weight": st.session_state.weight,
            "cycle_phase": phase_name,
            "energy_level": st.session_state.energy_level,
            "goals": st.session_state.goals,
            "diet_preference": st.session_state.diet_preference,
            "pcos_risk": st.session_state.pcos_result["risk_category"] if st.session_state.pcos_result else "Not assessed",
        }

        # Try API first, then fallback
        api_result = call_api("chat", {
            "message": user_msg,
            "user_context": user_context,
            "conversation_history": st.session_state.chat_history[:-1],
            "api_key": st.session_state.api_key,
        })

        if api_result and "reply" in api_result:
            reply = api_result["reply"]
        elif st.session_state.api_key:
            # Direct OpenAI call
            try:
                import openai
                from recommendation import build_health_coach_system_prompt
                client = openai.OpenAI(api_key=st.session_state.api_key)
                sys_prompt = build_health_coach_system_prompt(user_context)
                messages = [{"role": "system", "content": sys_prompt}]
                for m in st.session_state.chat_history[-10:]:
                    messages.append(m)
                response = client.chat.completions.create(
                    model="gpt-4o-mini", messages=messages,
                    temperature=0.7, max_tokens=500
                )
                reply = response.choices[0].message.content
            except Exception as e:
                reply = f"❌ AI error: {str(e)}. Please check your API key."
        else:
            # Smart mock responses
            lower_msg = user_msg.lower()
            if "eat" in lower_msg or "food" in lower_msg or "meal" in lower_msg:
                reply = f"During your {phase_name} phase, focus on **{cycle_info['diet']['focus']}**. Today I'd suggest: {cycle_info['diet']['meals']['breakfast']} for breakfast and {cycle_info['diet']['meals']['lunch']} for lunch. Key foods to prioritize: {', '.join(cycle_info['diet']['foods'][:3])}. 🥗\n\n_(Add your OpenAI API key for personalized AI responses!)_"
            elif "workout" in lower_msg or "exercise" in lower_msg or "train" in lower_msg:
                ex_names = [e["name"] for e in cycle_info["workout"]["exercises"]]
                reply = f"With {st.session_state.energy_level}/10 energy and being in your {phase_name} phase, I recommend: **{cycle_info['focus']}**. Today's plan: {', '.join(ex_names)}. Intensity: {cycle_info['workout']['intensity']}. 💪\n\n_(Add your OpenAI API key for personalized AI responses!)_"
            elif "energy" in lower_msg or "tired" in lower_msg or "fatigue" in lower_msg:
                tip = get_quick_tip(phase_key, st.session_state.energy_level)
                reply = f"Low energy can be totally normal in the {phase_name} phase! {tip}\n\nAlso: prioritize iron-rich foods, stay hydrated ({get_hydration_target(phase_key, st.session_state.weight)}ml today), and don't underestimate the power of a 20-min nap! ⚡\n\n_(Add your OpenAI API key for personalized AI responses!)_"
            else:
                reply = f"Great question! Based on your {phase_name} phase and energy level of {st.session_state.energy_level}/10, I'd recommend focusing on {cycle_info['diet']['focus']} and {cycle_info['workout']['focus'].lower()}.\n\n💡 {get_quick_tip(phase_key, st.session_state.energy_level)}\n\n_(Add your OpenAI API key for full AI-powered personalized responses!)_"

        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.rerun()

    # Clear chat
    if st.session_state.chat_history:
        if st.button("🗑️ Clear conversation"):
            st.session_state.chat_history = []
            st.rerun()


# ─── PAGE: ANALYTICS ──────────────────────────────────────────────────────────

def page_analytics():
    st.markdown("<div class='page-title'>📈 Progress Analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Track your health trends over time</div>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📊 Weight & Energy", "🌙 Cycle Analytics", "💧 Wellness Metrics"])

    df = pd.DataFrame(st.session_state.weight_log)
    df_e = pd.DataFrame(st.session_state.energy_log)
    df["date"] = pd.to_datetime(df["date"])
    df_e["date"] = pd.to_datetime(df_e["date"])

    with tab1:
        st.markdown("<div class='section-title'>📈 Last 14 Days Progress</div>", unsafe_allow_html=True)
# ─── PAGE: PROFILE ────────────────────────────────────────────────────────────

def page_profile():
    st.markdown("<div class='page-title'>⚙️ Your Profile</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Personalize FitCare AI for better recommendations</div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # ================= LEFT COLUMN =================
    with col1:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Personal Info</div>", unsafe_allow_html=True)

        # 👉 TEMP VARIABLES (IMPORTANT)
        name = st.text_input("Name", st.session_state.name)
        age = st.number_input("Age", 16, 65, st.session_state.age)
        weight = st.number_input("Weight (kg)", 30.0, 200.0, st.session_state.weight, 0.5)
        height = st.number_input("Height (cm)", 100.0, 250.0, st.session_state.height, 0.5)

        # BMI Calculation (same as your code)
        bmi = weight / ((height / 100) ** 2)
        bmi_cat = "Underweight" if bmi < 18.5 else "Normal" if bmi < 25 else "Overweight" if bmi < 30 else "Obese"
        bmi_color = "#60a5fa" if bmi < 18.5 else "#34d399" if bmi < 25 else "#fbbf24" if bmi < 30 else "#f87171"

        st.markdown(
            f"<div style='font-size:0.9rem'>BMI: <strong style='color:{bmi_color}'>{bmi:.1f}</strong> ({bmi_cat})</div>",
            unsafe_allow_html=True
        )

        st.markdown("</div>", unsafe_allow_html=True)

    # ================= RIGHT COLUMN =================
    with col2:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Health Goals & Preferences</div>", unsafe_allow_html=True)

        goals = st.text_area("Health Goals", st.session_state.goals, height=80)

        diet_options = ["balanced", "vegetarian", "vegan", "keto", "Mediterranean", "gluten-free"]

        diet_preference = st.selectbox(
            "Diet Preference",
            diet_options,
            index=diet_options.index(st.session_state.diet_preference)
            if st.session_state.diet_preference in diet_options else 0
        )

        last_period = st.date_input("Last period date", st.session_state.last_period)
        cycle_length = st.slider("Average cycle length", 21, 35, st.session_state.cycle_length)

        st.markdown("</div>", unsafe_allow_html=True)

    # ================= SAVE BUTTON =================
    if st.button("💾 Save Profile", use_container_width=True):

        # ✅ SAVE VALUES
        st.session_state.name = name
        st.session_state.age = age
        st.session_state.weight = weight
        st.session_state.height = height
        st.session_state.goals = goals
        st.session_state.diet_preference = diet_preference
        st.session_state.last_period = last_period
        st.session_state.cycle_length = cycle_length

        # ✅ FLAG FOR MESSAGE
        st.session_state.profile_updated = True

        st.rerun()

    # ================= SUCCESS MESSAGE =================
    if st.session_state.get("profile_updated"):
        st.success("✅ Your profile has been updated successfully!")
        st.toast("Profile updated 🚀")

        # reset flag
        st.session_state.profile_updated = False
   

# ─── ROUTER ───────────────────────────────────────────────────────────────────

nav = st.session_state.nav

if nav == "🏠 Dashboard":
    page_dashboard()
elif nav == "🌙 Cycle Tracker":
    page_cycle()
elif nav == "🥗 Diet Planner":
    page_diet()
elif nav == "🏋️ Workout Planner":
    page_workout()
elif nav == "⚕️ PCOS Risk":
    page_pcos()
elif nav == "🧠 AI Coach":
    page_ai_coach()
elif nav == "⚙️ Profile":
    page_profile()
elif nav == "📈 Analytics":
    page_analytics()

# Footer
st.markdown("""
<div style='text-align:center;color:#8888aa;font-size:0.75rem;margin-top:3rem;padding-top:1rem;
             border-top:1px solid rgba(255,255,255,0.05)'>
    💜 FitCare AI · Built with Streamlit, FastAPI & OpenAI · Not a medical device
</div>
""", unsafe_allow_html=True)
