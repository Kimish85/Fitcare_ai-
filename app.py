"""
app.py — FitCare AI Streamlit Frontend
A modern, dashboard-style health & fitness assistant for women.

Run with: streamlit run frontend/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import requests
import json
from datetime import date, timedelta, datetime
import sys, os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cycle_logic import get_cycle_phase, CYCLE_PHASES
from recommendation import get_quick_tip, get_hydration_target, get_sleep_recommendation
from models import predict_pcod_risk
from utils_ui import render_progress_chart


def parse_sleep_hours(value) -> float:
    """Parse sleep duration from a single number or a range like '7-8'. Returns 7.0 on failure."""
    default = 7.0
    if value is None:
        return default
    try:
        s = str(value).strip().replace(" ", "")
        if not s:
            return default
        if "-" in s:
            parts = [p for p in s.split("-") if p]
            if len(parts) >= 2:
                nums = [float(p) for p in parts]
                return sum(nums) / len(nums)
            if len(parts) == 1:
                return float(parts[0])
            return default
        return float(s)
    except (ValueError, TypeError):
        return default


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
    page_icon="FC",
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

/* ── Dashboard analytics KPI strip (above progress chart) ── */
.dash-kpi-section-title {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: var(--muted);
    margin-bottom: 0.3rem;
    font-weight: 600;
}
.dash-kpi-section-head {
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 1rem;
    letter-spacing: -0.02em;
}
.dash-kpi-card {
    background: linear-gradient(155deg, #12121c 0%, #1a1a26 45%, #16161f 100%);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1rem 0.85rem 1.1rem;
    text-align: center;
    min-height: 124px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    box-shadow: 0 10px 32px rgba(0, 0, 0, 0.4);
    position: relative;
    overflow: hidden;
    height: 100%;
}
.dash-kpi-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: var(--kpi-accent, var(--accent));
}
.dash-kpi-emoji {
    font-size: 1.2rem;
    line-height: 1;
    margin-bottom: 0.25rem;
    filter: drop-shadow(0 2px 6px rgba(0, 0, 0, 0.35));
}
.dash-kpi-value {
    font-size: 1.62rem;
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -0.03em;
}
.dash-kpi-label {
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--text);
    margin-top: 0.4rem;
}
.dash-kpi-hint {
    font-size: 0.68rem;
    color: var(--muted);
    margin-top: 0.25rem;
    font-weight: 500;
    line-height: 1.35;
    max-width: 11rem;
}
@media (max-width: 1100px) {
    .dash-kpi-value { font-size: 1.38rem; }
    .dash-kpi-card { min-height: 112px; padding: 0.9rem 0.65rem 1rem; }
}
@media (max-width: 700px) {
    .dash-kpi-section-head { font-size: 1.05rem; }
    .dash-kpi-value { font-size: 1.22rem; }
    .dash-kpi-hint { font-size: 0.64rem; }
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
        "diet_type": "Vegetarian",
        "diet_weight_goal": "Maintain",
        "extra_food": [],
        "pcos_risk": False,
        "weight_log": [],
        "energy_log": [],
        "nav": "Dashboard",
        "wo_timer_running": False,
        "wo_timer_start_ts": 0.0,
        "wo_timer_elapsed": 0.0,
        "workout_history": {},
        "is_authenticated": False,
        "auth_view": "landing",
        "users": {},
        "current_user_email": "",
        "onboarding_step": 0,
        "page": "Dashboard",
        "wearable_connected": False,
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
if isinstance(st.session_state.last_period, datetime):
    st.session_state.last_period = st.session_state.last_period.date()

if "daily_data" not in st.session_state:
    st.session_state.daily_data = pd.DataFrame(columns=["date", "steps", "calories", "water", "energy"])


def render_auth_gate():
    st.markdown(
        """
    <style>
    /* Keep auth screens compact and reduce scrolling feel */
    section.main > div {max-width: 980px; padding-top: 1rem;}
    [data-testid="stAppViewContainer"] {overflow-x: hidden;}
    .auth-hero {
        text-align: center;
        padding: 0.8rem 0 0.6rem 0;
        margin-bottom: 0.55rem;
    }
    .auth-title {
        font-family: Playfair Display, serif;
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(135deg, #c084fc, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .auth-subtitle {font-size: 0.92rem; color: #9a9abc; margin-top: 0.25rem;}
    .auth-card {
        background: #1a1a26;
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 0.95rem 1rem;
    }
    .auth-card-soft {
        background: linear-gradient(135deg, rgba(124,58,237,0.16), rgba(244,114,182,0.1));
        border: 1px solid rgba(192,132,252,0.28);
        border-radius: 16px;
        padding: 1rem 1.05rem;
    }
    .auth-muted {color:#a8a8c2; font-size:0.9rem; line-height:1.6;}
    .landing-shell {
        background: radial-gradient(circle at 20% 20%, rgba(168,85,247,0.18), transparent 45%),
                    radial-gradient(circle at 80% 20%, rgba(244,114,182,0.14), transparent 45%),
                    #121220;
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 20px;
        padding: 1.25rem;
    }
    .landing-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f3f0ff;
        margin-bottom: 0.35rem;
    }
    .landing-sub {
        color: #c9c5de;
        font-size: 0.92rem;
        line-height: 1.65;
    }
    .feature-card {
        background: rgba(26,26,38,0.86);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 0.85rem 0.9rem;
        min-height: 92px;
    }
    .feature-title {font-size:0.86rem;font-weight:700;color:#efeaff;}
    .feature-copy {font-size:0.78rem;color:#9f9bb8;margin-top:0.2rem;line-height:1.45;}
    </style>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
    <div class='auth-hero'>
        <div style='font-size:3rem;line-height:1'></div>
        <div class='auth-title'>FitCare AI</div>
        <div class='auth-subtitle'>Your personalized women’s health dashboard</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    if st.session_state.auth_view == "landing":
        st.markdown(
            """
        <div class='landing-shell'>
            <div class='landing-title'>Welcome to your intelligent wellness space</div>
            <div class='landing-sub'>
                FitCare AI helps you align cycle health, nutrition, and training in one focused dashboard.
                Start with your account to unlock personalized daily guidance.
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)
        a1, a2, a3 = st.columns(3)
        with a1:
            st.markdown(
                "<div class='feature-card'><div class='feature-title'>Cycle-aware insights</div>"
                "<div class='feature-copy'>Phase-based suggestions that adapt daily.</div></div>",
                unsafe_allow_html=True,
            )
        with a2:
            st.markdown(
                "<div class='feature-card'><div class='feature-title'>Smarter planning</div>"
                "<div class='feature-copy'>Personalized diet and workout flow built for consistency.</div></div>",
                unsafe_allow_html=True,
            )
        with a3:
            st.markdown(
                "<div class='feature-card'><div class='feature-title'>Real progress tracking</div>"
                "<div class='feature-copy'>Track completion, charts, and daily momentum at a glance.</div></div>",
                unsafe_allow_html=True,
            )
        st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Sign In", use_container_width=True, key="auth_go_signin"):
                st.session_state.auth_view = "signin"
                st.rerun()
        with c2:
            if st.button("Sign Up", use_container_width=True, key="auth_go_signup"):
                st.session_state.auth_view = "signup"
                st.rerun()
        return

    outer_l, outer_c, outer_r = st.columns([1, 1.35, 1])
    with outer_c:
        signup_name = ""
        if st.session_state.auth_view == "signup":
            signup_name = st.text_input("Name", placeholder="Your full name", key="auth_signup_name")
        email = st.text_input("Email", placeholder="you@example.com", key="auth_email")
        password = st.text_input(
            "Create Password" if st.session_state.auth_view == "signup" else "Password",
            type="password",
            key="auth_password",
        )

        if st.session_state.auth_view == "signup":
            confirm = st.text_input("Confirm Password", type="password", key="auth_password_confirm")
            if st.button("Create account", use_container_width=True, key="auth_signup_btn"):
                if not signup_name or not email or not password:
                    st.error("Name, email and password are required.")
                elif password != confirm:
                    st.error("Passwords do not match.")
                elif email in st.session_state.users:
                    st.warning("Account already exists. Please sign in.")
                else:
                    st.session_state.users[email] = {
                        "name": signup_name.strip(),
                        "password": password,
                    }
                    st.session_state.is_authenticated = True
                    st.session_state.current_user_email = email
                    st.session_state.name = signup_name.strip()
                    st.session_state.nav = "Dashboard"
                    st.session_state.onboarding_step = 1
                    st.success("Account created successfully.")
                    st.rerun()
        else:
            if st.button("Sign in", use_container_width=True, key="auth_signin_btn"):
                user_record = st.session_state.users.get(email)
                valid_login = False
                if isinstance(user_record, dict):
                    valid_login = user_record.get("password") == password
                else:
                    # Backward compatibility for older in-session plain password values.
                    valid_login = user_record == password

                if valid_login:
                    st.session_state.is_authenticated = True
                    st.session_state.current_user_email = email
                    if isinstance(user_record, dict) and user_record.get("name"):
                        st.session_state.name = user_record["name"]
                    st.session_state.nav = "Dashboard"
                    st.success("Signed in successfully.")
                    st.rerun()
                else:
                    st.error("Invalid credentials. Please try again.")

        if st.session_state.auth_view == "signin":
            if st.button("Need an account? Sign Up", key="auth_switch_signup"):
                st.session_state.auth_view = "signup"
                st.rerun()
        else:
            if st.button("Already have an account? Sign In", key="auth_switch_signin"):
                st.session_state.auth_view = "signin"
                st.rerun()

def render_onboarding_flow():
    st.markdown("<div class='page-title'>Welcome to FitCare AI</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Let’s personalize your dashboard in 2 quick steps</div>", unsafe_allow_html=True)

    step = st.session_state.onboarding_step

    if step == 1:
        with st.form("onboarding_step_1"):
            st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>Step 1 of 2 · Basic Metrics</div>", unsafe_allow_html=True)
            age = st.number_input("Age", 16, 65, int(st.session_state.age))
            weight = st.number_input("Weight (kg)", 30.0, 200.0, float(st.session_state.weight), 0.5)
            height = st.number_input("Height (cm)", 100.0, 250.0, float(st.session_state.height), 0.5)
            st.markdown("</div>", unsafe_allow_html=True)
            next_step = st.form_submit_button("Next", use_container_width=True)

        if next_step:
            st.session_state.onboarding_age = age
            st.session_state.onboarding_weight = weight
            st.session_state.onboarding_height = height
            st.session_state.onboarding_step = 2
            st.rerun()

    elif step == 2:
        with st.form("onboarding_step_2"):
            st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>Step 2 of 2 · Goals & Cycle</div>", unsafe_allow_html=True)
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
            finish = st.form_submit_button("Finish", use_container_width=True)

        if finish:
            st.session_state.age = st.session_state.get("onboarding_age", st.session_state.age)
            st.session_state.weight = st.session_state.get("onboarding_weight", st.session_state.weight)
            st.session_state.height = st.session_state.get("onboarding_height", st.session_state.height)
            st.session_state.goals = goals
            st.session_state.diet_preference = diet_preference
            st.session_state.last_period = last_period
            st.session_state.cycle_length = cycle_length
            st.session_state.onboarding_step = 0
            st.session_state.page = "Dashboard"
            st.session_state.nav = "Dashboard"
            st.session_state.nav_key = "dashboard"
            st.success("Profile setup complete.")
            st.rerun()

if not st.session_state.is_authenticated:
    render_auth_gate()
    st.stop()

if st.session_state.get("onboarding_step", 0) > 0:
    render_onboarding_flow()
    st.stop()

# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    has_wearable_data = st.session_state.get("wearable_connected", False)
    # Logo
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 1.5rem;'>
        <div style='font-size:2.5rem'></div>
        <div style='font-family: Playfair Display, serif; font-size:1.4rem; font-weight:700;
                    background: linear-gradient(135deg,#c084fc,#f472b6);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
            FitCare AI
        </div>
        <div style='font-size:0.75rem; color:#8888aa; margin-top:2px;'>Your Intelligent Health Coach</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        "<div style='font-size:0.7rem;color:#8888aa;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.4rem'>"
        "Cycle (updates automatically)</div>",
        unsafe_allow_html=True,
    )
    _lp = st.date_input(
        "Last period started",
        value=st.session_state.last_period,
        max_value=datetime.today().date(),
        key="fitcare_last_period",
    )
    _cl = st.slider(
        "Cycle length (days)",
        21,
        35,
        st.session_state.cycle_length,
        key="fitcare_cycle_length",
    )
    st.session_state.last_period = _lp
    st.session_state.cycle_length = _cl

    cycle_info = get_cycle_phase(_lp, _cl)
    phase_color = cycle_info["color"]
    phase_name = cycle_info["phase_name"]

    st.markdown(f"""
    <div style='background:{phase_color}18; border:1px solid {phase_color}44; border-radius:12px;
                padding:0.75rem 1rem; margin-bottom:1.2rem; text-align:center;'>
        <div style='font-size:1.5rem'>{cycle_info["emoji"]}</div>
        <div style='font-size:0.8rem; font-weight:600; color:{phase_color}'>Current phase: {phase_name}</div>
        <div style='font-size:0.7rem; color:#8888aa'>Today is day {cycle_info["cycle_day"]} of {st.session_state.cycle_length}</div>
        <div style='font-size:0.65rem; color:#8888aa;margin-top:4px'>Next period in ~{cycle_info["days_to_next_period"]} days</div>
    </div>
    """, unsafe_allow_html=True)

    # Navigation
    nav_items = [
        ("Dashboard", "dashboard"),
        ("Cycle Tracker", "cycle"),
        ("Diet Planner", "diet"),
        ("Workout Planner", "workout"),
        ("PCOD Risk", "pcos_risk"),
        ("AI Coach", "ai"),
        ("Profile", "profile"),
    ]
    nav_options = [label for label, _ in nav_items]
    nav_label_to_key = {label: key for label, key in nav_items}
    nav_key_to_label = {key: label for label, key in nav_items}
    nav_alias = {"PCOS Risk": "PCOD Risk", "⚕️ PCOS Risk": "PCOD Risk", "⚕️ PCOD Risk": "PCOD Risk"}

    current_nav_label = nav_alias.get(st.session_state.nav, st.session_state.nav)
    if current_nav_label not in nav_options:
        current_nav_label = "Dashboard"

    nav = st.radio(
        "Navigation",
        nav_options,
        index=nav_options.index(current_nav_label),
        label_visibility="collapsed",
    )
    st.session_state.nav = nav
    st.session_state.nav_key = nav_label_to_key[nav]

    # Quick stats
    st.markdown("<div style='font-size:0.7rem;color:#8888aa;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem'>Today's Snapshot</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='display:flex;flex-direction:column;gap:6px;font-size:0.85rem;'>
        <div style='display:flex;justify-content:space-between'>
            <span style='color:#8888aa'>Steps</span>
            <span style='font-weight:600'>{f"{st.session_state.steps:,}" if has_wearable_data else "--"}</span>
        </div>
        <div style='display:flex;justify-content:space-between'>
            <span style='color:#8888aa'>Calories</span>
            <span style='font-weight:600'>{f"{st.session_state.calories_burned} kcal" if has_wearable_data else "--"}</span>
        </div>
        <div style='display:flex;justify-content:space-between'>
            <span style='color:#8888aa'>Water</span>
            <span style='font-weight:600'>{f"{st.session_state.hydration_ml} ml" if has_wearable_data else "--"}</span>
        </div>
        <div style='display:flex;justify-content:space-between'>
            <span style='color:#8888aa'>Energy</span>
            <span style='font-weight:600'>{f"{st.session_state.energy_level}/10" if has_wearable_data else "--"}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    if st.button("Logout", use_container_width=True, key="auth_logout"):
        st.session_state.is_authenticated = False
        st.session_state.auth_view = "landing"
        st.session_state.current_user_email = ""
        st.rerun()

    st.markdown("---")

phase_key = cycle_info["phase_key"]
phase_name = cycle_info["phase_name"]
phase_color = cycle_info["color"]
st.session_state.cycle_day = cycle_info["cycle_day"]
st.session_state.current_phase_key = cycle_info["phase_key"]
st.session_state.days_to_next_period = cycle_info["days_to_next_period"]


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


def render_dashboard_kpi_strip(
    avg_steps: int,
    avg_calories: int,
    sleep_score: float,
    energy_level: int,
) -> None:
    """High-level KPI row above the Last 14 Days chart."""
    st.markdown(
        "<div class='dash-kpi-section-title'>Analytics</div>"
        "<div class='dash-kpi-section-head'>Key metrics</div>",
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4, gap="large")
    specs = [
        ("👟", f"{avg_steps:,}", "Average Steps", "14-day rolling average", "#60a5fa"),
        ("🔥", f"{avg_calories:,} kcal", "Average Calories", "14-day rolling average", "#f59e0b"),
        ("😴", f"{sleep_score:g}/10", "Sleep Score", "Derived from sleep target", "#34d399"),
        ("⚡", f"{energy_level}/10", "Energy Level", "Today's score", "#c084fc"),
    ]
    for col, (emoji, val, label, hint, accent) in zip((c1, c2, c3, c4), specs):
        with col:
            st.markdown(
                f"<div class='dash-kpi-card' style='--kpi-accent: {accent};'>"
                f"<span class='dash-kpi-emoji'>{emoji}</span>"
                f"<div class='dash-kpi-value' style='color: {accent};'>{val}</div>"
                f"<div class='dash-kpi-label'>{label}</div>"
                f"<div class='dash-kpi-hint'>{hint}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
    st.markdown("<div style='height:0.25rem'></div>", unsafe_allow_html=True)


# ─── PAGE: DASHBOARD ──────────────────────────────────────────────────────────

def page_dashboard():
    has_wearable_data = st.session_state.get("wearable_connected", False)

    st.markdown(f"<div class='page-title'>Good morning, {st.session_state.name}</div>", unsafe_allow_html=True)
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
        st.markdown(stat_card("👟", f"{st.session_state.steps:,}" if has_wearable_data else "--", "", "Steps Today", "#60a5fa"), unsafe_allow_html=True)
    with col2:
        st.markdown(
            stat_card("🔥", st.session_state.calories_burned if has_wearable_data else "--", " kcal" if has_wearable_data else "", "Calories Burned", "#f59e0b"),
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(stat_card("⚡", f"{st.session_state.energy_level}" if has_wearable_data else "--", "/10" if has_wearable_data else "", "Energy Score", "#c084fc"), unsafe_allow_html=True)
    with col4:
        st.markdown(stat_card("💧", st.session_state.hydration_ml if has_wearable_data else "--", " ml" if has_wearable_data else "", "Hydration", "#34d399"), unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # Two columns: Progress + Cycle
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Today's Progress</div>", unsafe_allow_html=True)
        if has_wearable_data:
            render_progress_bar(st.session_state.steps, 10000, "#60a5fa", "👟 Steps")
            render_progress_bar(st.session_state.calories_burned, 2000, "#f59e0b", "🔥 Calories Burned")
            render_progress_bar(st.session_state.hydration_ml, hydration_target, "#34d399", "💧 Hydration")
            render_progress_bar(st.session_state.energy_level * 100, 1000, "#c084fc", "⚡ Energy")
        else:
            st.info("Wearable data not connected yet. Stats will appear here after sync.")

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
        if st.button("Save Today's Data", disabled=not has_wearable_data):
            update_data(
                st.session_state.steps,
                st.session_state.calories_burned,
                st.session_state.hydration_ml / 1000,
                st.session_state.energy_level,
            )
            st.success("Today's stats updated.")

    with col_right:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Cycle Phase</div>", unsafe_allow_html=True)

        st.markdown(f"""
        <div style='text-align:center;padding:1rem 0'>
            <div style='font-size:3rem'>{cycle_info["emoji"]}</div>
            <div style='font-size:1.3rem;font-weight:700;color:{phase_color};margin:4px 0'>{phase_name}</div>
            <div style='font-size:0.8rem;color:#8888aa'>Today is day {cycle_info["cycle_day"]} of {st.session_state.cycle_length}</div>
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

    # KPI analytics strip (above Last 14 Days chart)
    st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
    st.subheader("Last 14 Days Progress")
    if has_wearable_data and "daily_data" in st.session_state and not st.session_state.daily_data.empty:
        avg_steps = int(st.session_state.daily_data["steps"].mean())
        avg_calories = int(st.session_state.daily_data["calories"].mean())

        # Sleep Score is derived from recommended sleep hours (no actual sleep log exists)
        sleep_hours = sleep["hours"] if "sleep" in locals() and sleep else get_sleep_recommendation(phase_key)["hours"]
        sleep_score = round(min(max((parse_sleep_hours(sleep_hours) / 8.0) * 10.0, 0.0), 10.0), 1)

        render_dashboard_kpi_strip(
            avg_steps,
            avg_calories,
            sleep_score,
            st.session_state.energy_level,
        )
        chart_df = st.session_state.daily_data.copy()
        chart_df["date"] = pd.to_datetime(chart_df["date"])
        render_progress_chart(chart_df)
    else:
        st.markdown(
            "<div style='text-align:center;padding:2rem 1rem;color:#8888aa;'>--<br/>Connect your wearable to view trend data.</div>",
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


# ─── PAGE: CYCLE TRACKER ──────────────────────────────────────────────────────

_CYCLE_UI_COLORS = {
    "menstrual": "#f472b6",
    "follicular": "#a855f7",
    "ovulation": "#22c55e",
    "luteal": "#f97316",
}

_CYCLE_PHASE_TIPS = {
    "menstrual": "Rest, hydrate, and keep meals light 🌸",
    "follicular": "Great time to start new goals 💪",
    "ovulation": "Peak energy — go for intense workouts ⚡",
    "luteal": "Slow down and focus on recovery 🌿",
}


def page_cycle():
    st.markdown("<div class='page-title'>Cycle Tracker</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle'>Live cycle intelligence — updates daily from your last period & today’s date</div>",
        unsafe_allow_html=True,
    )

    cd = cycle_info["cycle_day"]
    clen = st.session_state.cycle_length
    pk = cycle_info["phase_key"]
    ui_color = _CYCLE_UI_COLORS.get(pk, phase_color)
    tip = _CYCLE_PHASE_TIPS.get(pk, cycle_info["description"])
    days_left = max(0, clen - cd)
    period_line = (
        f"Next period in <b>{days_left} days</b>"
        if days_left > 0
        else "Next period <b>starting soon</b> — listen to your body"
    )
    cycle_progress_f = min(1.0, max(0.0, cd / clen))

    col1, col2 = st.columns([2, 3])

    with col1:
        st.markdown("""
<div style="
    padding: 25px;
    border-radius: 20px;
    background: linear-gradient(135deg, #1e1b4b, #312e81);
    text-align: center;
    margin-top: 20px;
">
""", unsafe_allow_html=True)
        st.markdown("## At a glance")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Cycle day", f"{cd} / {clen}")
        with m2:
            st.metric("Phase", cycle_info["phase_name"])
        with m3:
            st.metric("Next phase", f"{cycle_info['days_to_next']}d")
        st.caption(
            f"~{cycle_info['days_to_next_period']} days until next period start · "
            "Adjust last period & length in the **sidebar** anytime."
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
<div style="
    padding: 25px;
    border-radius: 20px;
    background: linear-gradient(135deg, #1e1b4b, #312e81);
    text-align: center;
    margin-top: 20px;
">
""", unsafe_allow_html=True)
        st.markdown("## Phase map")
        for phase_k, pinfo in CYCLE_PHASES.items():
            is_current = phase_k == pk
            border_style = f"border-left: 3px solid {pinfo['color']};"
            bg = f"background:{pinfo['color']}12;" if is_current else ""
            d0, d1 = pinfo["days"]
            if phase_k == "luteal":
                d1 = clen
            badge = (
                f"<span style='font-size:0.65rem;background:{pinfo['color']};color:white;"
                f"padding:2px 8px;border-radius:100px;margin-left:6px'>You are here</span>"
                if is_current
                else ""
            )
            st.markdown(
                f"""
            <div style='{bg}{border_style}border-radius:12px;padding:0.75rem;margin-bottom:0.5rem;
                        border:1px solid rgba(255,255,255,0.06);'>
                <div style='font-size:0.88rem;font-weight:600;color:{pinfo["color"]}'>
                    {pinfo["emoji"]} {pinfo["name"]}{badge}
                </div>
                <div style='font-size:0.72rem;color:#8888aa;margin-top:4px'>Typical days {d0}–{d1}</div>
            </div>
            """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown(
            f"""
<div style="
    padding: 25px;
    border-radius: 20px;
    background: linear-gradient(135deg, #1e1b4b, #312e81);
    text-align: center;
    margin-top: 20px;
">
    <div style="font-size:3.2rem;line-height:1;margin-bottom:0.35rem;">{cycle_info["emoji"]}</div>
    <h2 style="color:{ui_color};margin:0 0 0.35rem 0;font-size:1.65rem;font-weight:800;
               letter-spacing:-0.02em;font-family: 'DM Sans', sans-serif;">
        {cycle_info["phase_name"]} phase
    </h2>
    <p style="color:#e2e8f0;margin:0.4rem 0;font-size:0.98rem;line-height:1.5;">
        Today is Day <b style="color:#fff;">{cd}</b> of your <b style="color:#fff;">{clen}</b>-day cycle
    </p>
    <p style="color:#94a3b8;margin:0 0 0.5rem 0;font-size:0.9rem;">
        {period_line}
    </p>
    <p style="color:#a5b4fc;margin:0;font-size:0.82rem;line-height:1.5;opacity:0.95;">
        {cycle_info["description"]}
    </p>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("<div style='margin:0.85rem 0 0.35rem 0;font-size:0.75rem;color:#8888aa;text-align:center;'>Cycle progress</div>", unsafe_allow_html=True)
        st.progress(cycle_progress_f)
        st.caption(f"{cycle_info['cycle_progress']}% through this cycle · next: **{cycle_info['next_phase']}** in **{cycle_info['days_to_next']}** days")

        st.markdown("<br>", unsafe_allow_html=True)

        st.info(f"💜 **Insight:** {tip}")

        st.markdown("<br>", unsafe_allow_html=True)

        # Phase tabs
        st.markdown("## Diet & Workout Recommendations")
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

INDIAN_DIET_DATA = {
    "Vegetarian": {
        "Breakfast": [
            ("Poha", 250),
            ("Upma", 300),
            ("Banana + Milk", 200),
        ],
        "Lunch": [
            ("Roti + Dal + Sabzi", 500),
            ("Rice + Rajma", 550),
        ],
        "Dinner": [
            ("Roti + Sabzi", 400),
            ("Khichdi", 350),
        ],
        "Snacks": [
            ("Roasted Chana", 150),
            ("Peanuts", 180),
        ],
    },
    "Vegan": {
        "Breakfast": [
            ("Poha", 250),
            ("Upma", 300),
            ("Fruit Bowl", 200),
        ],
        "Lunch": [
            ("Roti + Dal + Sabzi", 500),
            ("Rice + Chole", 550),
        ],
        "Dinner": [
            ("Khichdi", 350),
            ("Vegetable Soup", 200),
        ],
        "Snacks": [
            ("Makhana", 120),
            ("Peanuts", 180),
        ],
    },
    "Non-Vegetarian": {
        "Breakfast": [
            ("Boiled Eggs + Toast", 300),
            ("Omelette", 250),
        ],
        "Lunch": [
            ("Chicken Curry + Roti", 600),
            ("Rice + Egg Curry", 550),
        ],
        "Dinner": [
            ("Grilled Chicken + Veggies", 450),
            ("Egg Bhurji + Roti", 400),
        ],
        "Snacks": [
            ("Boiled Eggs", 150),
            ("Peanuts", 180),
        ],
    },
}

_MEAL_EMOJI = {"Breakfast": "🍳", "Lunch": "🍛", "Dinner": "🍲", "Snacks": "🍎"}


def _diet_pcos_risk_active() -> bool:
    if st.session_state.get("pcod_risk"):
        return True
    pr = st.session_state.get("pcod_result")
    if not pr:
        return False
    cat = str(pr.get("risk_category", ""))
    return cat in ("Moderate", "High") or float(pr.get("risk_percentage", 0)) >= 40.0


def page_diet():
    st.markdown("<div class='page-title'>Diet Planner</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle'>Indian options, weight goals, cycle-aware macros & PCOS-smart guidance</div>",
        unsafe_allow_html=True,
    )

    diet_type = st.session_state.get("diet_type", "Vegetarian")
    pcos_risk = bool(st.session_state.get("pcos_risk", False))

    diet_data = INDIAN_DIET_DATA
    if diet_type not in diet_data:
        diet_type = "Vegetarian"
        st.session_state.diet_type = diet_type

    phase_diet = cycle_info["diet"]
    phase_cal_suggest = int(phase_diet.get("calories", 2000))

    goal_options = ["Weight Loss", "Maintain", "Weight Gain"]
    _gw = st.session_state.get("diet_weight_goal", "Maintain")
    if _gw not in goal_options:
        _gw = "Maintain"
    goal_idx = goal_options.index(_gw)

    top1, top2, top3 = st.columns([1.15, 1.15, 1])
    with top1:
        choice = st.selectbox(
            "Your diet type",
            ["Vegetarian", "Vegan", "Non-Vegetarian"],
            index=["Vegetarian", "Vegan", "Non-Vegetarian"].index(diet_type)
            if diet_type in ("Vegetarian", "Vegan", "Non-Vegetarian")
            else 0,
            key="diet_planner_type",
        )
        st.session_state.diet_type = choice
    with top2:
        goal = st.selectbox(
            "What is your goal?",
            goal_options,
            index=goal_idx,
            key="diet_weight_goal_select",
        )
        st.session_state.diet_weight_goal = goal
    with top3:
        st.markdown(
            f"<div style='margin-top:1.65rem;font-size:0.85rem;color:#8888aa'>Cycle: "
            f"<strong style='color:{phase_color}'>{phase_name}</strong><br>"
            f"Phase kcal hint: <strong style='color:#a78bfa'>{phase_cal_suggest}</strong></div>",
            unsafe_allow_html=True,
        )

    if goal == "Weight Loss":
        calorie_goal = 1500
    elif goal == "Maintain":
        calorie_goal = 2000
    else:
        calorie_goal = 2500

    if goal == "Weight Loss":
        st.info("Focus on low-calorie, high-fiber foods — dal, vegetables, whole grains, and lean protein.")
    elif goal == "Weight Gain":
        st.info("Focus on high-protein and calorie-dense foods — add nuts, dairy or plant protein, and extra roti/rice as needed.")

    if "extra_food" not in st.session_state:
        st.session_state.extra_food = []

    selected_diet = diet_data[diet_type]
    total_items = 0
    checked_items = 0
    total_calories = 0

    col_log, col_ctx = st.columns([1.65, 1])

    with col_log:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown(
            "<div class='section-title'>Log today’s Indian meals</div>",
            unsafe_allow_html=True,
        )
        st.caption("Tick what you ate — calories add up automatically.")

        for meal, items in selected_diet.items():
            emoji = _MEAL_EMOJI.get(meal, "🍽️")
            st.markdown(f"<div style='height:0.75rem'></div>", unsafe_allow_html=True)
            st.subheader(f"{emoji} {meal}")

            for food, cal in items:
                key = f"{meal}_{food}"
                col1, col2 = st.columns([0.1, 0.9])
                with col1:
                    checked = st.checkbox("", key=key)
                with col2:
                    if checked:
                        st.markdown(
                            f"<s>{food} ({cal} kcal)</s> ✅ Done!",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(f"{food} ({cal} kcal)")

                if checked:
                    checked_items += 1
                    total_calories += cal
                total_items += 1

        progress = checked_items / total_items if total_items > 0 else 0
        st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)
        st.markdown("**Plan completion**", unsafe_allow_html=False)
        st.progress(progress)
        st.caption(f"{checked_items} of {total_items} items completed")

        meal_calories = {}
        for meal, items in selected_diet.items():
            meal_total = 0
            for food, cal in items:
                if st.session_state.get(f"{meal}_{food}"):
                    meal_total += cal
            meal_calories[meal] = meal_total

        if any(meal_calories.values()):
            fig = px.pie(
                names=list(meal_calories.keys()),
                values=list(meal_calories.values()),
                title="Calorie Distribution (Today)",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        if checked_items == total_items and total_items > 0:
            st.markdown(
                """
    <div style='background:rgba(34,197,94,0.15); padding:20px; border-radius:12px; text-align:center;
                border:1px solid rgba(34,197,94,0.35); margin-top:0.75rem;'>

    <h3 style='margin:0 0 0.5rem 0;color:#86efac;'>🎉 Today's Goal Accomplished!</h3>

    <p style='color:#aaa;margin:0;line-height:1.5;'>
    Great job! You completed your full diet plan today 💪
    </p>

    </div>
    """,
                unsafe_allow_html=True,
            )
        elif progress > 0.5:
            st.info("You're doing great! Keep going 💜")
        elif progress > 0:
            st.warning("Good start! Stay consistent 🚀")

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        st.markdown("### ➕ Add what you ate", unsafe_allow_html=True)
        cf1, cf2, cf3 = st.columns([2, 1, 1])
        with cf1:
            custom_food = st.text_input("Food name", placeholder="e.g. Masala dosa", key="diet_custom_name")
        with cf2:
            custom_calories = st.number_input("Calories", min_value=0, max_value=5000, value=0, step=50, key="diet_custom_cal")
        with cf3:
            st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
            if st.button("Add food", key="diet_add_custom"):
                if custom_food and custom_food.strip():
                    st.session_state.extra_food.append((custom_food.strip(), int(custom_calories)))
                    st.rerun()

        if st.session_state.extra_food and st.button("Clear custom items", key="diet_clear_extra"):
            st.session_state.extra_food = []
            st.rerun()

        for food, cal in st.session_state.extra_food:
            total_calories += cal
            st.markdown(f"• **{food}** — {cal} kcal", unsafe_allow_html=False)

        st.markdown("</div>", unsafe_allow_html=True)

        remaining = calorie_goal - total_calories
        st.markdown("### 📊 Daily summary")
        st.caption(f"Target for **{goal}**: **{calorie_goal}** kcal / day")
        m1, m2 = st.columns(2)
        with m1:
            st.metric("Calories consumed", f"{total_calories} kcal")
        with m2:
            st.metric("Remaining", f"{remaining} kcal")

        fig2 = px.bar(
            x=["Consumed", "Remaining"],
            y=[total_calories, max(remaining, 0)],
            title="Calories Overview",
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
        )
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

        if pcos_risk:
            st.warning("⚠️ PCOS risk detected — see tailored food guidance below.")
            st.markdown(
                """
    <div style='background:rgba(168,85,247,0.15); padding:20px; border-radius:12px;
                border:1px solid rgba(168,85,247,0.35); margin-top:0.35rem;'>

    <h4 style='margin:0 0 0.5rem 0;color:#e9d5ff;'>⚠️ PCOS Care Recommendation</h4>

    <p style='color:#aaa;line-height:1.55;font-size:0.9rem;margin:0;'>
    ✔ Low glycemic foods (dal, oats, vegetables)<br>
    ✔ High protein (eggs, paneer, legumes)<br>
    ✔ Avoid sugar & processed food<br>
    ✔ Healthy fats (nuts, seeds)
    </p>

    </div>
    """,
                unsafe_allow_html=True,
            )

        if total_calories < calorie_goal:
            st.success(
                f"You’ve consumed {total_calories} kcal. You can still eat {remaining} kcal."
            )
        elif total_calories == calorie_goal:
            st.info("Perfect! You met your daily goal.")
        else:
            extra = total_calories - calorie_goal
            st.warning(f"You exceeded your goal by {extra} kcal.")

    with col_ctx:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='section-title'>Phase focus · {phase_name}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**{phase_diet['focus']}**")
        st.caption(f"Suggested calories this phase: ~{phase_cal_suggest} kcal")
        macros = phase_diet["macros"]
        st.markdown(
            f"<div style='font-size:0.82rem;color:#8888aa;margin-top:0.5rem'>"
            f"P <strong style='color:#60a5fa'>{macros['protein']}g</strong> · "
            f"C <strong style='color:#34d399'>{macros['carbs']}g</strong> · "
            f"F <strong style='color:#f472b6'>{macros['fat']}g</strong></div>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Prioritise this week</div>", unsafe_allow_html=True)
        for food in phase_diet["foods"][:6]:
            st.markdown(
                f"<div style='font-size:0.86rem;padding:5px 0;border-bottom:1px solid rgba(255,255,255,0.06)'>• {food}</div>",
                unsafe_allow_html=True,
            )
        st.markdown("<div class='section-title' style='margin-top:0.75rem'>Ease off</div>", unsafe_allow_html=True)
        for food in phase_diet["avoid"]:
            st.markdown(
                f"<div style='font-size:0.86rem;color:#fca5a5;padding:5px 0;border-bottom:1px solid rgba(255,255,255,0.06)'>• {food}</div>",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

        hydration_target = get_hydration_target(phase_key, st.session_state.weight)
        st.markdown(
            f"""
        <div class='fit-card'>
            <div class='section-title'>Hydration</div>
            <div style='font-size:1.45rem;font-weight:700;color:#34d399'>{hydration_target} ml</div>
            <div style='font-size:0.8rem;color:#8888aa'>≈ {round(hydration_target/250)} glasses</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if not pcos_risk and not st.session_state.get("pcos_result"):
            st.caption("Complete **PCOS Risk** in the sidebar for tailored low-GI guidance.")


def format_workout_timer(seconds: float) -> str:
    """MM:SS display for workout timer."""
    s = max(0.0, float(seconds))
    mins = int(s // 60)
    secs = int(s % 60)
    return f"{mins:02d}:{secs:02d}"


def _energy_workout_band(energy: int) -> tuple[str, str, list[tuple[str, str, str]]]:
    """Band key, label, and (name, duration, type) rows for 1–10 energy slider."""
    if energy <= 3:
        return (
            "low",
            "Gentle & restorative",
            [
                ("Stretching", "10 min", "flexibility"),
                ("Light Yoga", "15 min", "flexibility"),
                ("Breathing Exercises", "5 min", "mindfulness"),
            ],
        )
    if energy <= 7:
        return (
            "med",
            "Moderate movement",
            [
                ("Brisk Walking", "20 min", "cardio"),
                ("Bodyweight Workout", "15 min", "strength"),
                ("Yoga Flow", "15 min", "flexibility"),
            ],
        )
    return (
        "high",
        "Higher intensity",
        [
            ("HIIT Cardio", "20 min", "cardio"),
            ("Strength Training", "25 min", "strength"),
            ("Core Workout", "15 min", "strength"),
        ],
    )


def _plotly_workout_chart_layout(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white", family="DM Sans"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def _render_workout_progress_charts():
    st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Workout completion</div>", unsafe_allow_html=True)
    st.caption("Built from your exercise checkboxes — daily and weekly views like your diet analytics.")

    hist = st.session_state.get("workout_history") or {}
    records = [
        {"date": d, "completed": int(v.get("completed", 0)), "total": int(v.get("total", 0))}
        for d, v in hist.items()
    ]
    if not records:
        st.info("Complete today’s exercises to start your chart — check back after you log a few sessions.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    tab_d, tab_w = st.tabs(["📅 Daily trend", "📊 Last 7 days"])
    with tab_d:
        fig = px.line(
            df,
            x="date",
            y="completed",
            markers=True,
            title="Daily exercises completed",
            labels={"completed": "Completed", "date": "Date"},
        )
        fig.update_traces(line=dict(width=3))
        _plotly_workout_chart_layout(fig)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with tab_w:
        df_w = df.tail(7)
        fig2 = px.bar(
            df_w,
            x="date",
            y="completed",
            title="Last 7 days — completed count",
            labels={"completed": "Completed", "date": "Date"},
        )
        _plotly_workout_chart_layout(fig2)
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    st.markdown("</div>", unsafe_allow_html=True)


# ─── PAGE: WORKOUT PLANNER ────────────────────────────────────────────────────

def page_workout():
    st.markdown("<div class='page-title'>Workout Planner</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle'>Energy-based sessions, cycle context, timer & charts — aligned with Diet Planner</div>",
        unsafe_allow_html=True,
    )

    phase_workout = cycle_info["workout"]
    energy_default = int(
        st.session_state.get(
            "energy_score",
            st.session_state.get("energy_level", 5),
        )
    )

    col_e1, col_e2 = st.columns([3, 1])
    with col_e1:
        energy = st.slider(
            "⚡ How's your energy today? (1–10)",
            1,
            10,
            energy_default,
            help="Your workout list updates instantly based on this score",
        )
        st.session_state.energy_level = energy
        st.session_state.energy_score = energy
    with col_e2:
        intensity_color = "#34d399" if energy >= 8 else ("#f59e0b" if energy >= 4 else "#f87171")
        st.markdown(
            f"""
        <div style='background:{intensity_color}18;border:1px solid {intensity_color}44;border-radius:12px;
                    padding:0.75rem;text-align:center;margin-top:1rem'>
            <div style='font-size:1.3rem;font-weight:700;color:{intensity_color}'>{energy}/10</div>
            <div style='font-size:0.75rem;color:#8888aa'>{"High 🚀" if energy >= 8 else "Medium 💪" if energy >= 4 else "Low 🌙"}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    band_key, band_label, energy_plan = _energy_workout_band(energy)

    if energy <= 3:
        st.warning("⚡ Low energy — gentle stretching, yoga, and breathwork are perfect today.")
    elif energy >= 8:
        st.success("🔥 High energy — you’re cleared for HIIT, strength, and core work if it feels good.")

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='section-title'>Today’s plan · <span style='color:{phase_color}'>{band_label}</span></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='font-size:0.83rem;color:#8888aa;margin-bottom:1rem'>"
            f"<strong style='color:#e8e8f0'>{phase_name} phase</strong> · Cycle focus: {phase_workout['focus']} · "
            f"Typical intensity: {phase_workout['intensity']}</div>",
            unsafe_allow_html=True,
        )

        total_done = 0
        type_icons = {"cardio": "🏃", "strength": "💪", "flexibility": "🧘", "mindfulness": "🧠", "recovery": "🛁", "power": "⚡"}
        type_colors = {"cardio": "#60a5fa", "strength": "#f472b6", "flexibility": "#34d399",
                       "mindfulness": "#c084fc", "recovery": "#fbbf24", "power": "#f87171"}

        n_plan = len(energy_plan)
        for i, (ex_name, duration, ex_type) in enumerate(energy_plan):
            chk_key = f"workout_{ex_name}"
            col_chk, col_lbl = st.columns([1, 12])
            with col_chk:
                done = st.checkbox("", key=chk_key)
            with col_lbl:
                if done:
                    st.markdown(
                        f"<s>{type_icons.get(ex_type, '🏃')} {ex_name} ({duration})</s> ✅ Done!",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(f"{type_icons.get(ex_type, '🏃')} {ex_name} ({duration})")
            if done:
                total_done += 1

        pct = int(total_done / n_plan * 100) if n_plan else 0
        workout_data = {"Completed": total_done, "Remaining": max(n_plan - total_done, 0)}
        if n_plan > 0:
            fig3 = px.pie(
                names=list(workout_data.keys()),
                values=list(workout_data.values()),
                title="Workout Completion",
            )
            fig3.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
            )
            st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

        st.markdown(
            f"""
        <div style='margin-top:1rem'>
            <div style='display:flex;justify-content:space-between;font-size:0.85rem;margin-bottom:4px'>
                <span style='color:#8888aa'>Session progress</span>
                <span style='font-weight:600'>{total_done}/{n_plan} complete</span>
            </div>
            <div style='background:#1e1e2a;border-radius:8px;height:10px;overflow:hidden'>
                <div style='height:100%;width:{pct}%;background:linear-gradient(90deg,#7c3aed,#a855f7);
                            border-radius:8px;transition:width 0.5s ease'></div>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if total_done == n_plan and n_plan > 0:
            st.success("💪 Great job! You've completed today's workout!")

        today_s = date.today().strftime("%Y-%m-%d")
        if "workout_history" not in st.session_state:
            st.session_state.workout_history = {}
        st.session_state.workout_history[today_s] = {"completed": total_done, "total": n_plan}

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        # Calories from workout
        st.markdown(f"""
        <div class='fit-card'>
            <div class='section-title'>Estimated Burn</div>
            <div style='font-size:2rem;font-weight:700;color:#f59e0b'>
                {180 + energy * 30} <span style='font-size:1rem;color:#8888aa'>kcal</span>
            </div>
            <div style='font-size:0.8rem;color:#8888aa'>Based on energy level {energy}/10</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
        st.markdown("### ⏱ Workout timer", unsafe_allow_html=True)
        st.caption("Start, pause, and reset — timer state is separate from your exercise checkboxes.")

        display_time = float(st.session_state.wo_timer_elapsed)
        if st.session_state.wo_timer_running:
            display_time += time.time() - float(st.session_state.wo_timer_start_ts)

        st.markdown(
            f"""
<h2 style='text-align:center; color:#c084fc; margin:0.35rem 0 0.75rem 0; font-size:2.4rem;
           font-variant-numeric: tabular-nums; letter-spacing:0.04em;'>
{format_workout_timer(display_time)}
</h2>
""",
            unsafe_allow_html=True,
        )

        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            if st.button("▶ Start", key="wo_timer_start", use_container_width=True):
                if not st.session_state.wo_timer_running:
                    st.session_state.wo_timer_running = True
                    st.session_state.wo_timer_start_ts = time.time()
        with tc2:
            if st.button("⏸ Pause", key="wo_timer_pause", use_container_width=True):
                if st.session_state.wo_timer_running:
                    st.session_state.wo_timer_elapsed += time.time() - float(
                        st.session_state.wo_timer_start_ts
                    )
                    st.session_state.wo_timer_running = False
        with tc3:
            if st.button("🔁 Reset", key="wo_timer_reset", use_container_width=True):
                st.session_state.wo_timer_running = False
                st.session_state.wo_timer_start_ts = 0.0
                st.session_state.wo_timer_elapsed = 0.0

        st.markdown("</div>", unsafe_allow_html=True)

    _render_workout_progress_charts()

    if st.session_state.wo_timer_running:
        time.sleep(1)
        st.rerun()


# ─── PAGE: PCOD RISK ──────────────────────────────────────────────────────────

def page_pcod():
    st.markdown("<div class='page-title'>PCOD Risk Assessment</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>ML-powered screening tool — not a medical diagnosis</div>", unsafe_allow_html=True)

    st.markdown("""
    <div style='background:rgba(96,165,250,0.1);border:1px solid rgba(96,165,250,0.3);
                border-radius:12px;padding:0.9rem 1.2rem;margin-bottom:1.5rem;font-size:0.87rem;'>
        ℹ️ <strong>Disclaimer:</strong> This tool uses a machine learning model trained on PCOD symptom patterns for educational purposes only.
        It is NOT a medical diagnosis. Please consult a gynecologist or endocrinologist for proper evaluation.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([2, 3])

    with col1:
        st.markdown("<div class='fit-card'>", unsafe_allow_html=True)

        # ✅ Updated section title
        st.markdown("<div class='section-title'>Enter PCOD Symptoms</div>", unsafe_allow_html=True)

        weight = st.number_input("Weight (kg)", 30.0, 200.0, float(st.session_state.weight), 0.5)
        height = st.number_input("Height (cm)", 100.0, 250.0, float(st.session_state.height), 0.5)

        # ✅ Updated label
        st.markdown("**PCOD Symptom Ratings** (0 = None, 5 = Severe)")

        cycle_irr = st.selectbox("Cycle Irregularity", ["Regular (0)", "Irregular (1)"])
        cycle_irr_val = 1 if "Irregular" in cycle_irr else 0

        # PCOD-related symptoms (same logic, just context updated)
        acne = st.slider("Acne Severity", 0, 5, 2)
        fatigue = st.slider("Fatigue Level", 0, 5, 2)

        hair_thin = st.select_slider(
            "Hair Thinning",
            options=["None (0)", "Mild (1)", "Significant (2)"]
        )
        hair_val = int(hair_thin.split("(")[1].replace(")", ""))

        weight_gain = st.select_slider(
            "Unexplained Weight Gain",
            options=["None (0)", "Mild (1)", "Moderate (2)", "Severe (3)"]
        )
        wg_val = int(weight_gain.split("(")[1].replace(")", ""))

        mood = st.slider("Mood Swings", 0, 5, 2)
        cramps = st.slider("Cramp Severity", 0, 5, 2)

        # ✅ Button updated
        if st.button("Assess PCOD Risk", use_container_width=True):
            result = predict_pcod_risk(   # ⚠️ make sure you rename function also
                weight=weight, height=height,
                cycle_irregular=cycle_irr_val,
                acne_score=acne, fatigue_score=fatigue,
                hair_thinning=hair_val, weight_gain=wg_val,
                mood_swings=mood, cramp_severity=cramps
            )
            st.session_state.pcod_result = result
            st.session_state.pcod_risk = result["risk_category"] in ("Moderate", "High")

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        result = st.session_state.get("pcod_result", None)

        if result is None:
            st.markdown("""
            <div style='display:flex;flex-direction:column;align-items:center;justify-content:center;
                        height:350px;text-align:center;color:#8888aa;'>
                <div style='font-size:4rem;margin-bottom:1rem'>⚕️</div>
                <div style='font-size:1.1rem;font-weight:500;color:#e8e8f0'>Complete the assessment</div>
                <div style='font-size:0.87rem;margin-top:0.5rem'>Fill in your PCOD symptoms and click Assess to see your results</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            risk_pct = result["risk_percentage"]
            risk_cat = result["risk_category"]
            risk_color = result["color"]

            st.markdown("<div class='fit-card'>", unsafe_allow_html=True)
            st.markdown(f"<div class='section-title'>PCOD Risk Assessment Result</div>", unsafe_allow_html=True)

            import plotly.graph_objects as go

            def render_pcod_gauge(score):
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=score,
                    number={'suffix': "%"},
                    gauge={
                        'shape': "angular",
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#f59e0b"},
                        'steps': [
                            {'range': [0, 33], 'color': "#10b981"},
                            {'range': [33, 66], 'color': "#facc15"},
                            {'range': [66, 100], 'color': "#ef4444"}
                        ],
                    },
                    domain={'x': [0, 1], 'y': [0, 1]}
                ))

                fig.update_layout(
                    height=250,
                    margin=dict(l=10, r=10, t=30, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={'color': "white"}
                )

                return fig

            st.plotly_chart(render_pcod_gauge(risk_pct), use_container_width=True)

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
            st.markdown("<div class='section-title'>PCOD Recommendations</div>", unsafe_allow_html=True)

            for rec in result["recommendations"]:
                st.markdown(
                    f"<div style='font-size:0.87rem;padding:5px 0;border-bottom:1px solid rgba(255,255,255,0.05)'>✓ {rec}</div>",
                    unsafe_allow_html=True
                )

            st.markdown(
                f"<div style='font-size:0.75rem;color:#8888aa;margin-top:0.75rem;font-style:italic'>{result['disclaimer']}</div>",
                unsafe_allow_html=True
            )

            st.markdown("</div>", unsafe_allow_html=True)
# ─── PAGE: AI COACH ───────────────────────────────────────────────────────────

def page_ai_coach():
    st.markdown("<div class='page-title'>AI Health Coach</div>", unsafe_allow_html=True)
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

    def _local_health_reply(message: str) -> str:
        msg = (message or "").strip()
        if not msg:
            return "Please ask a specific question."

        lower_msg = msg.lower()
        hydration_target = get_hydration_target(phase_key, st.session_state.weight)
        diet_focus = cycle_info["diet"]["focus"]
        workout_focus = cycle_info["workout"]["focus"]
        workout_intensity = cycle_info["workout"]["intensity"]
        ex_names = [e["name"] for e in cycle_info["workout"]["exercises"][:4]]
        sleep = get_sleep_recommendation(phase_key)
        tip = get_quick_tip(phase_key, st.session_state.energy_level)

        if any(k in lower_msg for k in ["eat", "food", "meal", "diet", "nutrition"]):
            return (
                f"For your {phase_name} phase, prioritize {diet_focus.lower()}. "
                f"Suggested meals: {cycle_info['diet']['meals']['breakfast']} and {cycle_info['diet']['meals']['lunch']}. "
                f"Top foods: {', '.join(cycle_info['diet']['foods'][:4])}."
            )
        if any(k in lower_msg for k in ["workout", "exercise", "train", "gym", "cardio", "strength"]):
            return (
                f"Best focus right now: {workout_focus}. "
                f"Intensity: {workout_intensity}. "
                f"Try this sequence: {', '.join(ex_names)}."
            )
        if any(k in lower_msg for k in ["energy", "tired", "fatigue", "low energy", "exhausted"]):
            return (
                f"Your current energy is {st.session_state.energy_level}/10. "
                f"{tip} Also target ~{hydration_target} ml water and {sleep['hours']} hours sleep."
            )
        if any(k in lower_msg for k in ["sleep", "insomnia", "rest", "recover"]):
            return (
                f"Sleep target for your current phase: {sleep['hours']} hours. "
                f"{sleep['tip']}"
            )
        if any(k in lower_msg for k in ["period", "cycle", "phase", "pms", "cramp"]):
            return (
                f"You are in {phase_name} phase (day {cycle_info['cycle_day']}). "
                f"{cycle_info['description']} Next phase in about {cycle_info['days_to_next']} days."
            )
        if any(k in lower_msg for k in ["pcos", "pcod", "hormone"]):
            risk = st.session_state.pcos_result["risk_category"] if st.session_state.pcos_result else "Not assessed"
            return (
                f"Current PCOS/PCOD risk status: {risk}. "
                f"Keep focus on low-GI meals, consistent movement, 7-8 hours sleep, and stress control. "
                f"If symptoms persist, consult a gynecologist/endocrinologist."
            )

        return (
            "I can help with diet, workouts, cycle health, sleep, hydration, and PCOS guidance. "
            "Ask one specific question (for example: 'What should I eat today?' or 'Best workout for my phase?')."
        )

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

        user_msg = st.text_input(
            "Message",
            value=default_msg,
            placeholder="Ask me anything about your health...",
            key="chat_input",
        )

    with col_send:
        send_clicked = st.button("Send 💬", use_container_width=True)

    if send_clicked and user_msg and user_msg.strip():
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

        # Try backend/API if available, then direct OpenAI, then local smart fallback.
        api_result = None
        call_api_fn = globals().get("call_api")
        if callable(call_api_fn):
            try:
                api_result = call_api_fn("chat", {
                    "message": user_msg,
                    "user_context": user_context,
                    "conversation_history": st.session_state.chat_history[:-1],
                    "api_key": st.session_state.api_key,
                })
            except Exception:
                api_result = None

        if api_result and "reply" in api_result and api_result["reply"]:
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
            except Exception:
                reply = _local_health_reply(user_msg)
        else:
            reply = _local_health_reply(user_msg)

        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.rerun()

    # Clear chat
    if st.session_state.chat_history:
        if st.button("🗑️ Clear conversation"):
            st.session_state.chat_history = []
            st.rerun()


# ─── PAGE: ANALYTICS ──────────────────────────────────────────────────────────

def page_analytics():
    st.markdown("<div class='page-title'>Progress Analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Track your health trends over time</div>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Weight & Energy", "Cycle Analytics", "Wellness Metrics"])

    df_w = pd.DataFrame(st.session_state.weight_log)
    df_e = pd.DataFrame(st.session_state.energy_log)
    if not df_w.empty:
        df_w = df_w.copy()
        df_w["date"] = pd.to_datetime(df_w["date"])
    if not df_e.empty:
        df_e = df_e.copy()
        df_e["date"] = pd.to_datetime(df_e["date"])

    with tab1:
        st.markdown("<div class='section-title'>Weight & energy logs</div>", unsafe_allow_html=True)
        st.caption("The 14-day steps, calories, water, and energy chart lives on the **Dashboard**.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Weight log**")
            st.dataframe(df_w, use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**Energy log**")
            st.dataframe(df_e, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("<div class='section-title'>Cycle snapshot</div>", unsafe_allow_html=True)
        st.markdown(
            f"**{phase_name}** · Today is day {cycle_info['cycle_day']} of {st.session_state.cycle_length} · "
            f"{cycle_info['days_to_next']} days until **{cycle_info['next_phase']}** phase.",
            unsafe_allow_html=False,
        )
        st.progress(cycle_info["cycle_progress"] / 100)
        st.markdown(cycle_info["description"])

    with tab3:
        st.markdown("<div class='section-title'>Daily wellness (stored history)</div>", unsafe_allow_html=True)
        if "daily_data" in st.session_state and not st.session_state.daily_data.empty:
            st.dataframe(st.session_state.daily_data, use_container_width=True, hide_index=True)
        else:
            st.info("No daily wellness history yet. Save stats on the Dashboard to populate this table.")
# ─── PAGE: PROFILE ────────────────────────────────────────────────────────────

def page_profile():
    st.markdown("<div class='page-title'>Your Profile</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Personalize FitCare AI for better recommendations</div>", unsafe_allow_html=True)

    with st.form("profile_form"):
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
        save_profile = st.form_submit_button("Save", use_container_width=True)

    if save_profile:
        # ✅ SAVE VALUES
        st.session_state.name = name
        st.session_state.age = age
        st.session_state.weight = weight
        st.session_state.height = height
        st.session_state.goals = goals
        st.session_state.diet_preference = diet_preference
        st.session_state.last_period = last_period
        st.session_state.cycle_length = cycle_length

        st.success("Your profile is updated successfully")
   

# ─── ROUTER ───────────────────────────────────────────────────────────────────

nav_key = st.session_state.get("nav_key")
if not nav_key:
    nav_lookup = {
        "Dashboard": "dashboard",
        "Cycle Tracker": "cycle",
        "Diet Planner": "diet",
        "Workout Planner": "workout",
        "PCOS Risk": "pcos_risk",
        "PCOD Risk": "pcos_risk",
        "AI Coach": "ai",
        "Profile": "profile",
        "Analytics": "analytics",
        "🏠 Dashboard": "dashboard",
        "🌙 Cycle Tracker": "cycle",
        "🥗 Diet Planner": "diet",
        "🏋️ Workout Planner": "workout",
        "⚕️ PCOS Risk": "pcos_risk",
        "⚕️ PCOD Risk": "pcos_risk",
        "🧠 AI Coach": "ai",
        "⚙️ Profile": "profile",
        "📈 Analytics": "analytics",
    }
    nav_key = nav_lookup.get(st.session_state.nav, "dashboard")

if nav_key == "dashboard":
    page_dashboard()
elif nav_key == "cycle":
    page_cycle()
elif nav_key == "diet":
    page_diet()
elif nav_key == "workout":
    page_workout()
elif nav_key == "pcos_risk":
    page_pcod()
elif nav_key == "ai":
    page_ai_coach()
elif nav_key == "profile":
    page_profile()
elif nav_key == "analytics":
    page_analytics()

# Footer
st.markdown(
    "<div style='text-align: center; opacity: 0.7;'>FitCare AI</div>",
    unsafe_allow_html=True
)
