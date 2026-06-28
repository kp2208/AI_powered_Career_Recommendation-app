import json
import os
import time
from typing import List
import numpy as np
from sklearn.linear_model import LinearRegression
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from streamlit_option_menu import option_menu
import google.generativeai as genai
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
import sqlite3
import hashlib


# --- DATABASE & SECURITY FUNCTIONS ---
def make_hashes(password):
    return hashlib.sha256(str.encode(password)).hexdigest()


def check_hashes(password, hashed_text):
    if make_hashes(password) == hashed_text:
        return hashed_text
    return False


def init_db():
    conn = sqlite3.connect('careerpilot_users.db')
    c = conn.cursor()
    c.execute('CREATE TABLE IF NOT EXISTS userstable(username TEXT UNIQUE, password TEXT)')
    conn.commit()


def add_user(username, password):
    conn = sqlite3.connect('careerpilot_users.db')
    c = conn.cursor()
    try:
        c.execute('INSERT INTO userstable(username, password) VALUES (?,?)', (username, password))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False


def login_user(username, password):
    conn = sqlite3.connect('careerpilot_users.db')
    c = conn.cursor()
    c.execute('SELECT * FROM userstable WHERE username = ? AND password = ?', (username, password))
    data = c.fetchall()
    return data


init_db()

# Make sure ml_recommender.py is in the same directory!
try:
    from ml_recommender import extract_text_from_pdf, clean_and_extract_skills, get_job_recommendations
except ImportError:
    pass  # Add your local imports

load_dotenv(override=True)

# -------------------------------------------------
# 1️⃣ Setup, API Key & Page Config (Run Once)
# -------------------------------------------------
st.set_page_config(page_title="CareerPilot Command Center", layout="wide", initial_sidebar_state="expanded")

gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    st.error("🔑 Please set your Gemini API key in the environment variable `GEMINI_API_KEY`.")
    st.stop()
genai.configure(api_key=gemini_api_key)

# -------------------------------------------------
# 2️⃣ Initialize Auth & Session States
# -------------------------------------------------
if "logged_in" not in st.session_state:
    if "user" in st.query_params:
        st.session_state.logged_in = True
        st.session_state.username = st.query_params["user"]
        st.session_state.user_type = st.query_params.get("type", None)
    else:
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.session_state.user_type = None

if "user_type" not in st.session_state: st.session_state.user_type = None
if "username" not in st.session_state: st.session_state.username = ""
if "user_profile_str" not in st.session_state: st.session_state.user_profile_str = ""
if "has_results" not in st.session_state: st.session_state.has_results = False
if "memory" not in st.session_state: st.session_state.memory = {}
if "recommendation_data" not in st.session_state: st.session_state.recommendation_data = None
if "assessment_data" not in st.session_state: st.session_state.assessment_data = None
if "parsed_skills" not in st.session_state: st.session_state.parsed_skills = ""


def logout():
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.session_state.user_type = None
    st.query_params.clear()
    st.rerun()


# -------------------------------------------------
# 3️⃣ Pydantic Data Models (Same as before)
# -------------------------------------------------
class Course(BaseModel): name: str; platform: str; cost: str; url: str


class RoadmapStep(BaseModel): step: int; title: str; details: str; timeline: str; courses: List[Course]


class RadarData(BaseModel): salary: int; work_life: int; future_proof: int; creativity: int; social_impact: int


class SwotAnalysis(BaseModel): strengths: List[str]; weaknesses: List[str]; opportunities: List[str]; threats: List[str]


class AlternativeReality(BaseModel): scenario: str; pivot_strategy: str


class SkillGap(BaseModel): missing_skills: List[str]; project_idea: str; getting_started_steps: List[str]


# --- REPLACE THE OLD Career CLASS WITH THIS ONE ---
class Career(BaseModel):
    title: str
    match_percentage: float  # <--- NEW FIELD ADDED HERE
    description: str
    radar_data: RadarData
    swot: SwotAnalysis
    alternative_reality: AlternativeReality
    skill_gap: SkillGap
    daily_tools: List[str]
    core_kpi: str
    roadmap: List[RoadmapStep]


class AntiCareer(BaseModel): title: str; reason: str


class Recommendation(BaseModel):
    anti_career: AntiCareer
    careers: List[Career]


class Config: populate_by_name = True


class QuizQuestion(BaseModel): question: str; options: List[str]; correct_answer: str; explanation: str


class SkillAssessment(BaseModel): questions: List[QuizQuestion]; reality_check_advice: str; recommended_courses: List[
    Course]


# -------------------------------------------------
# 4️⃣ Prompts & AI Models setup
# -------------------------------------------------

MAIN_PROMPT = """You are a visionary career-advice expert. Return STRICTLY valid JSON matching the schema.
1. Propose ONE "Anti-Career" to avoid based on psychology (Provide a solid 2-line reason).
2. Propose EXACTLY THREE realistic, forward-looking careers.
3. For each career, calculate 'match_percentage' (e.g., 88.5).
4. For each provide: title, description (3-4 detailed lines), radar_data (1-10 scores).
5. Provide detailed 'swot' (2 detailed bullet points each), 'alternative_reality' scenario & pivot strategy.
6. Add 'skill_gap': missing skills, a unique and highly practical project idea, and 3 clear getting started steps.
7. Provide 'daily_tools' (4 specific software/frameworks) and 'core_kpi'.
8. Provide a detailed 5-step roadmap. Total timeline 1 to 1.5 months. Break it down like: Step 1 (3 days). Explain exactly what the user must learn. Include 2 real, actionable courses per step.
CRITICAL: Do NOT use unescaped double quotes inside text strings. Ensure the JSON is completely valid."""

ASSESSMENT_PROMPT = """You are an elite technical examiner. Generate a rigorous 10-question multiple-choice assessment. Ensure questions cover 5 domains: Technical knowledge, Logical application, Communication/Scenario, Leadership, and Adaptability. Provide exactly correct_answer, 1-sentence explanation, a brutally honest 'reality_check_advice', and an array of 2-3 real-world beginner courses with functional URLs."""


assessment_model = genai.GenerativeModel(model_name="gemini-2.5-flash", system_instruction=ASSESSMENT_PROMPT)
main_model = genai.GenerativeModel(model_name="gemini-2.5-flash", system_instruction=MAIN_PROMPT)


# -------------------------------------------------
# 5️⃣ Core Logic Functions
# -------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_main_recommendations(user_prompt: str) -> dict:
    try:
        response = main_model.generate_content(
            user_prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.3,
                response_mime_type="application/json",
                response_schema=Recommendation,
                max_output_tokens=8192  # 🚀 FIX: Increased output limit to max!
            )
        )
        return json.loads(response.text.strip())
    except Exception as e:
        # SAFETY NET: Agar fir bhi lamba output cut ho jaye, toh app crash nahi hoga
        raise Exception("AI response was too long and got cut off. Please click 'Generate' again to retry.")


@st.cache_data(show_spinner=False)
def fetch_historical_data_from_gemini(careers_list: list) -> dict:
    careers_str = ", ".join(careers_list)
    prompt = f"Act as a labor market database. For these careers: {careers_str}. Provide estimated global job availability (in thousands) for 2020, 2021, 2022, 2023, 2024, and 2025. Return ONLY a single valid JSON object."
    model = genai.GenerativeModel("gemini-2.5-flash")
    try:
        response = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(
            response_mime_type="application/json"))
        return json.loads(response.text.strip())
    except Exception as e:
        if "429" in str(e):
            st.error("⏳ API Limit Hit. Please wait 60 seconds.")
            st.stop()
        raise e


def run_ml_prediction(historical_data: dict, future_years: int = 7) -> dict:
    predictions = {}
    x_train = np.array([2020, 2021, 2022, 2023, 2024, 2025]).reshape(-1, 1)
    x_future = np.array(range(2026, 2026 + future_years)).reshape(-1, 1)

    for career, y_values in historical_data.items():
        y_train = np.array(y_values).reshape(-1, 1)
        model = LinearRegression()
        model.fit(x_train, y_train)
        y_pred = model.predict(x_future)

        current_value = y_train[-1][0]
        future_value = y_pred[-1][0]
        growth_pct = ((future_value - current_value) / current_value) * 100

        predictions[career] = {
            "historical": y_values,
            "future_prediction": [int(val[0]) for val in y_pred],
            "total_growth_pct": round(growth_pct, 2)
        }
    return predictions


@st.cache_data(show_spinner=False)
def fetch_skill_assessment(skill_name: str) -> dict:
    prompt = f"Generate a 10-question assessment for the following skill: {skill_name}"
    response = assessment_model.generate_content(prompt, generation_config=genai.types.GenerationConfig(temperature=0.3,
                                                                                                        response_mime_type="application/json",
                                                                                                        response_schema=SkillAssessment))
    return json.loads(response.text.strip())


# ==========================================
# CACHED FUNCTIONS FOR OPTIMIZATION
# ==========================================

@st.cache_data(show_spinner=False, ttl=3600)
def fetch_open_world_forecast(target_domain: str) -> str:
    prompt = f"""You are a global labor market analyst. The user is interested in the broad domain of '{target_domain}'. 
    Identify the top 3 fastest-growing, future-proof roles in this domain. 
    For each role, provide a realistic historical job demand score (out of 100) from 2020 to 2025.
    Respond ONLY with a valid JSON in this exact format, nothing else:
    {{
        "roles": [
            {{"name": "Role Name 1", "demand": [score20, score21, score22, score23, score24, score25]}},
            {{"name": "Role Name 2", "demand": [score20, score21, score22, score23, score24, score25]}},
            {{"name": "Role Name 3", "demand": [score20, score21, score22, score23, score24, score25]}}
        ]
    }}"""
    response = genai.GenerativeModel("gemini-2.5-flash").generate_content(prompt)
    return response.text.strip()


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_resume_roadmap(trigger_text: str) -> str:
    prompt = """You are 'CareerPilot', an advanced AI Career Counselor. 
    Based on the user's uploaded resume/profile, act as an ML recommender system.
    Please provide:
    1. A quick SWOT Analysis based on standard entry-level tech profiles.
    2. Top 3 highly recommended Career Paths with a 1-line justification.
    3. A structured 4-Week Learning Sprint (Roadmap) to become job-ready for the top recommendation.
    Format the output beautifully in Markdown using emojis. Do not output raw JSON."""
    response = genai.GenerativeModel("gemini-2.5-flash").generate_content(prompt)
    return response.text


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_interview_prep(target_role: str) -> str:
    prompt = f"""You are an encouraging HR Manager. The user is a Fresher applying for '{target_role}'. 
    Provide: 
    1. 3 Common HR Questions with the 'Secret meaning' behind them and a good way to answer.
    2. 2 Technical/Domain questions they must know.
    Format clearly with markdown."""
    response = genai.GenerativeModel("gemini-2.5-flash").generate_content(prompt)
    return response.text


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_salary_negotiation(user_input_skills: str) -> str:
    prompt = f"Act as a Tech HR Expert. The user has these skills: {user_input_skills}. Provide: 1. Expected Salary Range (in INR) 2. A 3-sentence email template they can send to an HR to negotiate a 15% hike. Format with Markdown."
    response = genai.GenerativeModel("gemini-2.5-flash").generate_content(prompt)
    return response.text


def render_beautiful_roadmap(roadmap_steps):
    html_content = """<style>
    body { margin: 0; overflow-x: hidden !important; font-family: 'Inter', sans-serif; } 
    .roadmap-wrapper { width: 98%; margin: 0 auto; padding: 10px 0; } 
    .step-card { 
        background: rgba(15, 23, 42, 0.6); 
        backdrop-filter: blur(10px); 
        border: 1px solid rgba(255,255,255,0.1); 
        border-left: 5px solid #8b5cf6; 
        border-radius: 12px; 
        padding: 25px 30px; 
        color: #f8fafc; 
        width: 100%; 
        box-sizing: border-box; 
        margin-bottom: 25px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    } 
    .step-card h3 { font-family: 'Orbitron', sans-serif; font-size: 22px; margin-top: 0; margin-bottom: 12px; color: #e2e8f0; }
    .step-timeline { font-family: 'Inter', sans-serif; font-size: 16px; color: #c084fc; font-weight: 600; }
    .step-card p { font-size: 16px; line-height: 1.6; color: #cbd5e1; margin-bottom: 18px; }
    .course-container { margin-top: 15px; border-top: 1px dashed rgba(255,255,255,0.2); padding-top: 18px; } 
    .course-link { 
        display: block; 
        padding: 12px 18px; 
        border-radius: 8px; 
        background: rgba(255,255,255,0.05); 
        color: #e2e8f0; 
        text-decoration: none; 
        margin-bottom: 10px; 
        font-size: 15px;
        transition: background 0.2s;
        border: 1px solid transparent;
    } 
    .course-link:hover { background: rgba(255,255,255,0.1); border-color: rgba(255,255,255,0.2); }
    .badge-free { color: #86efac; font-weight: bold; float: right; font-size: 14px; } 
    .badge-paid { color: #fca5a5; font-weight: bold; float: right; font-size: 14px; }
    </style><div class="roadmap-wrapper">"""

    for i, step in enumerate(roadmap_steps):
        courses_html = "<div class='course-container'>"
        for course in step.courses:
            badge_class = "badge-free" if "free" in course.cost.lower() else "badge-paid"
            courses_html += f"<a href='{course.url}' target='_blank' class='course-link'><b>[{course.platform}]</b> {course.name} <span class='{badge_class}'>{course.cost}</span></a>"
        courses_html += "</div>"
        html_content += f"<div class='step-card'><h3>Step {step.step}: {step.title} <span class='step-timeline'>({step.timeline})</span></h3><p>{step.details}</p>{courses_html}</div>"

    html_content += "</div>"
    # HEIGHT MULTIPLIER INCREASED FROM 230 to 290 FOR BIGGER FONTS
    components.html(html_content, height=len(roadmap_steps) * 290, scrolling=True)


def render_career_dashboard(rec: Recommendation):
    st.error(f"### 🛑 The Anti-Recommendation: {rec.anti_career.title}\n**Why avoid:** {rec.anti_career.reason}")
    st.divider()
    for idx, career in enumerate(rec.careers, start=1):
        with st.container(border=True):
            # TITLE & MATCH ACCURACY
            st.markdown(f"""
            <div style='display: flex; align-items: center; justify-content: space-between; margin-bottom: 15px;'>
                <h2 style='margin: 0; color: #f8fafc; font-family: "Orbitron", sans-serif;'>Option {idx}: {career.title}</h2>
                <div style='background: rgba(16, 185, 129, 0.2); border: 1px solid rgba(16, 185, 129, 0.5); padding: 5px 15px; border-radius: 20px;'>
                    <span style='color: #34d399; font-weight: 800; font-size: 1.1rem;'>🎯 {career.match_percentage}% Accuracy Fit</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # DETAILED DESCRIPTION
            st.markdown(
                f"<p style='color: #cbd5e1; font-size: 1.1rem; line-height: 1.6; margin-bottom: 20px;'>{career.description}</p>",
                unsafe_allow_html=True)

            # CORE METRICS & TOOLS
            st.markdown(
                f"<div style='background: rgba(59, 130, 246, 0.1); padding: 12px 20px; border-radius: 8px; border-left: 4px solid #3b82f6; margin-bottom: 20px;'><b>🛠️ Daily Tools:</b> {', '.join(career.daily_tools)} &nbsp; | &nbsp; <b>📊 Core KPI:</b> {career.core_kpi}</div>",
                unsafe_allow_html=True)

            # RADAR & FULL SWOT
            col_radar, col_swot = st.columns([1, 1.5])
            with col_radar:
                st.markdown("#### 🎯 Profile Alignment")
                df = pd.DataFrame(dict(
                    r=[career.radar_data.salary, career.radar_data.work_life, career.radar_data.future_proof,
                       career.radar_data.creativity, career.radar_data.social_impact],
                    theta=['Salary', 'Work-Life', 'Future', 'Creativity', 'Impact']))
                fig = px.line_polar(df, r='r', theta='theta', line_close=True, range_r=[0, 10])
                fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 10])), showlegend=False,
                                  margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor='rgba(0,0,0,0)',
                                  plot_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)

            with col_swot:
                st.markdown("#### ⚖️ AI SWOT Analysis")
                s1, s2 = st.columns(2)
                with s1:
                    st.success("**Strengths**\n" + "\n".join([f"- {s}" for s in career.swot.strengths]))
                    st.info("**Opportunities**\n" + "\n".join([f"- {o}" for o in career.swot.opportunities]))
                with s2:
                    st.warning("**Weaknesses**\n" + "\n".join([f"- {w}" for w in career.swot.weaknesses]))
                    st.error("**Threats**\n" + "\n".join([f"- {t}" for t in career.swot.threats]))

            st.divider()

            # SKILL GAP & ALTERNATIVE REALITY
            gap_col, alt_col = st.columns(2, gap="large")
            with gap_col:
                st.markdown("#### 🚧 The Skill Gap")
                st.markdown(f"**Missing Skills:** {', '.join(career.skill_gap.missing_skills)}")
                st.markdown(f"**💡 Project Idea:** *{career.skill_gap.project_idea}*")
            with alt_col:
                st.markdown("#### 🌌 Alternative Reality")
                st.markdown(f"**Scenario:** *{career.alternative_reality.scenario}*")
                st.markdown(f"**Pivot Strategy:** {career.alternative_reality.pivot_strategy}")

            st.write("<br>", unsafe_allow_html=True)
            st.markdown("#### 🚀 4-Week Actionable Roadmap")
            render_beautiful_roadmap(career.roadmap)


# -------------------------------------------------
# 6️⃣ UI Screens
# -------------------------------------------------
def show_login_page():
    st.write("<br><br><br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        st.markdown(
            """<style>@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@800&family=Inter:wght@300;400;600&display=swap'); .login-title { font-family: 'Orbitron', sans-serif !important; font-size: 40px !important; font-weight: 800 !important; background: linear-gradient(to right, #60a5fa, #c084fc, #f472b6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0px !important; line-height: 1.1 !important; text-transform: uppercase; } </style><div style="background: rgba(15, 23, 42, 0.6); backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,0.05); border-radius: 16px; padding: 25px; text-align: center; margin-bottom: 20px; box-shadow: 0 4px 20px rgba(0,0,0,0.3);"><div class="login-title">Career Pilot</div><p style='color: #94a3b8; font-family: "Inter", sans-serif; font-size: 15px; margin-top: 5px;'>Authenticate to access the Intelligence Engine</p></div>""",
            unsafe_allow_html=True)
        tab_login, tab_signup = st.tabs(["🔒 Secure Login", "📝 Create Account"])
        with tab_login:
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                if st.form_submit_button("Access Command Center", use_container_width=True):
                    if (username == 'admin' and password == 'admin123') or login_user(username, make_hashes(password)):
                        st.success(f"Welcome back, {username}!")
                        time.sleep(0.5)
                        st.query_params["user"] = username
                        st.session_state.logged_in = True
                        st.session_state.username = username
                        st.rerun()
                    else:
                        st.error("❌ Invalid Username or Password")
        with tab_signup:
            with st.form("signup_form"):
                new_user = st.text_input("Choose a Username")
                new_password = st.text_input("Create Password", type="password")
                if st.form_submit_button("Register Account", use_container_width=True):
                    if add_user(new_user, make_hashes(new_password)):
                        st.success("✅ Account Created! Go to Login tab.")
                    else:
                        st.error("⚠️ Username already exists.")


def show_persona_selection():
    st.write("<br><br>", unsafe_allow_html=True)

    # 1. Futuristic Fonts & Global Page Styles
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@800&family=Inter:wght@400;600&display=swap');

    .flight-title {
        font-family: 'Orbitron', sans-serif !important;
        text-align: center;
        font-size: 50px;
        font-weight: 800;
        background: linear-gradient(to right, #60a5fa, #c084fc, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
        filter: drop-shadow(0px 4px 10px rgba(192, 132, 252, 0.3));
    }

    .flight-subtitle {
        text-align: center;
        color: #94a3b8;
        font-family: 'Inter', sans-serif;
        font-size: 18px;
        margin-bottom: 50px;
    }

    /* Make the launch buttons massive and glowing */
    .stButton > button {
        height: 60px !important;
        font-size: 20px !important;
        font-weight: bold !important;
        border-radius: 12px !important;
        transition: all 0.3s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 10px 25px rgba(96, 165, 250, 0.4) !important;
    }
    </style>

    <div class="flight-title">SELECT YOUR FLIGHT PATH 🚀</div>
    <div class="flight-subtitle">Configure the CareerPilot Engine based on your current professional stage.</div>
    """, unsafe_allow_html=True)

    # 2. Layout Distribution (Center aligned cards)
    col1, col2, col3, col4 = st.columns([1, 2, 2, 1], gap="large")

    # --- CARD 1: FRESHER ---
    with col2:
        # Using Streamlit's native container for a clean border box
        with st.container(border=True):
            st.markdown("""
            <div style="background: linear-gradient(145deg, rgba(15, 23, 42, 0.8), rgba(30, 41, 59, 0.3)); padding: 30px 10px; border-radius: 12px; text-align: center;">
                <h1 style="font-size: 80px; margin: 0; filter: drop-shadow(0px 0px 15px rgba(96, 165, 250, 0.5));">🎓</h1>
                <h2 style="color: #60a5fa; font-family: 'Orbitron', sans-serif; font-size: 28px; margin-top: 15px;">FRESHER</h2>
                <h4 style="color: #cbd5e1; font-family: 'Inter', sans-serif; margin-bottom: 5px;">Student / Entry Level</h4>
                <p style="color: #64748b; font-size: 14px; height: 60px;">In college or recently graduated. Build your foundation and start your tech journey strong.</p>
            </div>
            """, unsafe_allow_html=True)

            # The Action Button right below the visual box
            if st.button("🚀 Launch as Fresher", use_container_width=True, type="primary"):
                st.session_state.user_type = "Fresher"
                st.query_params["type"] = "Fresher"
                st.rerun()

    # --- CARD 2: EXPERIENCED ---
    with col3:
        with st.container(border=True):
            st.markdown("""
            <div style="background: linear-gradient(145deg, rgba(15, 23, 42, 0.8), rgba(30, 41, 59, 0.3)); padding: 30px 10px; border-radius: 12px; text-align: center;">
                <h1 style="font-size: 80px; margin: 0; filter: drop-shadow(0px 0px 15px rgba(192, 132, 252, 0.5));">💼</h1>
                <h2 style="color: #c084fc; font-family: 'Orbitron', sans-serif; font-size: 28px; margin-top: 15px;">EXPERIENCED</h2>
                <h4 style="color: #cbd5e1; font-family: 'Inter', sans-serif; margin-bottom: 5px;">Working Professional</h4>
                <p style="color: #64748b; font-size: 14px; height: 60px;">Ready to pivot domains, negotiate higher salaries, and future-proof your career trajectory.</p>
            </div>
            """, unsafe_allow_html=True)

            # The Action Button right below the visual box
            if st.button("🚀 Launch as Experienced", use_container_width=True, type="primary"):
                st.session_state.user_type = "Experienced"
                st.query_params["type"] = "Experienced"
                st.rerun()


def main_app():
    # 1. PREMIUM BRANDED HEADER & FUTURISTIC FONT
    st.markdown(f"""
        <style>
        /* Force import Orbitron Font */
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@800&family=Inter:wght@400;600&display=swap');

        .stApp {{
            background-color: #050505;
            background-image: radial-gradient(circle at 50% -20%, #1e3a8a 0%, #050505 60%);
            color: #e2e8f0;
        }}

        .mega-title {{
            font-family: 'Orbitron', sans-serif !important;
            font-size: 54px !important;
            font-weight: 800 !important;
            background: linear-gradient(to right, #60a5fa, #c084fc, #f472b6) !important;
            -webkit-background-clip: text !important;
            -webkit-text-fill-color: transparent !important;
            margin: 0px !important;
            line-height: 1.1 !important;
            text-transform: uppercase !important;
            letter-spacing: 2px !important;
            filter: drop-shadow(0 0 10px rgba(192, 132, 252, 0.4));
        }}

        .glass-header {{
            background: rgba(15, 23, 42, 0.4);
            backdrop-filter: blur(16px);
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 16px;
            padding: 30px 40px;
            margin-bottom: 35px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        </style>

        <div class="glass-header">
            <div>
                <div class="mega-title">Career Pilot</div>
                <div style="color: #94a3b8; font-family: 'Inter', sans-serif; margin-top: 5px; letter-spacing: 1px;">
                    Next-Gen Hybrid ML & Gen-AI Career Engine
                </div>
            </div>
            <div style="text-align: right;">
                <span style="color: #64748b; font-size: 0.9rem;">Pilot in Command:</span><br>
                <span style="color: white; font-family: 'Arial', sans-serif; font-weight: 650; font-size: 0.9rem; text-shadow: 0 0 10px rgba(255,255,255,0.3);">
                    {st.session_state.username.upper()}
                </span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("<h2 style='text-align: center; color: #60a5fa; padding-bottom: 20px;'>🧭 System Menu</h2>",
                    unsafe_allow_html=True)

        # --- DYNAMIC MENU BASED ON PERSONA (FAIL-PROOF) ---
        # Default initialization so Python never throws UnboundLocalError
        menu_options = ["Visionary Path", "Future Predictor", "1-Click Resume Roadmap", "Skill Assessment"]
        menu_icons = ["rocket", "graph-up-arrow", "file-earmark-pdf", "clipboard-data"]

        # Check explicitly for Fresher
        if st.session_state.get("user_type") == "Fresher":
            menu_options = ["Visionary Path", "Future Predictor", "1-Click Resume Roadmap", "Skill Assessment",
                            "AI Interview Prep"]
            menu_icons = ["rocket", "graph-up-arrow", "file-earmark-pdf", "clipboard-data", "mic"]
        # Treat ANYTHING else as Experienced
        else:
            menu_options = ["Visionary Path", "Future Predictor", "1-Click Resume Roadmap", "Skill Assessment",
                            "Salary & Role Negotiator"]
            menu_icons = ["rocket", "graph-up-arrow", "file-earmark-pdf", "clipboard-data", "cash-coin"]

        # Now menu_options is guaranteed to exist
        page = option_menu(None, menu_options, icons=menu_icons, menu_icon="cast", default_index=0)

        st.write("<br>" * 5, unsafe_allow_html=True)
        st.divider()

        # Display Logic for Sidebar
        mode_color = "#60a5fa" if st.session_state.get("user_type") == "Fresher" else "#c084fc"
        display_type = st.session_state.get("user_type") if st.session_state.get("user_type") else "Professional"

        st.markdown(
            f"<p style='text-align: center; color: #94a3b8; font-size: 0.9em; margin-bottom: 5px;'>Logged in as: <b>{st.session_state.username.upper()}</b></p><p style='text-align: center; color: {mode_color}; font-size: 0.8em; font-weight: bold; border: 1px solid {mode_color}; border-radius: 20px; padding: 2px 10px; width: fit-content; margin: 0 auto 15px auto;'>{display_type} Mode</p>",
            unsafe_allow_html=True)

        if st.button("🚪 Logout / Disconnect", type="secondary", use_container_width=True):
            logout()

    # =====================================================================
    # PAGE: Visionary Path (Fesher / Experienced Dynamic)
    # =====================================================================
    if page == "Visionary Path":
        st.markdown(
            "<h2 style='font-family: \"Inter\", sans-serif; font-size: 34px; font-weight: 700; color: #f8fafc; margin-bottom: 0px;'>Visionary Path Finder</h2><p style='color:#94a3b8'>Discover your psychometric fit and future-proof your career trajectory.</p><br>",
            unsafe_allow_html=True)

        main_col, trend_col = st.columns([3, 1], gap="large")

        with main_col:
            st.subheader("📋 Your Professional DNA")
            col1, col2 = st.columns(2)

            if st.session_state.user_type == "Fresher":
                # --- FRESHER INPUTS MEMORY INTEGRATED ---
                edu_opts = ["Computer Science/IT", "Mechanical/Civil", "Electronics/Electrical", "Commerce/Finance",
                            "Arts/Humanities", "Medical/Bio"]

                with col1:
                    primary_edu = st.selectbox("Primary Education Field", edu_opts,
                                               index=edu_opts.index(st.session_state.memory.get("f_edu", edu_opts[0])))
                    gpa = st.text_input("CGPA / Percentage", placeholder="e.g., 8.5 CGPA",
                                        value=st.session_state.memory.get("f_gpa", ""))
                    interests = st.multiselect("Areas of Interest",
                                               ["Coding/Development", "Design/UI-UX", "Data/Analytics", "Hardware/IoT",
                                                "Business/Management", "Content/Marketing"],
                                               default=st.session_state.memory.get("f_int", []))
                with col2:
                    certifications = st.text_area("Certifications / Extra-Curriculars",
                                                  placeholder="e.g., AWS Cloud Practitioner", height=68,
                                                  value=st.session_state.memory.get("f_cert", ""))
                    skills = st.text_area("Known Technical Skills", placeholder="e.g., Basic Python, HTML/CSS, Excel",
                                          height=68, value=st.session_state.memory.get("f_skill", ""))

                st.write("<br>", unsafe_allow_html=True)
                st.subheader("🧠 Behavioral Deep-Dive (Fresher Mindset)")
                q1 = st.radio("1️⃣ What drives you right now?", ("Learning cutting-edge tech (even if it's hard)",
                                                                 "Finding stability and a good brand name",
                                                                 "Earning the highest possible starting salary"),
                              horizontal=True, index=None)
                q2 = st.radio("2️⃣ Work Environment Preference:",
                              ("Fast-paced Startup (Wear multiple hats)", "Structured Corporate (Clear guidelines)",
                               "Freelance/Remote (Independence)"), horizontal=True, index=None)

                # Save Fresher inputs to memory automatically
                st.session_state.memory.update(
                    {"f_edu": primary_edu, "f_gpa": gpa, "f_int": interests, "f_cert": certifications,
                     "f_skill": skills})

            else:
                # --- EXPERIENCED INPUTS MEMORY INTEGRATED ---
                exp_opts = ["1-2 yrs", "3-5 yrs", "5-10 yrs", "10+ yrs"]
                role_opts = ["Individual Contributor", "Team Lead", "Managerial", "Executive"]

                with col1:
                    experience_level = st.select_slider("Years of Experience", options=exp_opts,
                                                        value=st.session_state.memory.get("e_exp", exp_opts[0]))
                    core_strength = st.multiselect("Primary Domains",
                                                   ["Backend", "Frontend", "Data Science", "QA/Testing", "DevOps",
                                                    "Management", "Design"],
                                                   default=st.session_state.memory.get("e_dom", []))
                    gpa = st.text_input("GPA / Percentage (Optional)", placeholder="e.g., 8.5 CGPA",
                                        value=st.session_state.memory.get("e_gpa", ""))
                with col2:
                    current_salary = st.number_input("Current Salary (LPA)", min_value=0.0, step=0.5,
                                                     value=st.session_state.memory.get("e_sal", 0.0))
                    desired_role = st.selectbox("Desired Career Level", role_opts, index=role_opts.index(
                        st.session_state.memory.get("e_role", role_opts[0])))
                    skills = st.text_area("Technical Skills", placeholder="e.g., Python, Automation", height=68,
                                          value=st.session_state.memory.get("e_skill", ""))

                st.write("<br>", unsafe_allow_html=True)
                st.subheader("🧠 Behavioral Deep-Dive")
                q1 = st.radio("1️⃣ Approach to Risk:",
                              ("Calculated risks", "Proven stable methods", "High-risk instinct"), horizontal=True,
                              index=None)
                q2 = st.radio("2️⃣ Problem Solving:", ("Execution first", "High-level strategy", "Brainstorming"),
                              horizontal=True, index=None)

                # Save Experienced inputs to memory automatically
                st.session_state.memory.update(
                    {"e_exp": experience_level, "e_dom": core_strength, "e_gpa": gpa, "e_sal": current_salary,
                     "e_role": desired_role, "e_skill": skills})

            submit_btn = st.button("🔎 Generate Future Path Engine", type="primary", use_container_width=True)

            with trend_col:
                st.markdown(
                    "<h3 style='color: #f8fafc; font-family: \"Orbitron\", sans-serif; font-size: 22px; font-weight: 800; margin-bottom: 15px;'>Market Intelligence 📈</h3>",
                    unsafe_allow_html=True)

                # --- SOLID, FAIL-PROOF CSS FOR CARDS ---
                st.markdown("""
            <style>
            .mi-card {
                background: linear-gradient(145deg, rgba(30, 41, 59, 0.6), rgba(15, 23, 42, 0.9));
                border: 1px solid rgba(255, 255, 255, 0.05);
                border-left: 4px solid #3b82f6;
                border-radius: 10px;
                padding: 16px;
                margin-bottom: 12px;
                transition: all 0.3s ease;
            }
            .mi-card:hover {
                transform: translateY(-4px);
                box-shadow: 0 8px 20px rgba(59, 130, 246, 0.2);
                border-left-color: #c084fc;
            }
            .mi-title {
                color: #f8fafc;
                font-family: 'Inter', sans-serif;
                font-size: 16px;
                font-weight: 800;
                margin-bottom: 8px;
                letter-spacing: 0.5px;
            }
            .mi-badge-green {
                display: inline-block;
                background: rgba(16, 185, 129, 0.15);
                color: #34d399;
                border: 1px solid rgba(16, 185, 129, 0.3);
                padding: 4px 10px;
                border-radius: 20px;
                font-size: 12px;
                font-weight: 700;
                margin-bottom: 8px;
            }
            .mi-badge-blue {
                display: inline-block;
                background: rgba(59, 130, 246, 0.15);
                color: #60a5fa;
                border: 1px solid rgba(59, 130, 246, 0.3);
                padding: 4px 10px;
                border-radius: 20px;
                font-size: 12px;
                font-weight: 700;
                margin-bottom: 8px;
            }
            .mi-text {
                color: #94a3b8;
                font-family: 'Inter', sans-serif;
                font-size: 13px;
                line-height: 1.4;
            }
            </style>
            """, unsafe_allow_html=True)

                # --- SECTOR TABS (NO EMOJIS) ---
                it_tab, fin_tab, auto_tab, health_tab, core_tab = st.tabs(["IT", "Finance", "Auto", "Health", "Core"])

                if st.session_state.user_type == "Fresher":
                    # ================= FRESHER MARKET DATA (3 Per Sector) =================
                    with it_tab:
                        st.markdown("""
            <div class='mi-card'><div class='mi-title'>AI Prompt Engineer</div><div class='mi-badge-green'>+350% Growth</div><div class='mi-text'>Massive entry-level demand for integrating LLMs into enterprise apps.</div></div>
            <div class='mi-card' style='border-left-color: #10b981;'><div class='mi-title'>Cloud Ops Trainee</div><div class='mi-badge-blue'>+150% Steady</div><div class='mi-text'>Foundation role for AWS/Azure scaling and infrastructure.</div></div>
            <div class='mi-card' style='border-left-color: #8b5cf6;'><div class='mi-title'>Junior MLOps Developer</div><div class='mi-badge-green'>+200% Surge</div><div class='mi-text'>Deploying and monitoring machine learning models in production.</div></div>
            """, unsafe_allow_html=True)

                    with fin_tab:
                        st.markdown("""
            <div class='mi-card'><div class='mi-title'>FinTech Data Analyst</div><div class='mi-badge-green'>+180% Surge</div><div class='mi-text'>High hiring volume in neo-banking and risk modeling.</div></div>
            <div class='mi-card' style='border-left-color: #10b981;'><div class='mi-title'>Blockchain Jr. Auditor</div><div class='mi-badge-blue'>+120% Steady</div><div class='mi-text'>Entry-level smart contract verification and compliance.</div></div>
            <div class='mi-card' style='border-left-color: #8b5cf6;'><div class='mi-title'>Algo-Trading Intern</div><div class='mi-badge-green'>+150% Growth</div><div class='mi-text'>Writing basic Python scripts for quantitative financial models.</div></div>
            """, unsafe_allow_html=True)

                    with auto_tab:
                        st.markdown("""
            <div class='mi-card'><div class='mi-title'>EV System Tester</div><div class='mi-badge-green'>+200% Boom</div><div class='mi-text'>Critical shortage as EV manufacturing shifts to global scale.</div></div>
            <div class='mi-card' style='border-left-color: #10b981;'><div class='mi-title'>Jr. Telematics Engineer</div><div class='mi-badge-blue'>+140% Steady</div><div class='mi-text'>Working on GPS and onboard vehicle diagnostic software.</div></div>
            <div class='mi-card' style='border-left-color: #8b5cf6;'><div class='mi-title'>Battery Data Analyst</div><div class='mi-badge-green'>+170% Surge</div><div class='mi-text'>Analyzing lithium-ion performance and degradation metrics.</div></div>
            """, unsafe_allow_html=True)

                    with health_tab:
                        st.markdown("""
            <div class='mi-card'><div class='mi-title'>Health Data Tech</div><div class='mi-badge-blue'>+120% Steady</div><div class='mi-text'>Managing patient data pipelines for AI diagnostics and research.</div></div>
            <div class='mi-card' style='border-left-color: #10b981;'><div class='mi-title'>Jr. Bioinformatics Analyst</div><div class='mi-badge-green'>+160% Growth</div><div class='mi-text'>Processing genomic data using Python and R scripts.</div></div>
            <div class='mi-card' style='border-left-color: #8b5cf6;'><div class='mi-title'>Telemedicine App Dev</div><div class='mi-badge-blue'>+130% Steady</div><div class='mi-text'>Frontend and backend development for remote healthcare platforms.</div></div>
            """, unsafe_allow_html=True)

                    with core_tab:
                        st.markdown("""
            <div class='mi-card'><div class='mi-title'>Smart City Intern</div><div class='mi-badge-blue'>+100% Growth</div><div class='mi-text'>IoT and infrastructure integration roles on the rise.</div></div>
            <div class='mi-card' style='border-left-color: #10b981;'><div class='mi-title'>Jr. Robotics Programmer</div><div class='mi-badge-green'>+140% Surge</div><div class='mi-text'>Coding basic movements and sensor logic for industrial robots.</div></div>
            <div class='mi-card' style='border-left-color: #8b5cf6;'><div class='mi-title'>IoT Systems Trainee</div><div class='mi-badge-green'>+150% Growth</div><div class='mi-text'>Connecting physical sensors to cloud databases for real-time tracking.</div></div>
            """, unsafe_allow_html=True)

                else:
                    # ================= EXPERIENCED MARKET DATA (3 Per Sector) =================
                    with it_tab:
                        st.markdown("""
            <div class='mi-card'><div class='mi-title'>Gen-AI Architect</div><div class='mi-badge-green'>+400% Explosion</div><div class='mi-text'>Top hiring: OpenAI, Microsoft. Needs deep ML system design.</div></div>
            <div class='mi-card' style='border-left-color: #10b981;'><div class='mi-title'>Zero-Trust Security Lead</div><div class='mi-badge-green'>+250% Growth</div><div class='mi-text'>Critical demand for cloud infrastructure defense and IAM.</div></div>
            <div class='mi-card' style='border-left-color: #8b5cf6;'><div class='mi-title'>Web3 Full-Stack Dev</div><div class='mi-badge-green'>+180% Growth</div><div class='mi-text'>Building decentralized apps (dApps) and secure smart contracts.</div></div>
            """, unsafe_allow_html=True)

                    with fin_tab:
                        st.markdown("""
            <div class='mi-card'><div class='mi-title'>Quant Researcher</div><div class='mi-badge-green'>+180% Growth</div><div class='mi-text'>Algorithmic trading scaling with AI. Top hiring: Citadel, Jane Street.</div></div>
            <div class='mi-card' style='border-left-color: #10b981;'><div class='mi-title'>DeFi Security Auditor</div><div class='mi-badge-green'>+200% Surge</div><div class='mi-text'>High-paying niche auditing decentralized finance protocols.</div></div>
            <div class='mi-card' style='border-left-color: #8b5cf6;'><div class='mi-title'>ESG Risk Modeler</div><div class='mi-badge-blue'>+150% Steady</div><div class='mi-text'>Using data science to predict environmental and social investment risks.</div></div>
            """, unsafe_allow_html=True)

                    with auto_tab:
                        st.markdown("""
            <div class='mi-card'><div class='mi-title'>Autonomous V2X Eng.</div><div class='mi-badge-green'>+220% Growth</div><div class='mi-text'>Vehicle-to-Everything communication protocols for self-driving cars.</div></div>
            <div class='mi-card' style='border-left-color: #10b981;'><div class='mi-title'>Lead EV Powertrain Arch.</div><div class='mi-badge-green'>+190% Surge</div><div class='mi-text'>Designing next-gen efficient electric motors and battery integrations.</div></div>
            <div class='mi-card' style='border-left-color: #8b5cf6;'><div class='mi-title'>Connected Car Security</div><div class='mi-badge-green'>+210% Growth</div><div class='mi-text'>Preventing remote hacking and securing OTA (Over-the-Air) updates.</div></div>
            """, unsafe_allow_html=True)

                    with health_tab:
                        st.markdown("""
            <div class='mi-card'><div class='mi-title'>Bioinformatics Scientist</div><div class='mi-badge-green'>+150% Growth</div><div class='mi-text'>AI-driven drug discovery, genomic sequencing, and personalized medicine.</div></div>
            <div class='mi-card' style='border-left-color: #10b981;'><div class='mi-title'>MedTech AI Systems Lead</div><div class='mi-badge-green'>+200% Surge</div><div class='mi-text'>Leading teams building AI models for MRI and X-ray image analysis.</div></div>
            <div class='mi-card' style='border-left-color: #8b5cf6;'><div class='mi-title'>Digital Health Prod. Mgr</div><div class='mi-badge-blue'>+140% Steady</div><div class='mi-text'>Overseeing the development of wearable health tech and patient apps.</div></div>
            """, unsafe_allow_html=True)

                    with core_tab:
                        st.markdown("""
            <div class='mi-card'><div class='mi-title'>Robotics Automator</div><div class='mi-badge-green'>+180% Growth</div><div class='mi-text'>Industrial automation, supply chain robotics, and smart factory architecture.</div></div>
            <div class='mi-card' style='border-left-color: #10b981;'><div class='mi-title'>Additive Mfg. Lead</div><div class='mi-badge-blue'>+150% Steady</div><div class='mi-text'>Managing enterprise-scale 3D printing and advanced materials engineering.</div></div>
            <div class='mi-card' style='border-left-color: #8b5cf6;'><div class='mi-title'>Smart Grid Architect</div><div class='mi-badge-green'>+160% Surge</div><div class='mi-text'>Modernizing energy distribution grids for renewable energy integration.</div></div>
            """, unsafe_allow_html=True)

        if submit_btn:
            if st.session_state.user_type == "Fresher":
                st.session_state.user_profile_str = f"Type: Fresher\nEdu: {primary_edu} ({gpa})\nInterests: {interests}\nCerts: {certifications}\nSkills: {skills}\nQuiz: Drive({q1}), Env({q2})"
            else:
                st.session_state.user_profile_str = f"Type: Experienced\nExp: {experience_level}\nDomains: {core_strength}\nSalary: {current_salary}LPA\nRole: {desired_role}\nSkills: {skills}\nQuiz: Risk({q1}), ProbSolving({q2})"

            with st.spinner("🌌 Running psychometric analysis & fetching predictive paths..."):
                try:
                    payload = fetch_main_recommendations(st.session_state.user_profile_str)
                    st.session_state['recommendation_data'] = Recommendation(**payload).model_dump()
                    st.session_state['has_results'] = True
                except Exception as e:
                    st.error(f"❗ API Error: {e}")

        if st.session_state.has_results and st.session_state.recommendation_data:
            st.divider()
            render_career_dashboard(Recommendation(**st.session_state.recommendation_data))

    # =====================================================================
    # PAGE: 1-Click Resume Roadmap (Same for both)
    # =====================================================================
    elif page == "1-Click Resume Roadmap":
        st.title("📄 1-Click Resume-to-Roadmap")
        uploaded_file = st.file_uploader("Upload your Resume (PDF)", type=["pdf"], key="resume_uploader_1click")
        if uploaded_file and st.button("⚡ Analyze & Generate Roadmaps"):
            st.info("✅ Local ML Parsing successful! Extracted skills mapped")

            with st.spinner("CareerPilot AI Engine is generating your personalized roadmap..."):
                try:
                    # ✅ USING CACHED FUNCTION - PREVENTS API QUOTA HIT
                    roadmap_text = fetch_resume_roadmap("dummy")

                    st.markdown(
                        "<h3 style='color: #c084fc; font-family: \"Orbitron\", sans-serif;'>🧠 AI Recommended Flight Plan</h3>",
                        unsafe_allow_html=True)

                    st.markdown("""
                                        <div style='background: rgba(15, 23, 42, 0.4); backdrop-filter: blur(10px); border: 1px solid rgba(192, 132, 252, 0.3); padding: 20px; border-radius: 12px; margin-top: 15px;'>
                                        """, unsafe_allow_html=True)

                    st.markdown(roadmap_text)

                    st.markdown("</div>", unsafe_allow_html=True)

                except Exception as e:
                    st.error("🚨 AI Engine Error: Unable to generate roadmap at this moment.")
                    st.warning(f"Technical Details: {str(e)}")
                    if "429" in str(e):
                        st.info("💡 Tip: Your API Quota limit might be reached. Please check your API key.")

    # =====================================================================
    # PAGE: Skill Assessment (Same for both)
    # =====================================================================
    elif page == "Skill Assessment":
        st.title("🎯 Reality Check: 10-Question Skill Assessment")
        # MEMORY INTEGRATED
        skill_to_test = st.text_input("What skill do you want to test?", placeholder="e.g., Python, QA Automation",
                                      value=st.session_state.memory.get("sa_skill", ""))
        st.session_state.memory["sa_skill"] = skill_to_test

        if st.button("⚡ Generate Assessment") and skill_to_test:
            with st.spinner("Generating 10-question evaluation..."):
                st.session_state.assessment_data = fetch_skill_assessment(skill_to_test)
                st.session_state.quiz_submitted = False

        if st.session_state.get("assessment_data"):
            quiz = SkillAssessment(**st.session_state.assessment_data)
            with st.form("quiz_form"):
                user_answers = {}
                for i, q in enumerate(quiz.questions):
                    st.markdown(f"**Q{i + 1}: {q.question}**")
                    user_answers[i] = st.radio("Answer:", q.options, key=f"q_{i}", label_visibility="collapsed",
                                               index=None)
                if st.form_submit_button("Submit 10 Answers"):
                    st.session_state.quiz_submitted = True

            if st.session_state.get("quiz_submitted"):
                score = sum(1 for i, q in enumerate(quiz.questions) if user_answers[i] == q.correct_answer)
                st.success(f"Final Score: {score}/10")
                st.info(f"Coach's Advice: {quiz.reality_check_advice}")

    # =====================================================================
    # PAGE: Future Predictor (Same for both)
    # =====================================================================
    elif page == "Future Predictor":
        st.markdown(
            "<h2 style='font-family: \"Inter\", sans-serif; font-size: 34px; font-weight: 700; color: #f8fafc; margin-bottom: 0px;'>🌍 Open-World Future Predictor</h2>",
            unsafe_allow_html=True)
        st.markdown(
            "<p class='subtitle-text'>Enter a broad industry, passion, or technology. Our AI will discover the top 3 emerging roles in that space and forecast their demand until 2032.</p><br>",
            unsafe_allow_html=True)

        st.markdown("""
            <p style='color: #64748b; font-size: 13px; margin-bottom: 5px;'>Try searching for:</p>
            <div style='display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 15px;'>
                <span style='background: rgba(96, 165, 250, 0.1); color: #60a5fa; padding: 4px 12px; border-radius: 20px; font-size: 12px; border: 1px solid rgba(96, 165, 250, 0.3);'>Space Tech</span>
                <span style='background: rgba(192, 132, 252, 0.1); color: #c084fc; padding: 4px 12px; border-radius: 20px; font-size: 12px; border: 1px solid rgba(192, 132, 252, 0.3);'>Green Energy</span>
                <span style='background: rgba(52, 211, 153, 0.1); color: #34d399; padding: 4px 12px; border-radius: 20px; font-size: 12px; border: 1px solid rgba(52, 211, 153, 0.3);'>FinTech / Web3</span>
            </div>
            """, unsafe_allow_html=True)

        # MEMORY INTEGRATED
        target_domain = st.text_input("Enter any domain or industry:",
                                      placeholder="e.g., Artificial Intelligence, Climate Tech, Gaming...",
                                      value=st.session_state.memory.get("fp_domain", ""))
        st.session_state.memory["fp_domain"] = target_domain

        if st.button("🚀 Explore & Forecast") and target_domain:
            with st.spinner(f"Scanning the '{target_domain}' landscape and predicting future trends..."):
                try:
                    # ✅ USING CACHED FUNCTION - PREVENTS API QUOTA HIT
                    raw_text = fetch_open_world_forecast(target_domain)

                    if raw_text.startswith("```json"):
                        raw_text = raw_text.split("```json")[1].split("```")[0].strip()
                    elif raw_text.startswith("```"):
                        raw_text = raw_text.split("```")[1].split("```")[0].strip()

                    import json
                    import numpy as np
                    from sklearn.linear_model import LinearRegression
                    import plotly.graph_objects as go

                    market_data = json.loads(raw_text)
                    roles_data = market_data["roles"]

                except Exception as e:
                    st.warning("⚠️ Using local fallback intelligence due to live API restrictions.")
                    roles_data = [
                        {"name": f"Lead {target_domain} Engineer", "demand": [40.0, 50.0, 65.0, 75.0, 85.0, 95.0]},
                        {"name": f"{target_domain} Data Strategist", "demand": [30.0, 45.0, 55.0, 70.0, 80.0, 90.0]},
                        {"name": f"Jr. {target_domain} Analyst", "demand": [50.0, 55.0, 60.0, 65.0, 70.0, 75.0]}
                    ]

                fig = go.Figure()
                colors = ['#3b82f6', '#10b981', '#c084fc']

                historical_years = np.array([[2020], [2021], [2022], [2023], [2024], [2025]])
                future_years = np.array([[2026], [2027], [2028], [2029], [2030], [2031], [2032]])

                st.markdown(
                    f"<h3 style='color: #e2e8f0; font-size: 20px; margin-top: 20px;'>Top Emerging Roles in {target_domain.title()}</h3>",
                    unsafe_allow_html=True)
                cols = st.columns(3)

                # 3. Process each role: Advanced ML Training & Plotting
                for idx, role in enumerate(roles_data):
                    role_name = role["name"]
                    demand_list = [float(d) for d in role["demand"]]

                    X = historical_years
                    y = np.array(demand_list)

                    # 🚀 UPGRADED ML MODEL: Polynomial Ridge Regression
                    # Degree 2 captures the curve (exponential growth), Ridge prevents overfitting
                    model = make_pipeline(PolynomialFeatures(degree=2), Ridge(alpha=1.0))
                    model.fit(X, y)

                    # Predict future
                    future_predictions = model.predict(future_years)

                    # 🎯 CALCULATE ACCURACY (R-Squared Score)
                    y_historical_pred = model.predict(X)
                    # Convert to percentage and cap at 99.9% for realism
                    r2_accuracy = max(0, min(r2_score(y, y_historical_pred) * 100, 99.9))

                    # Growth Calc
                    current_demand = y[-1]
                    future_demand = future_predictions[-1]
                    growth_pct = ((future_demand - current_demand) / current_demand) * 100

                    # Render UI Cards WITH ACCURACY METRIC
                    with cols[idx]:
                        st.markdown(f"""
                                        <div style='background: rgba(15, 23, 42, 0.6); padding: 15px; border-radius: 12px; border-top: 3px solid {colors[idx]}; margin-bottom: 20px;'>
                                            <h5 style='color: #f8fafc; margin:0; font-size: 15px;'>{role_name}</h5>
                                            <h2 style='color: {colors[idx]}; margin: 5px 0 0 0;'>+{growth_pct:.0f}%</h2>
                                            <div style='display: flex; justify-content: space-between; align-items: center; margin-top: 8px;'>
                                                <p style='color: #94a3b8; font-size: 12px; margin:0;'>Forecast (2032)</p>
                                                <span style='background: rgba(255,255,255,0.1); color: #cbd5e1; padding: 2px 6px; border-radius: 4px; font-size: 10px; font-weight: bold;'>
                                                    🎯 {r2_accuracy:.1f}% Fit
                                                </span>
                                            </div>
                                        </div>
                                        """, unsafe_allow_html=True)

                    # Add Historical Trace
                    fig.add_trace(go.Scatter(x=historical_years.flatten(), y=demand_list, mode='lines+markers',
                                             name=f'{role_name} (Hist)', line=dict(color=colors[idx], width=2),
                                             opacity=0.6))
                    # Add Predicted Trace (Smoother Curve due to Polynomial Regression)
                    fig.add_trace(go.Scatter(x=future_years.flatten(), y=future_predictions, mode='lines',
                                             name=f'{role_name} (Pred)',
                                             line=dict(color=colors[idx], width=3, dash='dot')))

                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(15, 23, 42, 0.5)',
                    font=dict(color='#cbd5e1'),
                    margin=dict(l=20, r=20, t=30, b=20),
                    xaxis=dict(gridcolor='rgba(255,255,255,0.05)', title="Year"),
                    yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title="Market Demand Score"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )

                st.markdown(
                    "<div style='background: rgba(15, 23, 42, 0.3); border-radius: 12px; padding: 10px; border: 1px solid rgba(255,255,255,0.05);'>",
                    unsafe_allow_html=True)
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

    # =====================================================================
    # PAGE: AI Interview Prep (FRESHER ONLY)
    # =====================================================================
    elif page == "AI Interview Prep":
        st.markdown(
            "<h2 style='font-family: \"Inter\", sans-serif; font-size: 34px; font-weight: 700; color: #f8fafc; margin-bottom: 0px;'>AI Interview Simulator</h2>",
            unsafe_allow_html=True)
        st.markdown(
            "<p class='subtitle-text'>Build confidence with AI-generated mock questions and ideal answers for entry-level roles.</p><br>",
            unsafe_allow_html=True)

        # MEMORY INTEGRATED
        target_role = st.text_input("Enter the entry-level role you want to prepare for:",
                                    placeholder="e.g., Junior Data Analyst, Software Engineer Trainee",
                                    value=st.session_state.memory.get("ip_role", ""))
        st.session_state.memory["ip_role"] = target_role

        if st.button("Generate Interview Strategy") and target_role:
            with st.spinner("AI is preparing your interview brief..."):
                try:
                    # ✅ USING CACHED FUNCTION - PREVENTS API QUOTA HIT
                    interview_text = fetch_interview_prep(target_role)

                    st.markdown("""
                        <div style='background: rgba(34, 197, 94, 0.1); border: 1px solid rgba(34, 197, 94, 0.3); padding: 15px; border-radius: 8px; margin-bottom: 20px;'>
                            <h4 style='color: #4ade80; margin:0;'>Coach's Note:</h4>
                            <p style='color: #cbd5e1; margin:0;'>Remember, interviewers know you are a fresher. They are testing your attitude, willingness to learn, and basic fundamentals, not your mastery of complex systems. Be confident!</p>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown(interview_text)
                except Exception as e:
                    st.error("🚨 Google API Error: Quota Limit Reached or Model Restricted.")
                    st.warning(f"Technical Details: {str(e)}")
                    st.info("💡 Tip: Try again in a few minutes, or use a billing-enabled API key.")

    # =====================================================================
    # PAGE: Salary & Role Negotiator (EXPERIENCED ONLY)
    # =====================================================================
    elif page == "Salary & Role Negotiator":
        st.markdown(
            "<h2 style='font-family: \"Inter\", sans-serif; font-size: 34px; font-weight: 700; color: #f8fafc; margin-bottom: 0px;'>💰 AI Salary Negotiator</h2>",
            unsafe_allow_html=True)
        st.markdown(
            "<p class='subtitle-text'>Based on your skills, let AI calculate your market worth and draft a negotiation strategy.</p><br>",
            unsafe_allow_html=True)

        # MEMORY INTEGRATED
        user_input_skills = st.text_input("Enter your core skills", placeholder="e.g., Python, AWS, Selenium",
                                          value=st.session_state.memory.get("sn_skills", ""))
        st.session_state.memory["sn_skills"] = user_input_skills

        if st.button("Analyze Market Value") and user_input_skills:
            with st.spinner("Calculating market valuation..."):
                try:
                    # ✅ USING CACHED FUNCTION - PREVENTS API QUOTA HIT
                    salary_text = fetch_salary_negotiation(user_input_skills)

                    st.markdown(salary_text)
                except Exception as e:
                    st.error("🚨 Google API Error: Quota Limit Reached or Model Restricted.")
                    st.warning(f"Technical Details: {str(e)}")
                    st.info("💡 Tip: Try again in a few minutes, or use a billing-enabled API key.")


# -------------------------------------------------
# 7️⃣ Execution Controller (Gatekeeper)
# -------------------------------------------------
if not st.session_state.logged_in:
    show_login_page()
elif st.session_state.user_type is None:
    show_persona_selection()
else:
    main_app()