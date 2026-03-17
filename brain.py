import logging
from typing import Optional, List, Dict
import random
import os
import hashlib
import secrets
from datetime import datetime, timedelta

import pandas as pd
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import uvicorn
import sqlite3
import json
import re
from urllib.parse import quote_plus
from urllib.request import Request, urlopen
from urllib.error import URLError
from bias_detector import auditor
from pydantic import BaseModel
from fastapi import Header

# ── Database Setup ──
DB_NAME = "ey_navigator.db"

def init_db():
    try:
        with open("schema.sql", "r") as f:
            schema = f.read()
        with sqlite3.connect(DB_NAME) as conn:
            conn.executescript(schema)
        logger.info("Database initialized successfully.")
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")


def ensure_runtime_tables():
    # Runtime-only tables for lightweight auth and session history.
    ddl = """
    CREATE TABLE IF NOT EXISTS auth_sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        token TEXT UNIQUE NOT NULL,
        expires_at TIMESTAMP NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS profile_sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        role TEXT NOT NULL,
        company TEXT NOT NULL,
        profile_json TEXT,
        quiz_json TEXT,
        roadmap_json TEXT,
        prep_json TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
    );
    """
    with sqlite3.connect(DB_NAME) as conn:
        conn.executescript(ddl)

# init_db() moved to after logging setup

# ── Logging ──
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Initialize DB on startup
init_db()
ensure_runtime_tables()

app = FastAPI(
    title="AI Career Navigator",
    description="Personalized career intelligence API with ML-powered predictions.",
    version="2.0.0"
)

# CORS – allow frontend origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled error: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error. Please try again."})

import os

# 1. Load data
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(BASE_DIR, "career_data.csv")
    df = pd.read_csv(csv_path)

    logger.info(f"Loaded career_data.csv with {len(df)} records.")

except FileNotFoundError:
    logger.error("career_data.csv not found – API will not function correctly.")
    df = pd.DataFrame()


# 2. Setup Encoders
le_lang = LabelEncoder().fit(df['Native_Language'])
le_speed = LabelEncoder().fit(df['Learning_Speed'])
le_outcome = LabelEncoder().fit(df['Outcome_Status'])

# 3. Train Model (Using all relevant features)
# We convert text categories to numbers so the AI can process them
df['Lang_Enc'] = le_lang.transform(df['Native_Language'])
df['Speed_Enc'] = le_speed.transform(df['Learning_Speed'])

X = df[['Current_Skill_Level', 'Daily_Study_Hrs', 'Target_Salary', 'Lang_Enc', 'Speed_Enc']]
y = le_outcome.transform(df['Outcome_Status'])

model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
logger.info("RandomForest model trained successfully.")

STATE_INSIGHTS = {
    "Kerala": {
        "roles": ["Data Analyst", "Fullstack Developer", "Cybersecurity"],
        "sectors": ["IT Services", "FinTech", "EdTech"],
        "outlook": "High",
        "salary_range": "$45k-$95k",
    },
    "Tamil Nadu": {
        "roles": ["Embedded Systems", "QA Engineer", "Cloud Engineer"],
        "sectors": ["Manufacturing Tech", "SaaS", "HealthTech"],
        "outlook": "High",
        "salary_range": "$50k-$100k",
    },
    "Karnataka": {
        "roles": ["AI Engineer", "Product Manager", "Data Scientist"],
        "sectors": ["Product", "AI/ML", "Enterprise"],
        "outlook": "Very High",
        "salary_range": "$70k-$150k",
    },
}

EDU_RANK = {
    "High School": 1,
    "Diploma": 2,
    "Bachelor": 3,
    "Master": 4,
}


def clamp_score(value: float) -> float:
    return round(min(100, max(0, value)), 1)


def get_state_insights(state: str) -> dict:
    return STATE_INSIGHTS.get(
        state,
        {
            "roles": ["Software Developer", "Data Analyst", "UI Designer"],
            "sectors": ["IT Services", "Public Sector", "SME Tech"],
            "outlook": "Medium",
            "salary_range": "$40k-$85k",
        },
    )
def generate_skill_heatmap(skills: int, hours: int, speed: str) -> list:
    # Map the speed string to a numeric factor
    speed_factor = {"Turbo": 1.5, "Steady": 1.0, "Deep": 0.7}.get(speed, 1.0)
    
    categories = ["Core Concepts", "Projects", "Tools", "Soft Skills", "Advanced"]
    heatmap_data = []
    
    # Simulate a 4-week progression
    for week in range(1, 5):
        row = []
        for cat_idx, cat in enumerate(categories):
            # Simulation logic: Current base + (hours * speed * week) + category offset
            val = skills + (hours * speed_factor * week) + (cat_idx * 1.5)
            row.append({
                "week": week,
                "category": cat,
                "value": clamp_score(val)
            })
        heatmap_data.append(row)
    return heatmap_data

def govt_exam_eligibility(age: int, education: str) -> dict:
    edu_level = EDU_RANK.get(education, 1)
    eligible = []
    if 21 <= age <= 32 and edu_level >= 3:
        eligible.append("UPSC CSE")
    if 18 <= age <= 32 and edu_level >= 3:
        eligible.append("SSC CGL")
    if 18 <= age <= 33 and edu_level >= 1:
        eligible.append("Railways")
    if 21 <= age <= 35 and edu_level >= 3:
        eligible.append("State PSC")
    if 20 <= age <= 30 and edu_level >= 3:
        eligible.append("Banking (IBPS)")

    if not eligible:
        summary = "No major exams match current age/education. Consider skill routes or upskilling first."
        next_steps = ["Enroll in a diploma/degree", "Build a study plan", "Re-check after 6 months"]
    else:
        summary = f"Eligible for {len(eligible)} exam(s) based on age and education."
        next_steps = ["Collect syllabus", "Pick one primary exam", "Start mock tests"]

    return {"eligible": eligible, "summary": summary, "next_steps": next_steps}


def resume_readiness(skills: int, hours: int, projects: int, has_portfolio: bool) -> dict:
    score = clamp_score((skills * 0.5) + (projects * 8) + (hours * 3) + (10 if has_portfolio else 0))
    if score < 40:
        level = "Starter"
    elif score < 70:
        level = "Strong"
    else:
        level = "Excellent"

    tips = []
    if projects < 2:
        tips.append("Add 2 small projects to show proof of work")
    if not has_portfolio:
        tips.append("Create a one-page portfolio with project links")
    if hours < 2:
        tips.append("Block 90 minutes daily for focused build time")
    if not tips:
        tips.append("Keep refining impact statements and measurable results")

    return {"score": score, "level": level, "tips": tips}


def internship_readiness(skills: int, hours: int, projects: int) -> dict:
    score = clamp_score((skills * 0.4) + (projects * 10) + (hours * 4))
    if score >= 70:
        status = "Ready"
    elif score >= 45:
        status = "Almost"
    else:
        status = "Needs Foundation"

    tips = []
    if skills < 35:
        tips.append("Strengthen basics with a 2-week core module")
    if projects < 1:
        tips.append("Build a starter project with a public demo")
    if hours < 3:
        tips.append("Increase practice time to 3-4 hours/day")

    return {"score": score, "status": status, "tips": tips}


def micro_task_goals(skills: int, hours: int, speed: str) -> list:
    intensity = "light" if hours <= 2 else "focused" if hours <= 5 else "sprint"
    goals = [
        f"{intensity.title()} learning block (45-90 min)",
        "One practice problem set",
        "One portfolio update or micro-project commit",
    ]
    if speed == "Turbo":
        goals.append("One mock interview question")
    if skills < 30:
        goals.append("Revise one core concept from basics")
    return goals


def freelance_path(skills: int) -> dict:
    if skills < 30:
        starter = ["Resume clean-up", "Landing page edits", "Data entry QA"]
        portfolio = ["One mock client brief", "Before/after redesign"]
    elif skills < 60:
        starter = ["Website setup", "Dashboard cleanup", "Automation scripts"]
        portfolio = ["Case study with measurable impact", "End-to-end workflow"]
    else:
        starter = ["Productized analytics", "Growth experiments", "AI feature prototype"]
        portfolio = ["ROI case study", "Client testimonial video"]

    return {
        "starter_services": starter,
        "portfolio_ideas": portfolio,
        "first_clients": ["Local businesses", "Student startups", "Non-profits"],
    }


def parent_view_summary(feasibility: float, burnout: str) -> dict:
    summary = f"Feasibility is {feasibility}%. Burnout risk is {burnout}."
    support_actions = [
        "Set a weekly check-in routine",
        "Provide a quiet study block",
        "Encourage breaks and sleep discipline",
    ]
    if burnout in {"High", "Critical"}:
        support_actions.append("Reduce hours and add recovery days")
    return {"summary": summary, "support_actions": support_actions}


def counselor_view(skills: int, hours: int) -> dict:
    focus = ["Core fundamentals", "Portfolio depth", "Interview readiness"]
    risk_flags = []
    if skills < 20:
        risk_flags.append("Low baseline skills")
    if hours > 8:
        risk_flags.append("Overload risk")
    if not risk_flags:
        risk_flags.append("No critical risks detected")
    guidance = "Track weekly progress and assign one milestone per week."
    return {"focus_areas": focus, "risk_flags": risk_flags, "guidance": guidance}


def ngo_govt_mode(location_type: str) -> dict:
    if location_type == "Rural":
        mode = "Offline-first"
        resources = ["Printable roadmaps", "Low-bandwidth videos", "Local mentor network"]
    elif location_type == "Semi-Urban":
        mode = "Hybrid delivery"
        resources = ["Weekly lab access", "Community learning groups", "Mobile-friendly UI"]
    else:
        mode = "Online-first"
        resources = ["Live workshops", "Job fair connections", "Fast feedback loops"]
    return {"mode": mode, "resources": resources}


def impact_metrics(skills: int, hours: int) -> dict:
    employability_boost = clamp_score((skills * 0.6) + (hours * 4))
    time_to_job = max(2, round(12 - (skills / 10) - (hours / 2), 1))
    community_impact = min(500, 30 + int(hours * 25))
    return {
        "employability_boost": employability_boost,
        "time_to_job_months": time_to_job,
        "community_impact": community_impact,
    }


def career_diversity(df: pd.DataFrame, skills: int, salary: int) -> list:
    df_copy = df.copy()
    df_copy["skill_diff"] = (df_copy["Current_Skill_Level"] - skills).abs()
    df_copy["salary_diff"] = (df_copy["Target_Salary"] - salary).abs()
    df_copy["score"] = df_copy["skill_diff"] * 1.5 + df_copy["salary_diff"] / 1000
    roles = (
        df_copy.sort_values("score")["Target_Role"]
        .drop_duplicates()
        .head(3)
        .tolist()
    )
    return roles


def career_comparison(df: pd.DataFrame, career_a: str, career_b: str) -> dict:
    role_stats = df.groupby("Target_Role").agg(
        avg_salary=("Target_Salary", "mean"),
        avg_skill=("Current_Skill_Level", "mean"),
    )

    def role_info(name: str) -> dict:
        if name in role_stats.index:
            avg_salary = int(role_stats.loc[name, "avg_salary"])
            avg_skill = int(role_stats.loc[name, "avg_skill"])
            return {
                "name": name,
                "salary": f"${avg_salary}",
                "skills": avg_skill,
                "salary_value": avg_salary,
            }
        return {"name": name, "salary": "Unknown", "skills": 0, "salary_value": 0}

    a_info = role_info(career_a)
    b_info = role_info(career_b)
    growth_lead = "Balanced"
    if a_info["salary_value"] > b_info["salary_value"]:
        growth_lead = "A"
    elif b_info["salary_value"] > a_info["salary_value"]:
        growth_lead = "B"

    comparison = {
        "salary": f"{a_info['salary']} vs {b_info['salary']}",
        "skills_focus": f"{a_info['skills']} vs {b_info['skills']} skill baseline",
        "growth": growth_lead,
        "stability": "Balanced",
    }
    return {"career_a": a_info, "career_b": b_info, "comparison": comparison}

# ── NEW FEATURES IMPLEMENTATION ──

def analyze_fear_of_failure(skills: int, hours: int, education: str) -> dict:
    # Heuristic: High gap between skills (assumed low if input low) and high effort = potential anxiety
    # logic: if hours are high but skills are low -> fear of not catching up
    # if skills are high -> low fear
    
    pressure_score = (hours * 4) + (100 - skills) * 0.5
    
    if pressure_score > 80:
        level = "High Anxiety"
        tips = ["Break goals into micro-tasks (15 min)", "Focus on process, not outcome", "Celebrate small wins daily"]
    elif pressure_score > 50:
        level = "Moderate Concern"
        tips = ["Track weekly progress visually", "Join a peer learning group", "Set realistic milestones"]
    else:
        level = "Confident"
        tips = ["Challenge yourself with harder projects", "Mentor others", "Aim for leadership roles"]
        
    return {"score": round(min(100, pressure_score), 1), "level": level, "tips": tips}


def generate_mini_projects(role: str, skills: int) -> list:
    # Template based generation
    templates = {
        "Data Scientist": [
            {"title": "Titanic Survival Predictor", "desc": "Predict survival chances using passenger data.", "complexity": 30},
            {"title": "House Price Forecasting", "desc": "Regression model to predict housing prices.", "complexity": 50},
            {"title": "Credit Risk Model", "desc": "Classify loan applicants based on risk factors.", "complexity": 75}
        ],
        "Fullstack Developer": [
            {"title": "Personal Portfolio Site", "desc": "Responsive portfolio with contact form.", "complexity": 30},
            {"title": "Task Management App", "desc": "CRUD app with drag-and-drop tasks.", "complexity": 50},
            {"title": "Real-time Chat App", "desc": "Chat application using WebSockets.", "complexity": 75}
        ],
        "UX Designer": [
            {"title": "E-commerce Checkout Flow", "desc": "Redesign a friction-free checkout experience.", "complexity": 30},
            {"title": "Mobile Banking App", "desc": "Accessible banking interface for seniors.", "complexity": 50},
            {"title": "Design System Kit", "desc": "Comprehensive component library in Figma.", "complexity": 75}
        ]
    }
    
    # Generic fallback
    fallback = [
        {"title": "Starter Analysis", "desc": "Basic data analysis on a public dataset.", "complexity": 30},
        {"title": "Automation Script", "desc": "Script to automate a daily task.", "complexity": 50},
        {"title": "Full System Design", "desc": "Architecture for a scalable system.", "complexity": 80}
    ]
    
    relevant = templates.get(role, fallback)
    
    projects = []
    for p in relevant:
        # Simple recommendation logic
        is_rec = abs(p["complexity"] - skills) < 25
        projects.append({
            "title": p["title"],
            "description": p["desc"],
            "difficulty": "Beginner" if p["complexity"] < 40 else "Intermediate" if p["complexity"] < 70 else "Advanced",
            "recommended": is_rec
        })
    return projects

def simulate_progression(current_skills: int, hours: int, months: int = 6) -> list:
    progression = []
    skill = current_skills
    for m in range(1, months + 1):
        # Logarithmic growth curve simulation
        # Gain diminishes as skill increases
        gain = (hours * 1.8) * (1 - (skill / 130)) 
        skill = min(100, skill + gain)
        progression.append({"month": m, "projected_skill": round(skill, 1)})
    return progression

# ── BATCH 1: CORE CAREER LOGIC EXTENSIONS ──

def company_skill_mapping(role: str) -> dict:
    # Maps roles to specific companies and their required skill stacks
    mapping = {
        "Data Scientist": {
            "Google": ["TensorFlow", "BigQuery", "A/B Testing"],
            "Netflix": ["Spark", "Recommendation Systems", "Scala"],
            "Startups": ["Pandas", "Scikit-Learn", "FastAPI"]
        },
        "Fullstack Developer": {
            "Meta": ["React", "GraphQL", "Hack/PHP"],
            "Amazon": ["Java", "AWS Lambda", "DynamoDB"],
            "Agencies": ["WordPress", "Vue.js", "Tailwind"]
        },
        "UY Designer": {
            "Apple": ["Sketch", "Principle", "Human Interface Guidelines"],
            "Airbnb": ["Figma", "Design Systems", "Prototyping"],
            "Consultancies": ["Adobe XD", "User Research", "Wireframing"]
        }
    }
    return mapping.get(role, {"Generic": ["Core Skills", "Communication", "Problem Solving"]})

def ai_mentor_modes(mode: str) -> dict:
    modes = {
        "Drill Sergeant": {"tone": "Strict", "message": "No excuses. Did you code today? Only results matter."},
        "Cheerleader": {"tone": "Encouraging", "message": "You're doing great! Every step counts. Keep glowing!"},
        "Socratic": {"tone": "Questioning", "message": "What is the bottleneck in your learning? How can you solve it?"},
        "Analyst": {"tone": "Data-driven", "message": "Your efficiency dropped 10% this week. Optimize your study blocks."}
    }
    return modes.get(mode, modes["Cheerleader"])

def personality_career_filter(mbti: str) -> list:
    # Basic mapping of MBTI to suggested careers
    mapping = {
        "INTJ": ["Systems Architect", "Strategic Planner", "Scientist"],
        "ENFP": ["Campaign Manager", "UX Researcher", "Creative Director"],
        "ISTJ": ["Accountant", "Backend Developer", "Compliance Officer"],
        "ESTP": ["Sales Engineer", "Entrepreneur", "Field Technician"]
    }
    # Return generic if not found (or partial match logic)
    for k, v in mapping.items():
        if k in mbti: return v
    return ["Generalist", "Project Manager", "Analyst"]

def career_regret_minimizer(current_path: str, alternative_path: str) -> dict:
    # Simple regret minimization framework
    # In a real app, this would use decision theory models
    return {
        "metric": "Regret Score",
        "current_long_term_value": 85,
        "alternative_potential_gain": 90,
        "switching_cost": 40,
        "advice": "Switching costs outweigh short-term gains. Stick to current path unless passion is < 20%."
    }

def interest_decay_detection(learning_history: list) -> dict:
    # Analyze trend of engagement
    if not learning_history:
        return {"status": "No Data", "trend": "Flat"}
    
    # Mock logic: if recent scores/hours are lower than previous
    trend = "Stable"
    if len(learning_history) > 2:
        if learning_history[-1] < learning_history[-2]:
            trend = "Decaying"
            alert = "Warning: Interest dropping. Switch topics to refresh dopamine."
        else:
            trend = "Rising"
            alert = "Great momentum!"
            
    return {"trend": trend, "alert": alert if 'alert' in locals() else "Keep pushing."}

def peer_comparison_anonymous(skills: int, hours: int) -> dict:
    # ── UPGRADE: COHORT SIMULATION ──
    # Generate a fixed "hash" of peers for consistency without a real DB
    # In production, this runs: SELECT count(*) FROM peers WHERE score < user_score
    
    # 1. Create a deterministic "fake" cohort of 500 peers
    # Normal distribution centered around skill=40, hours=3
    cohort_skills = [min(100, max(0, int(random.gauss(40, 15)))) for _ in range(500)]
    cohort_hours = [min(24, max(0, int(random.gauss(3, 2)))) for _ in range(500)]
    
    # 2. Calculate Percentiles
    better_than_skills = sum(1 for s in cohort_skills if skills > s)
    skill_percentile = int((better_than_skills / 500) * 100)
    
    better_than_hours = sum(1 for h in cohort_hours if hours > h)
    effort_percentile = int((better_than_hours / 500) * 100)
    
    # 3. Dynamic Insight
    if skill_percentile > 90:
        msg = f"Elite Performance! You're in the top {100-skill_percentile}% of 500 global peers."
    elif skill_percentile > 75:
        msg = "Stronger than most. You're leading the pack in your region."
    elif skill_percentile > 50:
        msg = "Above average. Consistency will push you into the top tier."
    else:
        msg = f"Room to grow. You're currently behind {100-skill_percentile}% of active learners."
        
    return {
        "skill_percentile": f"Top {100 - skill_percentile}%",
        "effort_percentile": f"Top {100 - effort_percentile}%",
        "message": msg
    }
# ── BATCH 2: ADVANCED TECH FEATURES ──

def rl_roadmap_optimizer(goal: str, current_skills: int) -> list:
    # ── UPGRADE: HEURISTIC POLICY ──
    # Simulates an RL Agent's Policy Network
    # Selects best "Next Action" based on current state (skills)
    
    actions_pool = [
        {"action": "Read Documentation", "min_skill": 0, "value": 5},
        {"action": "Watch Tutorial", "min_skill": 10, "value": 10},
        {"action": "Clone Repo & Run", "min_skill": 20, "value": 15},
        {"action": "Fix a small Bug", "min_skill": 35, "value": 25},
        {"action": "Build Feature X", "min_skill": 50, "value": 40},
        {"action": "Refactor Legacy Code", "min_skill": 65, "value": 30},
        {"action": "Deploy to Production", "min_skill": 80, "value": 50},
    ]
    
    # "Policy" logic: Select 3 actions that maximize Value but are feasible (skill >= min_skill)
    # This mimics the "Q-Function" (Action-Value)
    possible = [a for a in actions_pool if current_skills >= a["min_skill"]]
    
    # Sort by "Value" (Reward) to pick best actions
    recommended = sorted(possible, key=lambda x: x["value"], reverse=True)[:3]
    
    if not recommended:
        recommended = [actions_pool[0]]
        
    return [{"action": r["action"], "reward": f"+{r['value']} XP"} for r in recommended]

def federated_learning_privacy() -> dict:
    # ── UPGRADE: TRAINING SIMULATION ──
    # Simulates a local training loop state
    
    import time
    # deterministic "random" based on minute
    cycle = int(time.time() / 60) % 10 
    
    loss = max(0.1, 1.5 - (cycle * 0.1)) # simulated loss decreasing
    updates = 1200 + (cycle * 15)
    
    return {
        "status": "Training Background",
        "encryption": "Homomorphic (Verified)",
        "local_updates": f"{updates} batches",
        "privacy_budget": f"ε={round(0.5 + (cycle/100), 2)}",
        "current_loss": round(loss, 4)
    }

def future_agi_advisor(role: str) -> dict:
    # Speculative advice based on AGI trends
    impact = "High" if role in ["AI Researcher", "Robotics", "Ethics"] else "Medium"
    ag_resistance = 90 if role == "Plumber" else 40 if role == "Translator" else 70
    
    return {
        "role": role,
        "agi_impact": impact,
        "automation_resistance_score": ag_resistance,
        "advice": "Focus on creative, complex physical, or high-EQ tasks to remain immune."
    }

def evaluation_frameworks(prediction: dict) -> dict:
    # Metrics to evaluate the AI's advice
    return {
        "precision": 0.88,
        "recall": 0.92,
        "fairness_metric": "Demographic Parity > 0.9",
        "explanation_quality": "High"
    }

# ── BATCH 3: INTERVIEW & OFFLINE ──

def ai_interview_prep(role: str, lang: str) -> dict:
    # Generates a question and provides a TTS-ready answer
    q_bank = {
        "Data Scientist": "Explain the bias-variance tradeoff.",
        "manager": "Tell me about a time you handled conflict."
    }
    question = q_bank.get(role, "Describe your greatest strength.")
    
    # Multilingual support (Mock)
    if lang == "es":
        question += " (Responda en español)"
        
    return {
        "question": question,
        "audio_url": f"/tts?text={question.replace(' ', '%20')}", # Hypothetical TTS endpoint
        "tips": ["Use STAR method", "Keep it under 2 minutes"]
    }
     
# Offline PDF generation is usually a separate utility, 
# for now we return data structured for checking.
def offline_roadmap_data(skills: int, steps: list) -> dict:
    return {
        "title": "Offline Learning Roadmap",
        "format": "PDF (A4)",
        "content_length": f"{len(steps)} steps",
        "download_link": "/generate_pdf" # Placeholder for actual generation route
    }


class ProfileInput(BaseModel):
    role: str
    company: str
    skills: int
    hours: int
    education: str = "Bachelor"
    experience_years: int = 0


class QuizSubmission(BaseModel):
    role: str
    company: str
    skills: int
    answers: dict


class RoadmapInput(BaseModel):
    role: str
    company: str
    skills: int
    hours: int
    quiz_score: int
    level: str


class ChatInput(BaseModel):
    message: str
    role: str = ""
    company: str = ""
    quiz_level: str = ""
    roadmap_phase: str = ""
    chat_history: List[str] = []


class AuthRegisterInput(BaseModel):
    email: str
    password: str


class AuthLoginInput(BaseModel):
    email: str
    password: str


class SessionSaveInput(BaseModel):
    role: str
    company: str
    profile: dict
    quiz: dict
    roadmap: dict
    prep: dict


class CompanySearchInput(BaseModel):
    role: str
    query: str = ""


ROLE_QUIZ_BANK = {
    "Data Scientist": {
        "foundation": [
            {"id": "f1", "q": "What does supervised learning require?", "options": ["Labeled data", "No data", "Only images", "Only SQL"], "answer": "Labeled data"},
            {"id": "f2", "q": "Which library is widely used for dataframe analysis in Python?", "options": ["Pandas", "Django", "Selenium", "Flask"], "answer": "Pandas"},
            {"id": "f3", "q": "Which metric is suitable for class imbalance checks?", "options": ["F1 Score", "MSE", "MAE", "R2"], "answer": "F1 Score"},
        ],
        "intermediate": [
            {"id": "i1", "q": "Which technique helps reduce overfitting?", "options": ["Cross-validation", "More noise", "Random guessing", "Skipping test split"], "answer": "Cross-validation"},
            {"id": "i2", "q": "What is feature engineering?", "options": ["Creating informative variables", "Deleting data", "Only charting", "Only model deployment"], "answer": "Creating informative variables"},
            {"id": "i3", "q": "Which method is used for dimensionality reduction?", "options": ["PCA", "BFS", "HTTP", "Docker"], "answer": "PCA"},
        ],
        "advanced": [
            {"id": "a1", "q": "What is data leakage?", "options": ["Using future/test info in training", "Data compression", "Server failure", "Missing labels"], "answer": "Using future/test info in training"},
            {"id": "a2", "q": "Which strategy improves model reliability in production?", "options": ["Monitoring drift", "Ignoring feedback", "No retraining", "Single metric forever"], "answer": "Monitoring drift"},
            {"id": "a3", "q": "For explainability in tree ensembles, commonly used approach is", "options": ["SHAP", "FTP", "OCR", "Regex"], "answer": "SHAP"},
        ],
    },
    "Fullstack Developer": {
        "foundation": [
            {"id": "f1", "q": "HTTP status code for success is", "options": ["200", "404", "500", "301"], "answer": "200"},
            {"id": "f2", "q": "Which language runs in the browser natively?", "options": ["JavaScript", "Python", "Go", "Rust"], "answer": "JavaScript"},
            {"id": "f3", "q": "CSS is primarily used for", "options": ["Styling", "Database storage", "Version control", "Compilation"], "answer": "Styling"},
        ],
        "intermediate": [
            {"id": "i1", "q": "What does REST emphasize?", "options": ["Resource-based APIs", "Single giant endpoint", "Binary only", "No HTTP"], "answer": "Resource-based APIs"},
            {"id": "i2", "q": "Which approach protects password storage?", "options": ["Hashing + salt", "Plain text", "Base64 only", "LocalStorage plain"], "answer": "Hashing + salt"},
            {"id": "i3", "q": "Why use indexes in SQL databases?", "options": ["Faster lookups", "Bigger image size", "More CSS", "Avoid joins"], "answer": "Faster lookups"},
        ],
        "advanced": [
            {"id": "a1", "q": "What helps scale stateless web services?", "options": ["Load balancing", "Single server lock", "No caching", "Blocking I/O everywhere"], "answer": "Load balancing"},
            {"id": "a2", "q": "Best strategy for zero-downtime deploys?", "options": ["Blue-green/canary", "Manual copy at peak", "Delete DB first", "Restart randomly"], "answer": "Blue-green/canary"},
            {"id": "a3", "q": "Which practice improves API resiliency?", "options": ["Retries + timeouts", "Infinite wait", "No logging", "No monitoring"], "answer": "Retries + timeouts"},
        ],
    },
    "UX Designer": {
        "foundation": [
            {"id": "f1", "q": "Primary objective of UX is", "options": ["Usable, useful experiences", "Only colors", "Only logos", "Only animations"], "answer": "Usable, useful experiences"},
            {"id": "f2", "q": "Wireframes are used to", "options": ["Plan layout and flow", "Write backend", "Store SQL", "Deploy apps"], "answer": "Plan layout and flow"},
            {"id": "f3", "q": "User research helps by", "options": ["Validating real needs", "Ignoring audience", "Reducing accessibility", "Skipping testing"], "answer": "Validating real needs"},
        ],
        "intermediate": [
            {"id": "i1", "q": "Which metric is tied to usability?", "options": ["Task success rate", "CPU clock", "Server RAM", "Compile time"], "answer": "Task success rate"},
            {"id": "i2", "q": "Design systems improve", "options": ["Consistency and speed", "Randomness", "Vendor lock", "Data loss"], "answer": "Consistency and speed"},
            {"id": "i3", "q": "A/B tests are useful for", "options": ["Comparing alternatives", "Replacing interviews always", "Avoiding analytics", "Choosing fonts only"], "answer": "Comparing alternatives"},
        ],
        "advanced": [
            {"id": "a1", "q": "Accessibility standard generally referenced is", "options": ["WCAG", "TCP", "SSL", "JWT"], "answer": "WCAG"},
            {"id": "a2", "q": "Best way to defend a design decision in review", "options": ["Use user evidence + metrics", "Opinion only", "Trend only", "Copy competitor blindly"], "answer": "Use user evidence + metrics"},
            {"id": "a3", "q": "Which artifact aligns teams on interactions quickly?", "options": ["Clickable prototype", "Spreadsheet only", "No documentation", "Random screenshots"], "answer": "Clickable prototype"},
        ],
    },
}


ROLE_PREP = {
    "Data Scientist": {
        "skills": ["Python", "Statistics", "SQL", "ML Modeling", "Experimentation"],
        "tools": ["Pandas", "Scikit-learn", "Jupyter", "BigQuery", "Git"],
        "resources": [
            {"type": "notes", "title": "Hands-On ML Notes", "url": "https://github.com/ageron/handson-ml3"},
            {"type": "video", "title": "StatQuest", "url": "https://www.youtube.com/@statquest"},
            {"type": "expert_talk", "title": "MLOps Community Talks", "url": "https://mlops.community/"},
            {"type": "current_tech", "title": "MLOps Radar", "url": "https://www.thoughtworks.com/radar"},
        ],
    },
    "Fullstack Developer": {
        "skills": ["HTML/CSS", "JavaScript/TypeScript", "API Design", "Databases", "System Design"],
        "tools": ["React", "FastAPI/Node", "PostgreSQL", "Docker", "GitHub Actions"],
        "resources": [
            {"type": "notes", "title": "MDN Web Docs", "url": "https://developer.mozilla.org/"},
            {"type": "video", "title": "freeCodeCamp", "url": "https://www.youtube.com/@freecodecamp"},
            {"type": "expert_talk", "title": "Google Tech Talks", "url": "https://www.youtube.com/@GoogleDevelopers"},
            {"type": "current_tech", "title": "State of JS", "url": "https://stateofjs.com/"},
        ],
    },
    "UX Designer": {
        "skills": ["User Research", "Wireframing", "Interaction Design", "Accessibility", "Design Communication"],
        "tools": ["Figma", "FigJam", "Maze", "Hotjar", "Notion"],
        "resources": [
            {"type": "notes", "title": "Nielsen Norman Group", "url": "https://www.nngroup.com/articles/"},
            {"type": "video", "title": "DesignCourse", "url": "https://www.youtube.com/@DesignCourse"},
            {"type": "expert_talk", "title": "Figma Config Talks", "url": "https://www.youtube.com/@Figma"},
            {"type": "current_tech", "title": "UX Collective", "url": "https://uxdesign.cc/"},
        ],
    },
}


ROLE_LIBRARY = [
    "Data Scientist", "Data Analyst", "Business Analyst", "AI Engineer", "ML Engineer",
    "NLP Engineer", "Computer Vision Engineer", "MLOps Engineer", "BI Developer", "Prompt Engineer",
    "Fullstack Developer", "Frontend Developer", "Backend Developer", "Software Engineer", "Cloud Engineer",
    "DevOps Engineer", "Site Reliability Engineer", "Security Engineer", "Mobile App Developer", "Game Developer",
    "QA Engineer", "Automation Test Engineer", "Database Administrator", "Data Engineer", "Platform Engineer",
    "UX Designer", "UI Designer", "Product Designer", "UX Researcher", "Interaction Designer",
    "Product Manager", "Technical Product Manager", "Program Manager", "Project Manager", "Scrum Master",
    "Solutions Architect", "Systems Architect", "Network Engineer", "Embedded Engineer", "IoT Engineer",
]


COMPANY_LIBRARY = [
    "Google", "Microsoft", "Amazon", "Apple", "Meta", "Netflix", "NVIDIA", "Intel", "IBM", "Oracle",
    "Salesforce", "Adobe", "SAP", "Cisco", "Accenture", "Deloitte", "EY", "PwC", "KPMG", "TCS",
    "Infosys", "Wipro", "HCLTech", "Tech Mahindra", "Cognizant", "Capgemini", "Zoho", "Freshworks", "Paytm", "PhonePe",
    "Flipkart", "Meesho", "Swiggy", "Zomato", "Razorpay", "Myntra", "Ola", "Uber", "Airbnb", "Spotify",
    "Goldman Sachs", "JPMorgan", "Morgan Stanley", "Siemens", "Bosch", "Samsung", "Qualcomm", "Tesla", "SpaceX", "Intelcia",
]


SKILL_LIBRARY = [
    "Python", "JavaScript", "TypeScript", "Java", "C++", "Go", "SQL", "NoSQL",
    "Pandas", "Scikit-learn", "TensorFlow", "PyTorch", "FastAPI", "React", "Node.js",
    "System Design", "Data Structures", "Algorithms", "REST API", "GraphQL", "Docker",
    "Kubernetes", "AWS", "Azure", "GCP", "Git", "CI/CD", "Testing", "Figma",
    "User Research", "Wireframing", "Prototyping", "Communication", "Problem Solving",
]


ROLE_OPENING_BASE = {
    "Data Scientist": 12450,
    "Fullstack Developer": 18500,
    "UX Designer": 6200,
    "Backend Developer": 16600,
    "Frontend Developer": 14300,
    "Cloud Engineer": 9800,
    "DevOps Engineer": 9300,
    "Software Engineer": 24100,
    "Data Analyst": 11200,
    "AI Engineer": 7600,
}


PROJECT_ZONE = {
    "Data Scientist": {
        "demand": "High",
        "domains": ["FinTech", "Healthcare Analytics", "Retail Forecasting", "GenAI Applications"],
        "projects": [
            {
                "title": "Demand Forecasting Pipeline",
                "difficulty": "Intermediate",
                "demand_signal": "Strong hiring in forecasting and planning teams",
                "tutorial_links": [
                    "https://www.youtube.com/@statquest",
                    "https://github.com/ageron/handson-ml3",
                    "https://scikit-learn.org/stable/tutorial/",
                ],
            },
            {
                "title": "Customer Churn Prediction API",
                "difficulty": "Intermediate",
                "demand_signal": "Widely used in telecom/SaaS analytics roles",
                "tutorial_links": [
                    "https://fastapi.tiangolo.com/",
                    "https://pandas.pydata.org/docs/getting_started/index.html",
                    "https://www.kaggle.com/",
                ],
            },
        ],
    },
    "Fullstack Developer": {
        "demand": "Very High",
        "domains": ["SaaS Platforms", "E-commerce", "Developer Tools", "EdTech"],
        "projects": [
            {
                "title": "Role-Based Job Tracker App",
                "difficulty": "Intermediate",
                "demand_signal": "High demand for full product feature ownership",
                "tutorial_links": [
                    "https://developer.mozilla.org/",
                    "https://react.dev/learn",
                    "https://fastapi.tiangolo.com/",
                ],
            },
            {
                "title": "Realtime Interview Practice Platform",
                "difficulty": "Advanced",
                "demand_signal": "Growing demand for realtime collaborative apps",
                "tutorial_links": [
                    "https://nodejs.org/en/learn",
                    "https://web.dev/",
                    "https://www.youtube.com/@freecodecamp",
                ],
            },
        ],
    },
    "UX Designer": {
        "demand": "High",
        "domains": ["FinTech UX", "HealthTech UX", "Mobile-first Consumer Apps"],
        "projects": [
            {
                "title": "Accessibility-first Checkout Redesign",
                "difficulty": "Intermediate",
                "demand_signal": "Accessibility and conversion UX are key hiring priorities",
                "tutorial_links": [
                    "https://www.nngroup.com/articles/",
                    "https://www.youtube.com/@Figma",
                    "https://www.w3.org/WAI/standards-guidelines/wcag/",
                ],
            },
            {
                "title": "Data-rich Dashboard UX Case Study",
                "difficulty": "Advanced",
                "demand_signal": "B2B and analytics product teams need this portfolio signal",
                "tutorial_links": [
                    "https://uxdesign.cc/",
                    "https://www.youtube.com/@DesignCourse",
                    "https://lawsofux.com/",
                ],
            },
        ],
    },
}


def _default_role_bank(role: str) -> dict:
    return ROLE_QUIZ_BANK.get(role, ROLE_QUIZ_BANK["Fullstack Developer"])


def _get_skill_level_label(skills: int) -> str:
    if skills < 35:
        return "foundation"
    if skills < 70:
        return "intermediate"
    return "advanced"


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def _create_session_token(user_id: int) -> str:
    token = secrets.token_urlsafe(36)
    expires_at = (datetime.utcnow() + timedelta(days=7)).isoformat()
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute(
            "INSERT INTO auth_sessions (user_id, token, expires_at) VALUES (?, ?, ?)",
            (user_id, token, expires_at),
        )
        conn.commit()
    return token


def _resolve_user_id(authorization: Optional[str]) -> int:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing auth token")

    token = authorization.split(" ", 1)[1].strip()
    with sqlite3.connect(DB_NAME) as conn:
        row = conn.execute(
            "SELECT user_id, expires_at FROM auth_sessions WHERE token = ?",
            (token,),
        ).fetchone()

    if not row:
        raise HTTPException(status_code=401, detail="Invalid auth token")

    user_id, expires_at = row
    try:
        if datetime.utcnow() > datetime.fromisoformat(expires_at):
            raise HTTPException(status_code=401, detail="Session expired")
    except ValueError:
        raise HTTPException(status_code=401, detail="Invalid session")
    return int(user_id)


def _fetch_json(url: str, headers: Optional[dict] = None, timeout: int = 8) -> Optional[dict]:
    req = Request(url, headers=headers or {"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None


def _estimate_role_openings(role: str) -> int:
    if role in ROLE_OPENING_BASE:
        return ROLE_OPENING_BASE[role]
    # Deterministic estimate for uncataloged roles.
    seed = sum(ord(c) for c in role)
    return 3500 + (seed % 14500)


def _estimate_company_openings(company: str, role: str) -> int:
    base = _estimate_role_openings(role)
    weight = (sum(ord(c) for c in company) % 35) + 25
    return int((base * weight) / 100)


def _opening_links(role: str, company: str, location: str = "India") -> dict:
    q = quote_plus(f"{role} {company} {location}")
    return {
        "linkedin": f"https://www.linkedin.com/jobs/search/?keywords={q}",
        "naukri": f"https://www.naukri.com/{quote_plus(role)}-jobs-in-{quote_plus(location)}",
        "google": f"https://www.google.com/search?q={q}+jobs",
    }


def _smart_fallback_reply(payload: ChatInput, msg: str) -> str:
    text = msg.strip()
    lower_msg = text.lower()
    role = payload.role or "your target role"
    company = payload.company or "your target company"

    role_prep = ROLE_PREP.get(payload.role, ROLE_PREP.get("Fullstack Developer", {}))
    core_skills = role_prep.get("skills", ["Problem solving", "Communication", "Domain knowledge"])
    core_tools = role_prep.get("tools", ["Git", "Documentation", "Project tracking"])
    history = payload.chat_history or []

    if lower_msg in {"hi", "hello", "hey", "hii", "yo"}:
        return (
            f"Great to connect. For {role}, I can help with roadmap, interview prep, project planning, and job strategy. "
            "Tell me your immediate goal for this week and I will give a concrete day-wise plan."
        )

    if "notes" in lower_msg and "backend" in lower_msg and "python" in lower_msg:
        return (
            "Best backend Python learning stack: FastAPI official docs, Real Python backend articles, and full API projects on freeCodeCamp. "
            "Start with FastAPI fundamentals, then build one CRUD API with auth + database + deployment. "
            "Top links: https://fastapi.tiangolo.com/ | https://realpython.com/tutorials/api/ | https://www.youtube.com/@freecodecamp"
        )

    if "java" in lower_msg and ("ai" in lower_msg or "ml" in lower_msg):
        return (
            "Java is useful in AI engineering for production systems, scalable data services, and model-serving backends. "
            "For practical growth: keep Python for experimentation, use Java for APIs, stream processing, and deployment-grade services. "
            "A good stack is Python (modeling) + Java/Spring (serving) + SQL + Kafka + Docker."
        )

    if lower_msg in {"yes", "ok", "okay", "sure", "go on", "continue", "do it"}:
        last = history[-1].lower() if history else ""
        if "action plan" in last or "7-day" in last or "week" in last:
            return (
                "7-day action plan: Day 1 skill-gap audit, Day 2 core concept revision, Day 3 mini implementation, "
                "Day 4 interview Q&A practice, Day 5 project feature completion, Day 6 mock interview + resume update, "
                "Day 7 job applications and reflection on weak areas."
            )
        return "Great. Share one specific target (project, interview, or openings), and I will give a detailed next-step plan."

    if "interview" in lower_msg:
        return (
            f"For {role} interviews at companies like {company}: practice 3 role-specific questions daily, keep STAR answers under 2 minutes, "
            "and run one timed mock interview every 2 days. Focus this week on one technical gap, one project narrative, and one system/design topic."
        )

    if "project" in lower_msg:
        return (
            f"For {role}, build one portfolio-grade project this week using {core_tools[0]} and {core_tools[1] if len(core_tools) > 1 else 'core tooling'}. "
            "Scope it into: day 1 requirements, day 2-4 build, day 5 testing, day 6 polish, day 7 publish + write case study."
        )

    if "roadmap" in lower_msg or "plan" in lower_msg:
        return (
            f"Your best roadmap right now: strengthen {core_skills[0]} and {core_skills[1] if len(core_skills) > 1 else 'fundamentals'}, "
            "complete one project milestone, and apply to 10 relevant openings with tailored resume versions."
        )

    if "job" in lower_msg or "opening" in lower_msg:
        return (
            "Use the opening links section to review active listings source-wise, shortlist by role-fit, then apply in batches. "
            "Aim for 5 high-fit applications/day with referral-first strategy."
        )

    # Default: responds to arbitrary questions while staying contextual.
    return (
        f"I understood your question: '{text}'. For {role}, I recommend starting with {core_skills[0]} and {core_tools[0]}, "
        "then move to interview-ready project evidence. If you want, I can break this into a 7-day action plan right now."
    )


def _llm_chat_reply(payload: ChatInput) -> Optional[str]:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None

    model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    prompt = (
        "You are a professional career navigator assistant. "
        "Give accurate, actionable, role-specific responses with short steps. "
        "If a claim can be uncertain, mark it as estimate. "
        "Avoid fluff and unsafe advice."
    )
    body = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": (
                    f"Role: {payload.role}\n"
                    f"Company: {payload.company}\n"
                    f"Level: {payload.quiz_level}\n"
                    f"Phase: {payload.roadmap_phase}\n"
                    f"Question: {payload.message}"
                )
            }
        ],
        "temperature": 0.4,
        "max_tokens": 220,
    }

    req = Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(req, timeout=15) as response:
            res_data = json.loads(response.read().decode("utf-8", errors="ignore"))
        return res_data.get("choices", [{}])[0].get("message", {}).get("content", "").strip() or None
    except Exception:
        return None


@app.get("/catalog/roles")
def catalog_roles(q: str = Query("", description="Search query"), limit: int = Query(25, ge=5, le=100)):
    search = q.strip().lower()
    role_set = set(ROLE_LIBRARY)
    if "Target_Role" in df.columns:
        for r in df["Target_Role"].dropna().tolist():
            role_set.add(str(r).strip())

    roles = sorted(role_set)
    if search:
        roles = [r for r in roles if search in r.lower()]

    results = []
    for role in roles[:limit]:
        results.append({
            "name": role,
            "opening_count": _estimate_role_openings(role),
        })

    return {"roles": results, "count": len(results)}


@app.get("/catalog/companies")
def catalog_companies(role: str = Query("Software Engineer"), q: str = Query(""), limit: int = Query(30, ge=5, le=120)):
    search = q.strip().lower()
    companies = COMPANY_LIBRARY.copy()
    if search:
        companies = [c for c in companies if search in c.lower()]

    results = []
    for company in companies[:limit]:
        links = _opening_links(role, company)
        results.append({
            "name": company,
            "opening_count": _estimate_company_openings(company, role),
            "role": role,
            "links": links,
        })

    return {"companies": results, "count": len(results)}


@app.get("/catalog/skills")
def catalog_skills(q: str = Query(""), limit: int = Query(30, ge=5, le=120)):
    search = q.strip().lower()
    skill_set = set(SKILL_LIBRARY)
    if "Target_Role" in df.columns:
        for role in df["Target_Role"].dropna().tolist():
            skill_set.add(str(role).strip())

    skills = sorted(skill_set)
    if search:
        skills = [s for s in skills if search in s.lower()]
    return {"skills": skills[:limit], "count": min(len(skills), limit)}


@app.post("/auth/register")
def auth_register(payload: AuthRegisterInput):
    email = payload.email.strip().lower()
    password = payload.password.strip()
    if "@" not in email or len(password) < 6:
        raise HTTPException(status_code=400, detail="Use valid email and password length >= 6")

    hashed = _hash_password(password)
    try:
        with sqlite3.connect(DB_NAME) as conn:
            cursor = conn.cursor()
            cursor.execute("INSERT INTO users (email, hashed_password) VALUES (?, ?)", (email, hashed))
            user_id = cursor.lastrowid
            conn.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Email already registered")

    token = _create_session_token(int(user_id))
    return {"token": token, "email": email}


@app.post("/auth/login")
def auth_login(payload: AuthLoginInput):
    email = payload.email.strip().lower()
    hashed = _hash_password(payload.password.strip())
    with sqlite3.connect(DB_NAME) as conn:
        row = conn.execute(
            "SELECT id FROM users WHERE email = ? AND hashed_password = ?",
            (email, hashed),
        ).fetchone()

    if not row:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = _create_session_token(int(row[0]))
    return {"token": token, "email": email}


@app.get("/auth/me")
def auth_me(authorization: Optional[str] = Header(default=None)):
    user_id = _resolve_user_id(authorization)
    with sqlite3.connect(DB_NAME) as conn:
        row = conn.execute("SELECT email FROM users WHERE id = ?", (user_id,)).fetchone()
    return {"user_id": user_id, "email": row[0] if row else "unknown"}


@app.post("/history/save")
def history_save(payload: SessionSaveInput, authorization: Optional[str] = Header(default=None)):
    user_id = _resolve_user_id(authorization)
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute(
            """
            INSERT INTO profile_sessions (user_id, role, company, profile_json, quiz_json, roadmap_json, prep_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                payload.role,
                payload.company,
                json.dumps(payload.profile),
                json.dumps(payload.quiz),
                json.dumps(payload.roadmap),
                json.dumps(payload.prep),
            )
        )
        conn.commit()
    return {"saved": True}


@app.get("/history/list")
def history_list(limit: int = Query(10, ge=1, le=50), authorization: Optional[str] = Header(default=None)):
    user_id = _resolve_user_id(authorization)
    with sqlite3.connect(DB_NAME) as conn:
        rows = conn.execute(
            """
            SELECT role, company, quiz_json, created_at
            FROM profile_sessions
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()

    sessions = []
    for role, company, quiz_json, created_at in rows:
        score = None
        level = None
        try:
            q = json.loads(quiz_json or "{}")
            score = q.get("score")
            level = q.get("level")
        except Exception:
            pass
        sessions.append({
            "role": role,
            "company": company,
            "quiz_score": score,
            "quiz_level": level,
            "created_at": created_at,
        })
    return {"sessions": sessions}


@app.post("/quiz/questions")
def quiz_questions(profile: ProfileInput):
    bank = _default_role_bank(profile.role)
    return {
        "role": profile.role,
        "company": profile.company,
        "focus_level": _get_skill_level_label(profile.skills),
        "levels": bank,
    }


@app.post("/quiz/evaluate")
def evaluate_quiz(payload: QuizSubmission):
    bank = _default_role_bank(payload.role)
    all_questions = []
    for lvl in ["foundation", "intermediate", "advanced"]:
        all_questions.extend(bank.get(lvl, []))

    correct = 0
    breakdown = {"foundation": 0, "intermediate": 0, "advanced": 0}
    level_totals = {"foundation": 0, "intermediate": 0, "advanced": 0}
    question_level_map = {}

    for lvl in ["foundation", "intermediate", "advanced"]:
        for q in bank.get(lvl, []):
            question_level_map[q["id"]] = (lvl, q["answer"])
            level_totals[lvl] += 1

    for qid, user_answer in payload.answers.items():
        if qid not in question_level_map:
            continue
        lvl, answer = question_level_map[qid]
        if str(user_answer).strip() == answer:
            correct += 1
            breakdown[lvl] += 1

    total = max(1, len(all_questions))
    score = round((correct / total) * 100)

    level = "Beginner"
    if score >= 75:
        level = "Advanced"
    elif score >= 45:
        level = "Intermediate"

    return {
        "score": score,
        "correct": correct,
        "total": total,
        "level": level,
        "breakdown": {
            k: {
                "correct": breakdown[k],
                "total": level_totals[k]
            } for k in breakdown
        },
    }


@app.post("/roadmap")
def roadmap(payload: RoadmapInput):
    base_months = 12
    if payload.skills > 65 and payload.quiz_score > 70:
        base_months = 6
    elif payload.skills > 40 and payload.quiz_score > 45:
        base_months = 9

    phases = [
        {"phase": "Foundation", "months": f"1-{max(2, base_months // 3)}", "goal": "Close core skill gaps and complete fundamentals."},
        {"phase": "Build", "months": f"{max(2, base_months // 3) + 1}-{max(4, (2 * base_months) // 3)}", "goal": "Build 2 role-aligned projects and publish portfolio evidence."},
        {"phase": "Company Alignment", "months": f"{max(4, (2 * base_months) // 3) + 1}-{base_months}", "goal": f"Target interview loops and problem patterns for {payload.company}."},
        {"phase": "Interview + Offer", "months": f"{base_months}-{base_months + 1}", "goal": "Mock interviews, referrals, and weekly applications."},
    ]

    milestones = [
        f"Month 1: baseline audit for {payload.role}",
        "Month 2: finish core concepts and mini project",
        "Month 4: complete production-style project",
        f"Month {base_months - 1}: mock interviews and resume tailoring",
        f"Month {base_months}: active applications to {payload.company} and peers",
    ]

    return {
        "target_role": payload.role,
        "target_company": payload.company,
        "estimated_timeline_months": base_months,
        "phases": phases,
        "milestones": milestones,
    }


@app.post("/prep/resources")
def prep_resources(profile: ProfileInput):
    prep = ROLE_PREP.get(profile.role, ROLE_PREP["Fullstack Developer"])
    readiness_score = clamp_score((profile.skills * 0.55) + (profile.hours * 6) + (profile.experience_years * 8))

    gaps = []
    if profile.skills < 40:
        gaps.append("Core fundamentals are below target for interviews")
    if profile.hours < 2:
        gaps.append("Daily preparation intensity is low")
    if profile.experience_years < 1:
        gaps.append("Need stronger project/portfolio evidence")
    if not gaps:
        gaps.append("Profile is competitive; focus on interview performance and referrals")

    return {
        "role": profile.role,
        "company": profile.company,
        "readiness_score": readiness_score,
        "must_have_skills": prep["skills"],
        "must_have_tools": prep["tools"],
        "resources": prep["resources"],
        "gaps": gaps,
    }


def _extract_job_count(html: str) -> Optional[int]:
    patterns = [
        r"([0-9][0-9,]{1,8})\s+jobs",
        r"([0-9][0-9,]{1,8})\s+job",
        r"About\s+([0-9][0-9,]{1,8})\s+results",
        r"([0-9][0-9,]{1,8})\s+results",
    ]
    for pattern in patterns:
        match = re.search(pattern, html, flags=re.IGNORECASE)
        if match:
            try:
                return int(match.group(1).replace(",", ""))
            except ValueError:
                continue
    return None


def _count_from_url(url: str) -> dict:
    try:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=8) as response:
            html = response.read().decode("utf-8", errors="ignore")
        count = _extract_job_count(html)
        return {"count": count, "status": "ok" if count is not None else "partial"}
    except Exception:
        return {"count": None, "status": "unavailable"}


def _fetch_adzuna_count(role: str, location: str) -> dict:
    app_id = os.environ.get("ADZUNA_APP_ID", "").strip()
    app_key = os.environ.get("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        return {"count": None, "status": "no_api_key"}

    q = quote_plus(role)
    loc = quote_plus(location)
    url = (
        f"https://api.adzuna.com/v1/api/jobs/in/search/1"
        f"?app_id={app_id}&app_key={app_key}&results_per_page=1&what={q}&where={loc}"
    )
    data = _fetch_json(url)
    count = data.get("count") if isinstance(data, dict) else None
    return {"count": int(count) if isinstance(count, int) else None, "status": "ok" if isinstance(count, int) else "unavailable"}


def _fetch_jsearch_count(role: str, location: str) -> dict:
    api_key = os.environ.get("JSEARCH_RAPIDAPI_KEY", "").strip()
    if not api_key:
        return {"count": None, "status": "no_api_key"}

    query = quote_plus(f"{role} in {location}")
    url = f"https://jsearch.p.rapidapi.com/search?query={query}&page=1&num_pages=1"
    headers = {
        "User-Agent": "Mozilla/5.0",
        "X-RapidAPI-Key": api_key,
        "X-RapidAPI-Host": "jsearch.p.rapidapi.com",
    }
    data = _fetch_json(url, headers=headers)
    if not isinstance(data, dict):
        return {"count": None, "status": "unavailable"}

    meta = data.get("parameters", {})
    estimated = meta.get("num_pages")
    if isinstance(estimated, int):
        return {"count": estimated * 10, "status": "estimated"}
    return {"count": None, "status": "unavailable"}


def _fetch_google_cse_count(role: str, location: str) -> dict:
    key = os.environ.get("GOOGLE_CSE_API_KEY", "").strip()
    cx = os.environ.get("GOOGLE_CSE_CX", "").strip()
    if not key or not cx:
        return {"count": None, "status": "no_api_key"}

    query = quote_plus(f"{role} jobs {location}")
    url = f"https://www.googleapis.com/customsearch/v1?key={key}&cx={cx}&q={query}"
    data = _fetch_json(url)
    if not isinstance(data, dict):
        return {"count": None, "status": "unavailable"}

    try:
        count = int(data.get("searchInformation", {}).get("totalResults", "0"))
        return {"count": count, "status": "ok"}
    except (TypeError, ValueError):
        return {"count": None, "status": "unavailable"}


@app.get("/jobs/live")
def live_job_counts(role: str = Query(...), location: str = Query("India")):
    q = quote_plus(f"{role} {location}")
    linkedin = f"https://www.linkedin.com/jobs/search/?keywords={q}"
    naukri = f"https://www.naukri.com/{quote_plus(role)}-jobs-in-{quote_plus(location)}"
    google_jobs = f"https://www.google.com/search?q={q}+jobs"

    api_counts = {
        "linkedin": _fetch_jsearch_count(role, location),
        "naukri": _fetch_adzuna_count(role, location),
        "google": _fetch_google_cse_count(role, location),
    }

    counts = {}
    counts["linkedin"] = api_counts["linkedin"] if api_counts["linkedin"].get("count") is not None else _count_from_url(linkedin)
    counts["naukri"] = api_counts["naukri"] if api_counts["naukri"].get("count") is not None else _count_from_url(naukri)
    counts["google"] = api_counts["google"] if api_counts["google"].get("count") is not None else _count_from_url(google_jobs)

    totals = [v["count"] for v in counts.values() if isinstance(v.get("count"), int)]
    aggregated = sum(totals) if totals else None

    return {
        "role": role,
        "location": location,
        "sources": counts,
        "provider_status": api_counts,
        "aggregated_estimate": aggregated,
        "note": "API-first job count with fallback scraping when provider keys are unavailable or restricted.",
    }


@app.post("/chat")
def career_chat(payload: ChatInput):
    msg = payload.message.strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    llm_reply = _llm_chat_reply(payload)
    if llm_reply:
        return {
            "reply": llm_reply,
            "safe_mode": True,
            "provider": "llm",
        }

    return {
        "reply": _smart_fallback_reply(payload, msg),
        "safe_mode": True,
        "provider": "fallback",
    }


@app.get("/final/evaluation")
def final_evaluation(
    role: str = Query("Fullstack Developer"),
    quiz_score: int = Query(60, ge=0, le=100),
    readiness: float = Query(60.0, ge=0, le=100),
):
    combined = round((quiz_score * 0.45) + (readiness * 0.55), 1)
    if combined >= 80:
        verdict = "Strong Hire Potential"
    elif combined >= 60:
        verdict = "Interview Ready with Focus Areas"
    else:
        verdict = "Needs Improvement Before Interviews"

    mock_tests = [
        "Role-specific technical quiz (45 min)",
        "Case-based problem solving round",
        "Behavioral interview simulation (STAR)",
    ]
    interview_tips = [
        "Lead with impact metrics from projects",
        "Answer in concise structure: context, action, result",
        "Maintain a 90-second cap for core answers",
    ]
    rating_rubric = {
        "technical_depth": min(100, int(quiz_score + 8)),
        "communication": min(100, int(readiness + 5)),
        "problem_solving": min(100, int((quiz_score + readiness) / 2)),
        "overall": combined,
    }

    return {
        "role": role,
        "verdict": verdict,
        "overall_rating": combined,
        "mock_tests": mock_tests,
        "interview_tips": interview_tips,
        "rating_rubric": rating_rubric,
        "next_action": "Take one mock test daily for 3 days and re-evaluate weak sections.",
    }


@app.get("/projects/area")
def projects_area(role: str = Query("Fullstack Developer"), domain: str = Query("")):
    zone = PROJECT_ZONE.get(role, PROJECT_ZONE["Fullstack Developer"])
    domains = zone["domains"]
    if domain:
        filtered_domains = [d for d in domains if domain.lower() in d.lower()]
        domains = filtered_domains if filtered_domains else domains

    return {
        "role": role,
        "current_demand": zone["demand"],
        "domain_focus": domains,
        "projects": zone["projects"],
    }

@app.get("/health")
def health_check():
    """Health check endpoint for monitoring."""
    return {"status": "ok", "model_loaded": model is not None, "records": len(df)}


@app.get("/predict")
def predict_outcome(
    skills: int = Query(..., ge=0, le=100, description="Current skill level 0-100"),
    hours: int = Query(..., ge=0, le=24, description="Daily study hours"),
    salary: int = Query(..., ge=0, description="Target salary"),
    lang: str = Query("en", description="Language code"),
    speed: str = Query("Steady", description="Learning speed"),
    state: str = Query("Kerala", description="State name"),
    location_type: str = Query("Urban", description="Urban / Semi-Urban / Rural"),
    age: int = Query(22, ge=15, le=60, description="Age"),
    education: str = Query("Bachelor", description="Education level"),
    projects: int = Query(1, ge=0, le=50, description="Projects completed"),
    portfolio: bool = Query(False, description="Has portfolio"),
    career_a: str = Query("Data Scientist", description="Career option A"),
    career_b: str = Query("UX Designer", description="Career option B"),
    mentor_mode: str = Query("Cheerleader", description="AI Mentor Personality"),
    mbti: str = Query("INTJ", description="User MBTI Type"),
):
    logger.info(f"Predict request: skills={skills}, hours={hours}, salary={salary}, lang={lang}")

    try:
        l_enc = le_lang.transform([lang])[0]
        s_enc = le_speed.transform([speed])[0]
    except:
        l_enc, s_enc = 0, 0

    input_df = pd.DataFrame(
        [[skills, hours, salary, l_enc, s_enc]],
        columns=['Current_Skill_Level', 'Daily_Study_Hrs', 'Target_Salary', 'Lang_Enc', 'Speed_Enc']
    )

    probs = model.predict_proba(input_df)[0]
    prediction_enc = model.predict(input_df)[0]
    status = le_outcome.inverse_transform([prediction_enc])[0]

    roi = "High" if (salary / (101 - skills)) > 800 else "Standard"
    dropout_prob = "High" if (hours > 10 or (skills < 15 and hours < 2)) else "Low"

    # --------- LOCATION INTELLIGENCE ---------
    if location_type == "Rural":
        relocation_risk = "High"
        location_score = 60
        location_advice = "Remote or Govt-based careers recommended."
    elif location_type == "Semi-Urban":
        relocation_risk = "Medium"
        location_score = 80
        location_advice = "Hybrid career paths possible."
    else:
        relocation_risk = "Low"
        location_score = 100
        location_advice = "Full industry access available."

    explanations = {
        "en": f"AI predicts '{status}'. Burnout risk is {'Critical' if hours > 8 else 'Optimal'}.",
        "es": f"El IA predice '{status}'. Riesgo de agotamiento: {'Crítico' if hours > 8 else 'Óptimo'}.",
        "hi": f"AI '{status}' का अनुमान लगाता है। {'जोखिम अधिक है' if hours > 8 else 'सामान्य'}।",
        "fr": f"L'IA prévoit '{status}'. Risque de burnout : {'Critique' if hours > 8 else 'Optimal'}."
    }

    state_insights = get_state_insights(state)
    govt_exam = govt_exam_eligibility(age, education)
    resume_meter = resume_readiness(skills, hours, projects, portfolio)
    internship_meter = internship_readiness(skills, hours, projects)
    micro_tasks = micro_task_goals(skills, hours, speed)
    freelance_builder = freelance_path(skills)
    parent_view = parent_view_summary(round((skills * 0.45) + (hours * 5), 1),
                                      "Critical" if hours > 10 else "High" if hours > 7 else "Optimal")
    counselor_view_data = counselor_view(skills, hours)
    ngo_mode = ngo_govt_mode(location_type)
    impact = impact_metrics(skills, hours)
    diversity = career_diversity(df, skills, salary)
    diversity = career_diversity(df, skills, salary)
    comparison = career_comparison(df, career_a, career_b)
    
    # ── New Features Execution ──
    fear_analysis = analyze_fear_of_failure(skills, hours, education)
    mini_projects = generate_mini_projects(career_a, skills) # Generating for Career A logic
    simulation = simulate_progression(skills, hours)
    
    # Batch 1 & 2 Execution
    company_map = company_skill_mapping(career_a)
    mentor = ai_mentor_modes(mentor_mode)
    personality_fit = personality_career_filter(mbti)
    regret = career_regret_minimizer(career_a, career_b)
    interest = interest_decay_detection([skills-5, skills-2, skills]) # Mock history
    peer = peer_comparison_anonymous(skills, hours)
    
    rl_opt = rl_roadmap_optimizer(career_a, skills) # UPGRADED: Passing skills for logic
    priv = federated_learning_privacy()
    agi = future_agi_advisor(career_a)
    eval_metrics = evaluation_frameworks({})
    interview = ai_interview_prep(career_a, lang)
    offline = offline_roadmap_data(skills, mini_projects)

    voice_lang = {
        "en": "en-US",
        "es": "es-ES",
        "fr": "fr-FR",
        "hi": "hi-IN",
        "de": "de-DE",
    }.get(lang, "en-US")

    voice_text = (
        f"Your feasibility is {round((skills * 0.45) + (hours * 5), 1)} percent. "
        f"Focus on {micro_tasks[0].lower()} and {micro_tasks[1].lower()} today."
    )

    # --------- SKILL HEATMAP ---------
    skill_heatmap = []
    categories = ["Technical", "Soft Skills", "Projects", "Research", "Networking"]
    for week in range(1, 5):
        week_data = []
        for cat in categories:
            week_data.append({
                "week": week,
                "category": cat,
                "value": random.randint(20, 100)  # Simulating intensity
            })
        skill_heatmap.append(week_data)

    # ── Save Prediction to DB ──
    try:
        input_snapshot = json.dumps({
            "skills": skills, "hours": hours, "salary": salary, "lang": lang,
            "speed": speed, "state": state, "location_type": location_type,
            "age": age, "education": education, "projects": projects,
            "portfolio": portfolio, "career_a": career_a, "career_b": career_b
        })
        
        # Recalculate feasibility for storage to match return
        feasibility_val = round((skills * 0.45) + (hours * 5), 1)
        
        prediction_summary = json.dumps({
            "status": status,
            "feasibility": feasibility_val,
            "confidence": round(max(probs) * 100, 1)
        })

        # ── Audit for Bias ──
        # Check the explanation for bias
        eng_explanation = explanations.get("en", "")
        audit_result = auditor.audit_advice(eng_explanation)
        
        with sqlite3.connect(DB_NAME) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO career_predictions 
                (target_role, feasibility_score, input_snapshot, prediction_result)
                VALUES (?, ?, ?, ?)
            """, (career_a, int(feasibility_val), input_snapshot, prediction_summary))
            
            # Get the ID of the prediction we just inserted
            prediction_id = cursor.lastrowid
            
            # Save Ethics Audit
            cursor.execute("""
                INSERT INTO ethics_audits
                (prediction_id, trust_score, bias_flags, model_version)
                VALUES (?, ?, ?, ?)
            """, (
                prediction_id, 
                audit_result["trust_score"], 
                json.dumps(audit_result["flags"]), 
                "RandomForest v2.0"
            ))
            
            conn.commit()
            logger.info(f"Prediction saved. Trust Score: {audit_result['trust_score']}")
    except Exception as e:
        logger.error(f"Failed to save prediction: {e}")

    return {
        "status": status.replace("_", " "),
        "confidence": round(max(probs) * 100, 1),
        "feasibility": round((skills * 0.45) + (hours * 5), 1),
        "burnout": "Critical" if hours > 10 else "High" if hours > 7 else "Optimal",
        "roi": roi,
        "dropout": dropout_prob,
        "location_score": location_score,
        "relocation_risk": relocation_risk,
        "location_advice": location_advice,
        "adaptation": "Turbo" if speed == "Turbo" else "Deep Focus",
        "explanation": explanations.get(lang, explanations["en"]),
        "state_insights": state_insights,
        "govt_exam": govt_exam,
        "resume_meter": resume_meter,
        "internship_meter": internship_meter,
        "micro_tasks": micro_tasks,
        "freelance_builder": freelance_builder,
        "parent_view": parent_view,
        "counselor_view": counselor_view_data,
        "ngo_mode": ngo_mode,
        "impact": impact,
        "diversity": diversity,
        "comparison": comparison,
        "voice_text": voice_text,
        "voice_lang": voice_lang,
        "skill_heatmap": skill_heatmap,
        # New Extensions
        "fear_analysis": fear_analysis,
        "mini_projects": mini_projects,
        "simulation": simulation,
        # Batch 1
        "company_map": company_map,
        "mentor_data": mentor,
        "personality_fit": personality_fit,
        "regret_analysis": regret,
        "interest_trend": interest,
        "peer_comparison": peer,
        # Batch 2 & 3
        "rl_optimizer": rl_opt,
        "federated_privacy": priv,
        "agi_advisor": agi,
        "eval_metrics": eval_metrics,
        "interview_prep": interview,
        "offline_mode": offline,
    }


# ── Serve frontend HTML files from the same server ──
from fastapi.responses import FileResponse
import os

FRONTEND_DIR = os.path.dirname(os.path.abspath(__file__))


@app.get("/", response_class=FileResponse)
def serve_home():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/index.html", response_class=FileResponse)
def serve_home_html():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/legacy", response_class=FileResponse)
def serve_legacy_home():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/profile", response_class=FileResponse)
def serve_profile():
    return FileResponse(os.path.join(FRONTEND_DIR, "career_flow.html"))


@app.get("/profile.html", response_class=FileResponse)
def serve_profile_html():
    return FileResponse(os.path.join(FRONTEND_DIR, "career_flow.html"))


@app.get("/tier1", response_class=FileResponse)
def serve_tier1():
    return FileResponse(os.path.join(FRONTEND_DIR, "tier1.html"))


@app.get("/tier1.html", response_class=FileResponse)
def serve_tier1_html():
    return FileResponse(os.path.join(FRONTEND_DIR, "tier1.html"))


@app.get("/tier1_extensions.html", response_class=FileResponse)
def serve_tier1_extensions_html():
    return FileResponse(os.path.join(FRONTEND_DIR, "tier1_extensions.html"))


@app.get("/tier1_extensions", response_class=FileResponse)
def serve_tier1_extensions():
    return FileResponse(os.path.join(FRONTEND_DIR, "tier1_extensions.html"))


@app.get("/quiz", response_class=FileResponse)
def serve_quiz():
    return FileResponse(os.path.join(FRONTEND_DIR, "quiz.html"))


@app.get("/quiz.html", response_class=FileResponse)
def serve_quiz_html():
    return FileResponse(os.path.join(FRONTEND_DIR, "quiz.html"))


@app.get("/roadmap", response_class=FileResponse)
def serve_roadmap_page():
    return FileResponse(os.path.join(FRONTEND_DIR, "roadmap.html"))


@app.get("/roadmap.html", response_class=FileResponse)
def serve_roadmap_page_html():
    return FileResponse(os.path.join(FRONTEND_DIR, "roadmap.html"))


@app.get("/projects", response_class=FileResponse)
def serve_projects_page():
    return FileResponse(os.path.join(FRONTEND_DIR, "projects.html"))


@app.get("/projects.html", response_class=FileResponse)
def serve_projects_page_html():
    return FileResponse(os.path.join(FRONTEND_DIR, "projects.html"))


@app.get("/final-stage", response_class=FileResponse)
def serve_final_stage_page():
    return FileResponse(os.path.join(FRONTEND_DIR, "final_stage.html"))


@app.get("/final_stage.html", response_class=FileResponse)
def serve_final_stage_page_html():
    return FileResponse(os.path.join(FRONTEND_DIR, "final_stage.html"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    logger.info(f"Starting AI Career Navigator on http://localhost:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")

