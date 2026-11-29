"""
YogaVision AI — Premium Real-Time Yoga Posture Detection & Biomechanical Correction
A production-quality health-tech platform built on MediaPipe + Streamlit.
"""
import os
import sys
import time
import json
import tempfile
from datetime import datetime
from typing import Any, Optional, Dict, List
import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ── Path setup + fresh module import ──────────────────────────────────────────
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
for mod in list(sys.modules.keys()):
    if mod == "src" or mod.startswith("src."):
        del sys.modules[mod]

from src.pose_detector import PoseDetector, TemporalLandmarkFilter
from src.angle_calculator import AngleCalculator
from src.classifier import YogaPoseClassifier
from src.corrector import PostureCorrector
from src.visualizer import Visualizer
from src.sample_generator import SamplePoseGenerator
from src.config import YOGA_POSES, COLOR_CORRECT, COLOR_WARNING, COLOR_INCORRECT

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="YogaVision AI",
    page_icon="🧘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# DESIGN SYSTEM — Premium CSS
# ══════════════════════════════════════════════════════════════════════════════
PREMIUM_CSS = """
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global Reset ── */
html, body, [class*="css"], [class*="st-"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
span[data-testid="stIconMaterial"],
[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-icons {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
}

/* ── Hide default Streamlit chrome (keep sidebar toggle accessible) ── */
#MainMenu, footer, .stDeployButton, [data-testid="stMainMenu"], [data-testid="stAppDeployButton"] {
    display: none !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
}
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] {
    visibility: visible !important;
    display: flex !important;
    color: #111827 !important;
}

/* ── App background ── */
.stApp {
    background-color: #F7F8FA !important;
}
section[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E8EAED !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] .block-container {
    padding: 0 !important;
}

/* ── Remove default top padding ── */
.main .block-container {
    padding-top: 1.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1400px !important;
}

/* ══ SIDEBAR BRAND ══ */
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 20px 20px 16px;
    border-bottom: 1px solid #F0F1F3;
    margin-bottom: 8px;
}
.sidebar-brand-icon {
    width: 36px; height: 36px;
    background: linear-gradient(135deg, #059669, #10b981);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 18px; flex-shrink: 0;
}
.sidebar-brand-text {
    font-size: 15px; font-weight: 700;
    color: #111827; letter-spacing: -0.3px;
}
.sidebar-brand-sub {
    font-size: 11px; color: #9CA3AF; font-weight: 400; margin-top: 1px;
}

/* ══ SIDEBAR NAV ══ */
.nav-section-label {
    font-size: 10px; font-weight: 600; letter-spacing: 0.08em;
    color: #9CA3AF; text-transform: uppercase;
    padding: 12px 20px 4px; margin: 0;
}
.nav-item {
    display: flex; align-items: center; gap: 10px;
    padding: 9px 16px 9px 20px;
    margin: 1px 8px;
    border-radius: 8px;
    font-size: 13.5px; font-weight: 500; color: #374151;
    cursor: pointer; transition: all 0.15s ease;
    text-decoration: none;
}
.nav-item:hover { background: #F3F4F6; color: #111827; }
.nav-item.active {
    background: #ECFDF5; color: #059669; font-weight: 600;
}
.nav-item .nav-icon { font-size: 16px; width: 20px; text-align: center; }

/* ══ PAGE HEADER ══ */
.page-header {
    margin-bottom: 24px;
}
.page-header-eyebrow {
    font-size: 11px; font-weight: 600; color: #059669;
    text-transform: uppercase; letter-spacing: 0.1em;
    margin-bottom: 4px;
}
.page-header-title {
    font-size: 26px; font-weight: 800; color: #111827 !important;
    letter-spacing: -0.5px; line-height: 1.2; margin: 0;
}
.page-header-subtitle {
    font-size: 14px; color: #6B7280; margin-top: 4px; font-weight: 400;
}

/* ══ STAT CARDS ══ */
.stat-card {
    background: #FFFFFF;
    border: 1px solid #E8EAED;
    border-radius: 14px;
    padding: 20px 22px;
    transition: box-shadow 0.2s ease, transform 0.2s ease;
    position: relative; overflow: hidden;
}
.stat-card:hover {
    box-shadow: 0 4px 20px rgba(0,0,0,0.07);
    transform: translateY(-1px);
}
.stat-card-accent {
    position: absolute; top: 0; left: 0;
    width: 3.5px; height: 100%; border-radius: 0;
}
.stat-card-label {
    font-size: 11.5px; font-weight: 600; color: #9CA3AF;
    text-transform: uppercase; letter-spacing: 0.06em;
    padding-right: 46px;
}
.stat-card-value {
    font-size: 30px; font-weight: 800; color: #111827;
    letter-spacing: -0.8px; line-height: 1.1; margin: 6px 0 2px;
}
.stat-card-delta {
    font-size: 12px; font-weight: 500; display: flex;
    align-items: center; gap: 3px;
}
.delta-up { color: #059669; }
.delta-down { color: #DC2626; }
.delta-neutral { color: #9CA3AF; }
.stat-card-icon {
    position: absolute; top: 18px; right: 18px;
    width: 40px; height: 40px; border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px;
}

/* ══ CONTENT CARDS ══ */
.content-card {
    background: #FFFFFF;
    border: 1px solid #E8EAED;
    border-radius: 14px;
    padding: 22px 24px;
    margin-bottom: 16px;
}
.content-card-header {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 16px;
}
.content-card-title {
    font-size: 15px; font-weight: 700; color: #111827; margin: 0;
}
.content-card-badge {
    font-size: 11px; font-weight: 600; padding: 3px 10px;
    border-radius: 20px; background: #F3F4F6; color: #6B7280;
}

/* ══ ACTIVITY ITEMS ══ */
.activity-item {
    display: flex; align-items: center; gap: 12px;
    padding: 10px 0;
    border-bottom: 1px solid #F3F4F6;
}
.activity-item:last-child { border-bottom: none; }
.activity-dot {
    width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0;
}
.activity-title { font-size: 13.5px; font-weight: 500; color: #111827; }
.activity-meta { font-size: 12px; color: #9CA3AF; }
.activity-score {
    margin-left: auto;
    font-size: 13px; font-weight: 700;
}

/* ══ WEEKLY BAR CHART ══ */
.week-chart { display: flex; align-items: flex-end; gap: 8px; height: 104px; padding-top: 8px; }
.week-bar-wrap { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: flex-end; gap: 6px; height: 100%; }
.week-bar {
    width: 100%; border-radius: 5px 5px 0 0;
    background: linear-gradient(180deg, #10b981, #059669);
    transition: opacity 0.2s;
}
.week-bar:hover { opacity: 0.8; }
.week-bar.empty { background: #F3F4F6; }
.week-day { font-size: 10px; color: #9CA3AF; font-weight: 500; }

/* ══ STREAK TRACKER ══ */
.streak-dots { display: flex; gap: 6px; flex-wrap: wrap; }
.streak-dot {
    width: 28px; height: 28px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 10px; font-weight: 600;
}
.streak-dot.done { background: #ECFDF5; color: #059669; border: 1.5px solid #A7F3D0; }
.streak-dot.today { background: #059669; color: white; }
.streak-dot.empty { background: #F9FAFB; color: #D1D5DB; border: 1.5px solid #E5E7EB; }

/* ══ PROGRESS BAR ══ */
.progress-wrap {
    background: #F3F4F6; border-radius: 999px; overflow: hidden; height: 8px; margin: 6px 0;
}
.progress-fill {
    height: 100%; border-radius: 999px;
    transition: width 0.6s ease;
}

/* ══ PILL BADGES ══ */
.pill {
    display: inline-flex; align-items: center; gap: 5px;
    font-size: 11.5px; font-weight: 600; padding: 4px 10px;
    border-radius: 20px; white-space: nowrap;
}
.pill-green  { background: #ECFDF5; color: #059669; border: 1px solid #A7F3D0; }
.pill-amber  { background: #FFFBEB; color: #D97706; border: 1px solid #FDE68A; }
.pill-red    { background: #FEF2F2; color: #DC2626; border: 1px solid #FECACA; }
.pill-blue   { background: #EFF6FF; color: #2563EB; border: 1px solid #BFDBFE; }
.pill-purple { background: #F5F3FF; color: #7C3AED; border: 1px solid #DDD6FE; }
.pill-gray   { background: #F9FAFB; color: #6B7280; border: 1px solid #E5E7EB; }

/* ══ FEEDBACK CARDS ══ */
.feedback-good {
    background: #F0FDF4; border: 1px solid #BBF7D0;
    border-left: 3px solid #22C55E;
    border-radius: 8px; padding: 10px 14px; margin-bottom: 6px;
    font-size: 13.5px; color: #166534;
}
.feedback-warn {
    background: #FFFBEB; border: 1px solid #FDE68A;
    border-left: 3px solid #F59E0B;
    border-radius: 8px; padding: 10px 14px; margin-bottom: 6px;
    font-size: 13.5px; color: #92400E;
}
.feedback-err {
    background: #FFF1F2; border: 1px solid #FECDD3;
    border-left: 3px solid #F43F5E;
    border-radius: 8px; padding: 10px 14px; margin-bottom: 6px;
    font-size: 13.5px; color: #9F1239;
}

/* ══ JOINT GAUGE ══ */
.joint-row {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 0; border-bottom: 1px solid #F3F4F6;
}
.joint-row:last-child { border-bottom: none; }
.joint-name { font-size: 12.5px; font-weight: 500; color: #374151; min-width: 160px; }
.joint-angle { font-size: 13px; font-weight: 700; min-width: 44px; text-align: right; }
.joint-range { font-size: 11px; color: #9CA3AF; min-width: 90px; text-align: right; }

/* ══ POSE CARDS ══ */
.pose-card {
    background: #FFFFFF; border: 1px solid #E8EAED; border-radius: 14px;
    overflow: hidden; transition: all 0.2s ease; cursor: pointer;
}
.pose-card:hover {
    box-shadow: 0 8px 24px rgba(0,0,0,0.09); transform: translateY(-2px);
    border-color: #A7F3D0;
}
.pose-card-img {
    width: 100%; height: 140px;
    display: flex; align-items: center; justify-content: center;
    font-size: 60px; background: #F7F8FA;
    border-bottom: 1px solid #E8EAED;
}
.pose-card-body { padding: 14px 16px; }
.pose-card-name { font-size: 14px; font-weight: 700; color: #111827; margin: 0; }
.pose-card-sanskrit { font-size: 11.5px; color: #9CA3AF; margin: 2px 0 8px; }
.pose-card-desc { font-size: 12px; color: #6B7280; line-height: 1.5; }

/* ══ SESSION CONTROLS ══ */
.session-control-bar {
    display: flex; align-items: center; gap: 10px;
    padding: 14px 18px; background: #FFFFFF;
    border: 1px solid #E8EAED; border-radius: 12px; margin-bottom: 14px;
}

/* ══ SCORE RING ══ */
.score-ring-wrap { text-align: center; padding: 12px; }
.score-ring-value { font-size: 36px; font-weight: 800; letter-spacing: -1px; }
.score-ring-label { font-size: 11px; font-weight: 600; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.06em; }

/* ══ ANALYTICS CHART BARS ══ */
.pose-breakdown-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px 24px;
}
.chart-bar-h {
    display: flex; align-items: center; gap: 10px; margin: 4px 0;
}
.chart-bar-h-label {
    font-size: 12.5px; color: #374151; font-weight: 500;
    width: 132px; min-width: 132px; text-align: right;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.chart-bar-h-track { flex: 1; height: 10px; background: #F3F4F6; border-radius: 5px; overflow: hidden; }
.chart-bar-h-fill  { height: 100%; border-radius: 5px; background: linear-gradient(90deg, #10b981, #059669); }
.chart-bar-h-val   { font-size: 12.5px; font-weight: 700; color: #111827; min-width: 38px; text-align: right; }

/* ══ SECTION DIVIDER & SPACERS ══ */
.section-divider {
    border: none; border-top: 1px solid #E8EAED; margin: 20px 0;
}
.section-title {
    font-size: 14px; font-weight: 700; color: #111827; margin: 18px 0 10px;
}
.spacer-md { height: 16px; }

/* ══ EMPTY STATE ══ */
.empty-state {
    text-align: center; padding: 48px 24px; color: #9CA3AF;
}
.empty-state-icon { font-size: 48px; margin-bottom: 12px; }
.empty-state-title { font-size: 16px; font-weight: 600; color: #374151; margin-bottom: 6px; }
.empty-state-desc  { font-size: 13.5px; }

/* ══ OVERRIDE STREAMLIT ══ */
section[data-testid="stSidebar"] .stButton {
    margin-bottom: -8px !important;
}
section[data-testid="stSidebar"] .stButton > button {
    padding: 0.38rem 0.75rem !important;
    min-height: 36px !important;
}
section[data-testid="stSidebar"] .stCheckbox label p,
section[data-testid="stSidebar"] .stSlider label p,
section[data-testid="stSidebar"] .stSelectbox label p {
    color: #374151 !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: #ECFDF5 !important;
    color: #059669 !important;
    border: 1px solid #A7F3D0 !important;
    font-weight: 600 !important;
    justify-content: flex-start !important;
    text-align: left !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background: transparent !important;
    color: #374151 !important;
    border: 1px solid transparent !important;
    font-weight: 500 !important;
    justify-content: flex-start !important;
    text-align: left !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background: #F3F4F6 !important;
    color: #111827 !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid #E8EAED !important;
    border-radius: 14px !important;
    padding: 18px 20px !important;
}
.stSelectbox > label, .stRadio > label, .stCheckbox > label,
.stSlider > label, .stTextInput > label, .stNumberInput > label {
    font-size: 12px !important; font-weight: 600 !important;
    color: #374151 !important; text-transform: uppercase;
    letter-spacing: 0.05em !important;
}
.stButton > button {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important; border-radius: 8px !important;
    font-size: 13.5px !important;
}
div[data-testid="stTabs"] [role="tab"] {
    font-size: 13.5px !important; font-weight: 500 !important;
}
div[data-testid="stExpander"] summary {
    font-size: 14px !important; font-weight: 600 !important; color: #111827 !important;
}
.stDataFrame { border-radius: 10px !important; border: 1px solid #E8EAED !important; }
.stAlert { border-radius: 10px !important; }
div[data-testid="stCameraInput"] { border-radius: 12px !important; overflow: hidden; }

@media (max-width: 768px) {
    .main .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    .pose-breakdown-grid {
        grid-template-columns: 1fr;
    }
    .chart-bar-h-label {
        width: 105px; min-width: 105px;
    }
    .joint-name { min-width: 120px; }
}
</style>
"""
st.markdown(PREMIUM_CSS, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
defaults = {
    "session_history": [],
    "best_hold_time": 0.0,
    "total_sessions": 12,          # demo seeded data
    "total_practice_min": 183,
    "current_streak": 5,
    "last_spoken_text": "",
    "last_spoken_time": 0.0,
    "active_page": "Dashboard",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Seeded baseline data (blended with live session_history when available) ───
WEEK_SCORES  = [78, 82, 0, 90, 85, 88, 0]   # 0 = rest day
WEEK_DAYS    = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DIFFICULTY_COLORS = {
    "Beginner": "pill-green",
    "Beginner - Intermediate": "pill-blue",
    "Intermediate": "pill-amber",
    "Beginner (Restorative)": "pill-purple",
}
BASELINE_ACTIVITY = [
    {"pose": "Warrior II",   "time": "Today, 10:12 AM", "score": 88, "dur": "5 min"},
    {"pose": "Downward Dog", "time": "Today, 10:05 AM", "score": 93, "dur": "3 min"},
    {"pose": "Tadasana",     "time": "Yesterday, 7:45 AM", "score": 76, "dur": "2 min"},
    {"pose": "Chair Pose",   "time": "Yesterday, 7:40 AM", "score": 81, "dur": "4 min"},
    {"pose": "Tree Pose",    "time": "2 days ago, 8:00 AM", "score": 69, "dur": "3 min"},
]

SVG_ICONS = {
    "logo": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="5" r="2.2"/><path d="M12 9v6m0 0-4 5m4-5 4 5M7 12l5-2 5 2"/></svg>',
    "sessions": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#3B82F6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/></svg>',
    "accuracy": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#059669" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5" fill="#059669"/></svg>',
    "duration": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#7C3AED" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
    "streak": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#D97706" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2 4 14h7l-1 8 9-12h-7l1-8z"/></svg>',
    "camera": '<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#9CA3AF" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>',
    "upload": '<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#9CA3AF" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>',
    "chart": '<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#9CA3AF" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "search": '<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#9CA3AF" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
    "alert": '<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#9CA3AF" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>',
}


# ══════════════════════════════════════════════════════════════════════════════
# CACHED SINGLETONS
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def get_detector(complexity: str):
    return PoseDetector(model_complexity=complexity)

@st.cache_resource
def get_classifier():
    return YogaPoseClassifier()

@st.cache_resource
def get_corrector():
    return PostureCorrector()


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def score_color_class(score: float) -> str:
    if score >= 80: return "#059669"
    if score >= 60: return "#D97706"
    return "#DC2626"

def score_pill_class(score: float) -> str:
    if score >= 80: return "pill-green"
    if score >= 60: return "pill-amber"
    return "pill-red"

def trigger_voice(text: str, cooldown: float = 4.0):
    now = time.time()
    if text and (now - st.session_state.last_spoken_time > cooldown) and text != st.session_state.last_spoken_text:
        st.session_state.last_spoken_text = text
        st.session_state.last_spoken_time = now
        clean = json.dumps(text.replace("✓","").replace("⚠️","").replace("❌","").strip())
        st.markdown(f"""<script>
        if ('speechSynthesis' in window) {{
            window.speechSynthesis.cancel();
            window.speechSynthesis.speak(new SpeechSynthesisUtterance({clean}));
        }}</script>""", unsafe_allow_html=True)

def _h(html: str): st.markdown(html, unsafe_allow_html=True)

def render_progress(value: float, color: str = "#059669", height: int = 8):
    _h(f"""<div class="progress-wrap">
      <div class="progress-fill" style="width:{min(value,100):.1f}%;background:{color};height:{height}px;"></div>
    </div>""")


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        # Brand
        _h(f"""<div class="sidebar-brand">
            <div class="sidebar-brand-icon">{SVG_ICONS["logo"]}</div>
            <div>
                <div class="sidebar-brand-text">YogaVision AI</div>
                <div class="sidebar-brand-sub">Posture Intelligence</div>
            </div>
        </div>""")

        pages = [
            "Dashboard",
            "Live Detection",
            "Pose Studio",
            "Upload & Analyze",
            "Analytics",
            "Pose Library",
        ]

        _h('<p class="nav-section-label">Navigation</p>')
        for name in pages:
            is_active = st.session_state.active_page == name
            if st.button(
                name,
                key=f"nav_{name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_page = name
                st.rerun()

        _h('<hr class="section-divider">')
        _h('<p class="nav-section-label">Settings</p>')

        pose_sel = st.selectbox(
            "Guided Pose (optional)",
            ["Auto-Detect"] + list(YOGA_POSES.keys()),
            index=0,
        )
        target_pose = None if pose_sel == "Auto-Detect" else pose_sel

        model_complexity = st.selectbox(
            "Model Complexity", ["full", "lite"], index=0,
            help="'full' = higher accuracy, 'lite' = faster FPS"
        )
        draw_angles    = st.checkbox("Joint Angle Badges",      value=True)
        show_hud       = st.checkbox("In-Video HUD Overlay",    value=True)
        use_smoothing  = st.checkbox("Landmark Smoothing (EMA)",value=True)
        enable_voice   = st.checkbox("Voice Coach",             value=False)
        threshold      = st.slider("Good Posture Threshold (%)", 60, 95, 75, 5)

        _h('<hr class="section-divider">')
        # User chip
        _h(f"""<div style="display:flex;align-items:center;gap:10px;padding:10px 20px 20px;">
            <div style="width:34px;height:34px;border-radius:50%;background:linear-gradient(135deg,#059669,#10b981);
                display:flex;align-items:center;justify-content:center;font-size:14px;color:white;font-weight:700;">R</div>
            <div>
                <div style="font-size:13px;font-weight:600;color:#111827;">Rishabh Raj</div>
                <div style="font-size:11px;color:#9CA3AF;">{st.session_state.current_streak}-day active streak</div>
            </div>
        </div>""")

    return model_complexity, draw_angles, show_hud, use_smoothing, enable_voice, threshold, target_pose


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
def page_dashboard():
    _h("""<div class="page-header">
        <div class="page-header-eyebrow">Practice Overview</div>
        <h1 class="page-header-title">Your Yoga Dashboard</h1>
        <p class="page-header-subtitle">Weekly posture accuracy, session history, and alignment breakdown.</p>
    </div>""")

    live_hist = st.session_state.session_history
    total_sessions = st.session_state.total_sessions + len(live_hist)
    avg_acc = (
        f"{np.mean([h['score'] for h in live_hist]):.0f}%"
        if live_hist else "84%"
    )

    # ── KPI row ───────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    kpis = [
        (c1, "Total Sessions", str(total_sessions),                        "2 this week",   "up",      "#3B82F6", "#EFF6FF", SVG_ICONS["sessions"]),
        (c2, "Avg Accuracy",   avg_acc,                                    "3% vs last wk", "up",      "#059669", "#ECFDF5", SVG_ICONS["accuracy"]),
        (c3, "Practice Time",  f"{st.session_state.total_practice_min}m",  "18 min",        "up",      "#7C3AED", "#F5F3FF", SVG_ICONS["duration"]),
        (c4, "Current Streak", f"{st.session_state.current_streak}d",      "Personal best", "neutral", "#D97706", "#FFFBEB", SVG_ICONS["streak"]),
    ]
    for col, label, val, delta, dir_, accent, bg, icon_svg in kpis:
        with col:
            delta_cls = f"delta-{dir_}"
            arrow = "↑" if dir_ == "up" else ("↓" if dir_ == "down" else "·")
            _h(f"""<div class="stat-card">
                <div class="stat-card-accent" style="background:{accent};"></div>
                <div class="stat-card-label">{label}</div>
                <div class="stat-card-value">{val}</div>
                <div class="stat-card-delta {delta_cls}">{arrow} {delta}</div>
                <div class="stat-card-icon" style="background:{bg};">{icon_svg}</div>
            </div>""")

    _h('<div class="spacer-md"></div>')

    # ── Row 2: activity + weekly chart ───────────────────────────────────────
    left, right = st.columns([3, 2], gap="medium")

    with left:
        recent_items = (
            [
                {
                    "pose": h["pose"],
                    "time": f"Today, {h['timestamp']}",
                    "score": int(round(h["score"])),
                    "dur": f"{h['duration_s']:.0f}s" if h.get("duration_s", 0) > 0 else "Snapshot",
                }
                for h in reversed(live_hist[-5:])
            ]
            if live_hist else BASELINE_ACTIVITY
        )
        activity_rows = ""
        for item in recent_items:
            sc = item["score"]
            dot_col = "#10b981" if sc >= 80 else ("#F59E0B" if sc >= 60 else "#EF4444")
            score_col = score_color_class(sc)
            activity_rows += f"""<div class="activity-item">
                <div class="activity-dot" style="background:{dot_col};"></div>
                <div>
                    <div class="activity-title">{item['pose']}</div>
                    <div class="activity-meta">{item['time']} · {item['dur']}</div>
                </div>
                <div class="activity-score" style="color:{score_col};">{sc}%</div>
            </div>"""
        _h(f"""<div class="content-card">
            <div class="content-card-header">
                <span class="content-card-title">Recent Activity</span>
                <span class="content-card-badge">Last {len(recent_items)} sessions</span>
            </div>
            {activity_rows}
        </div>""")

    with right:
        max_s = max(s for s in WEEK_SCORES if s > 0) if any(WEEK_SCORES) else 100
        bars_html = '<div class="week-chart">'
        for day, score in zip(WEEK_DAYS, WEEK_SCORES):
            if score > 0:
                h = int((score / max_s) * 76)
                bars_html += f'<div class="week-bar-wrap"><div class="week-bar" style="height:{h}px;" title="{score}%"></div><div class="week-day">{day}</div></div>'
            else:
                bars_html += f'<div class="week-bar-wrap"><div class="week-bar empty" style="height:12px;"></div><div class="week-day">{day}</div></div>'
        bars_html += "</div>"

        today_idx = datetime.now().weekday()
        dots_html = ""
        for i, day in enumerate(WEEK_DAYS):
            if i < today_idx:
                cls = "done" if WEEK_SCORES[i] > 0 else "empty"
                inner = "✓" if cls == "done" else "·"
            elif i == today_idx:
                cls, inner = "today", "●"
            else:
                cls, inner = "empty", day[0]
            dots_html += f'<div class="streak-dot {cls}">{inner}</div>'

        _h(f"""<div class="content-card">
            <div class="content-card-header">
                <span class="content-card-title">Weekly Activity</span>
                <span class="content-card-badge">Accuracy %</span>
            </div>
            {bars_html}
            <div style="margin-top:20px;">
                <div class="content-card-title" style="margin-bottom:10px;">This Week's Streak</div>
                <div class="streak-dots">{dots_html}</div>
            </div>
        </div>""")

    # ── Row 3: Pose accuracy breakdown ───────────────────────────────────────
    _h('<div class="spacer-md"></div>')
    pose_scores_demo = {
        "Downward Dog": 91, "Cobra Pose": 88, "Warrior II": 85,
        "Tadasana": 83, "Chair Pose": 79, "Tree Pose": 74,
        "Warrior I": 71, "Triangle Pose": 68, "Plank Pose": 65, "Child's Pose": 62,
    }
    breakdown_items = ""
    for pose, sc in pose_scores_demo.items():
        color = score_color_class(sc)
        breakdown_items += f"""<div class="chart-bar-h">
            <div class="chart-bar-h-label">{pose}</div>
            <div class="chart-bar-h-track">
                <div class="chart-bar-h-fill" style="width:{sc}%;background:{color};"></div>
            </div>
            <div class="chart-bar-h-val" style="color:{color};">{sc}%</div>
        </div>"""
    _h(f"""<div class="content-card">
        <div class="content-card-header">
            <span class="content-card-title">Pose Accuracy Breakdown</span>
            <span class="content-card-badge">All-time average</span>
        </div>
        <div class="pose-breakdown-grid">{breakdown_items}</div>
    </div>""")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LIVE DETECTION
# ══════════════════════════════════════════════════════════════════════════════
def page_live_detection(detector, classifier, corrector, landmark_filter,
                         draw_angles, show_hud, enable_voice, threshold,
                         target_pose_name):
    _h("""<div class="page-header">
        <div class="page-header-eyebrow">Real-Time AI Analysis</div>
        <h1 class="page-header-title">Live Posture Detection</h1>
        <p class="page-header-subtitle">Position yourself in front of the camera — YogaVision will analyze your form in real time.</p>
    </div>""")

    tab_snap, tab_live = st.tabs(["Snapshot Check", "Continuous Stream"])

    # ─────────────────── TAB 1: Snapshot ────────────────────────────────────
    with tab_snap:
        col_cam, col_panel = st.columns([3, 2], gap="large")

        with col_cam:
            _h('<div class="content-card-title" style="margin-bottom:10px;">Camera Feed</div>')
            camera_img = st.camera_input("Camera Input", label_visibility="collapsed")
            annotated_slot = st.empty()

        with col_panel:
            if camera_img:
                pil_img = Image.open(camera_img)
                frame   = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

                with st.spinner("Analyzing your posture…"):
                    lms = detector.detect(frame)

                if lms:
                    det_pose, conf, scores = classifier.classify(lms)
                    active_pose = target_pose_name or det_pose
                    eval_res    = corrector.evaluate_posture(active_pose, lms)

                    ann = Visualizer.draw_skeleton(frame, lms, eval_res, draw_angles)
                    if show_hud:
                        ann = Visualizer.draw_hud(ann, f"{det_pose}", eval_res)

                    annotated_slot.image(
                        cv2.cvtColor(ann, cv2.COLOR_BGR2RGB),
                        use_container_width=True,
                        caption="Annotated Frame",
                    )

                    # Score ring
                    sc = eval_res.overall_score
                    color = score_color_class(sc)
                    _h(f"""<div class="content-card" style="text-align:center;padding:20px;">
                        <div style="font-size:11px;font-weight:600;color:#9CA3AF;text-transform:uppercase;letter-spacing:.06em;margin-bottom:6px;">Posture Score</div>
                        <div style="font-size:52px;font-weight:800;color:{color};letter-spacing:-2px;line-height:1;">{sc:.0f}<span style="font-size:22px;">%</span></div>
                        <div style="font-size:14px;font-weight:600;color:{color};margin-top:4px;">{eval_res.overall_status}</div>
                    </div>""")

                    # Detected pose + confidence bar in one HTML block
                    conf_pct = min(conf * 100, 100.0)
                    _h(f"""<div class="content-card">
                        <div class="stat-card-label">Detected Pose</div>
                        <div style="font-size:22px;font-weight:700;color:#111827;margin:4px 0;">{det_pose}</div>
                        <div style="font-size:12px;color:#9CA3AF;">Confidence: {conf_pct:.1f}%</div>
                        <div class="progress-wrap">
                            <div class="progress-fill" style="width:{conf_pct:.1f}%;background:#059669;height:8px;"></div>
                        </div>
                    </div>""")

                    # Corrections
                    _h('<div class="section-title">Correction Guidance</div>')
                    _render_feedback(eval_res)

                    # Angles
                    _h('<div class="section-title">Joint Angles</div>')
                    _render_angles(eval_res)

                    # Log session
                    st.session_state.session_history.append({
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "pose": active_pose, "score": sc,
                        "status": eval_res.overall_status, "duration_s": 0.0,
                    })
                    if enable_voice and eval_res.feedback_summary:
                        trigger_voice(eval_res.feedback_summary[0])
                else:
                    _h(f"""<div class="empty-state">
                        <div class="empty-state-icon">{SVG_ICONS["alert"]}</div>
                        <div class="empty-state-title">No Pose Detected</div>
                        <div class="empty-state-desc">Make sure your full body is visible and the room is well lit.</div>
                    </div>""")
            else:
                _h(f"""<div class="empty-state" style="padding-top:60px;">
                    <div class="empty-state-icon">{SVG_ICONS["camera"]}</div>
                    <div class="empty-state-title">Take a Photo to Begin</div>
                    <div class="empty-state-desc">Click <strong>Take Photo</strong> to capture your yoga pose.</div>
                </div>""")

    # ─────────────────── TAB 2: Continuous Stream ───────────────────────────
    with tab_live:
        _h("""<div class="content-card" style="padding:14px 18px;margin-bottom:14px;">
            <div style="font-size:13px;font-weight:600;color:#374151;">
                Continuous webcam stream with real-time pose hold tracking.
                Set your target hold duration, enable the stream, and begin your practice.
            </div>
        </div>""")

        ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 2])
        with ctrl1:
            run_live = st.checkbox("Start Live Stream", value=False)
        with ctrl2:
            hold_goal = st.number_input("Target Hold (s)", 5, 120, 15, 5)
        with ctrl3:
            pass  # reserved for future rep counter

        frame_slot   = st.empty()
        metrics_slot = st.empty()
        guide_slot   = st.empty()

        if run_live:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Cannot access webcam. Check camera permissions in System Settings > Privacy & Security > Camera.")
            else:
                prev_t = time.time()
                hold_start, hold_s = None, 0.0

                while run_live:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    curr_t = time.time()
                    fps    = 1.0 / max(curr_t - prev_t, 1e-4)
                    prev_t = curr_t

                    lms     = detector.detect(frame)
                    eval_res = None
                    det_pose = "Scanning…"
                    conf     = 0.0

                    if lms:
                        if landmark_filter:
                            lms = landmark_filter.filter(lms)
                        det_pose, conf, _ = classifier.classify(lms)
                        active_pose = target_pose_name or det_pose
                        eval_res    = corrector.evaluate_posture(active_pose, lms)
                        frame       = Visualizer.draw_skeleton(frame, lms, eval_res, draw_angles)

                        if eval_res.overall_score >= threshold:
                            if hold_start is None: hold_start = curr_t
                            hold_s = curr_t - hold_start
                            st.session_state.best_hold_time = max(st.session_state.best_hold_time, hold_s)
                            if enable_voice and int(hold_s) == hold_goal:
                                trigger_voice(f"Excellent! {hold_goal} second hold complete.")
                        else:
                            hold_start = None; hold_s = 0.0
                            if enable_voice and eval_res.feedback_summary:
                                trigger_voice(eval_res.feedback_summary[0])

                    if show_hud:
                        frame = Visualizer.draw_hud(frame, det_pose, eval_res, fps=fps)

                    frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)

                    if eval_res:
                        sc     = eval_res.overall_score
                        color  = score_color_class(sc)
                        pct_hold = min(100, (hold_s / hold_goal) * 100) if hold_goal else 0
                        with metrics_slot.container():
                            ma, mb, mc, md = st.columns(4)
                            for col, lbl, val, clr in [
                                (ma, "Active Pose",   det_pose,                       "#111827"),
                                (mb, "Posture Score", f"{sc:.0f}%",                   color),
                                (mc, "Hold",          f"{hold_s:.1f}s / {hold_goal}s", "#7C3AED"),
                                (md, "FPS",           f"{fps:.0f}",                   "#6B7280"),
                            ]:
                                with col:
                                    _h(f"""<div class="stat-card" style="padding:12px 14px;">
                                        <div class="stat-card-label">{lbl}</div>
                                        <div style="font-size:17px;font-weight:800;color:{clr};margin-top:4px;">{val}</div>
                                    </div>""")

                        with guide_slot.container():
                            if eval_res.feedback_summary:
                                top = eval_res.feedback_summary[0]
                                _h(f'<div class="feedback-warn"><strong>Coach:</strong> {top}</div>')
                cap.release()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: POSE STUDIO (10-pose sandbox)
# ══════════════════════════════════════════════════════════════════════════════
GEN_MAP = {
    "Tadasana":     SamplePoseGenerator.generate_tadasana,
    "Tree Pose":    SamplePoseGenerator.generate_tree_pose,
    "Warrior II":   SamplePoseGenerator.generate_warrior_ii,
    "Warrior I":    SamplePoseGenerator.generate_warrior_i,
    "Triangle Pose":SamplePoseGenerator.generate_triangle_pose,
    "Downward Dog": SamplePoseGenerator.generate_downward_dog,
    "Cobra Pose":   SamplePoseGenerator.generate_cobra_pose,
    "Chair Pose":   SamplePoseGenerator.generate_chair_pose,
    "Plank Pose":   SamplePoseGenerator.generate_plank_pose,
    "Child's Pose": SamplePoseGenerator.generate_childs_pose,
}

def page_pose_studio(classifier, corrector, draw_angles, show_hud, target_pose_name):
    _h("""<div class="page-header">
        <div class="page-header-eyebrow">Biomechanical Sandbox</div>
        <h1 class="page-header-title">Pose Studio</h1>
        <p class="page-header-subtitle">Inspect any of the 10 supported asanas in both correct form and common deviation modes.</p>
    </div>""")

    r1, r2 = st.columns([2, 1])
    with r1:
        demo_pose = st.selectbox("Select Asana", list(YOGA_POSES.keys()), index=0)
    with r2:
        pose_condition = st.radio("Condition", ["Optimal Alignment", "Common Deviations"], horizontal=True)

    is_correct = "Optimal" in pose_condition
    lms         = GEN_MAP[demo_pose](correct=is_correct)
    det_pose, conf, scores = classifier.classify(lms)
    active_pose = target_pose_name or det_pose
    eval_res    = corrector.evaluate_posture(active_pose, lms)

    canvas = SamplePoseGenerator.render_pose_frame(lms, width=800, height=560)
    canvas = Visualizer.draw_skeleton(canvas, lms, eval_res, draw_angles)
    if show_hud:
        canvas = Visualizer.draw_hud(canvas, f"{det_pose} ({int(conf*100)}%)", eval_res, fps=60.0)

    col_img, col_info = st.columns([3, 2], gap="large")
    with col_img:
        st.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), use_container_width=True,
                 caption=f"{demo_pose} — {pose_condition}")

    with col_info:
        sc    = eval_res.overall_score
        color = score_color_class(sc)

        _h(f"""<div class="content-card" style="text-align:center;padding:22px;">
            <div style="font-size:11px;font-weight:600;color:#9CA3AF;text-transform:uppercase;letter-spacing:.06em;">Score</div>
            <div style="font-size:56px;font-weight:800;color:{color};letter-spacing:-2px;line-height:1.1;">{sc:.0f}<span style="font-size:22px;">%</span></div>
            <div style="font-size:14px;font-weight:600;color:{color};">{eval_res.overall_status}</div>
        </div>""")

        conf_pct = min(conf * 100, 100.0)
        _h(f"""<div class="content-card">
            <div class="stat-card-label">Detected As</div>
            <div style="font-size:18px;font-weight:700;color:#111827;margin:4px 0;">{det_pose}</div>
            <div style="font-size:12px;color:#9CA3AF;">Confidence: {conf_pct:.1f}%</div>
            <div class="progress-wrap">
                <div class="progress-fill" style="width:{conf_pct:.1f}%;background:#059669;height:8px;"></div>
            </div>
        </div>""")

        _h('<div class="section-title">Joint Angles</div>')
        _render_angles(eval_res)

    _h('<div class="spacer-md"></div>')
    _h('<div class="section-title">Correction Guidance</div>')
    _render_feedback(eval_res)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: UPLOAD & ANALYZE
# ══════════════════════════════════════════════════════════════════════════════
def page_upload(detector, classifier, corrector, landmark_filter,
                draw_angles, show_hud, target_pose_name):
    _h("""<div class="page-header">
        <div class="page-header-eyebrow">Media Analysis</div>
        <h1 class="page-header-title">Upload & Analyze</h1>
        <p class="page-header-subtitle">Upload a photo or video clip for frame-by-frame biomechanical analysis.</p>
    </div>""")

    uploaded = st.file_uploader(
        "Drop your image (JPG/PNG) or video (MP4/MOV/AVI) here",
        type=["jpg","jpeg","png","mp4","mov","avi"]
    )

    if not uploaded:
        _h(f"""<div class="empty-state">
            <div class="empty-state-icon">{SVG_ICONS["upload"]}</div>
            <div class="empty-state-title">No File Selected</div>
            <div class="empty-state-desc">Upload a photo or short video of your yoga practice to get a detailed analysis.</div>
        </div>""")
        return

    ext = uploaded.name.split(".")[-1].lower()

    if ext in ["jpg","jpeg","png"]:
        pil_img = Image.open(uploaded)
        frame   = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        with st.spinner("Processing image…"):
            lms = detector.detect(frame)

        if lms:
            det_pose, conf, _ = classifier.classify(lms)
            active_pose = target_pose_name or det_pose
            eval_res    = corrector.evaluate_posture(active_pose, lms)
            ann = Visualizer.draw_skeleton(frame, lms, eval_res, draw_angles)
            if show_hud: ann = Visualizer.draw_hud(ann, det_pose, eval_res)

            c1, c2 = st.columns([3,2], gap="large")
            with c1:
                st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_container_width=True,
                         caption=f"Analyzed: {uploaded.name}")
            with c2:
                sc    = eval_res.overall_score
                color = score_color_class(sc)
                _h(f"""<div class="content-card" style="text-align:center;">
                    <div class="stat-card-label">Score</div>
                    <div style="font-size:48px;font-weight:800;color:{color};letter-spacing:-2px;">{sc:.0f}%</div>
                    <div style="font-size:13px;font-weight:600;color:{color};">{eval_res.overall_status}</div>
                </div>""")
                _h(f"""<div class="content-card">
                    <div class="stat-card-label">Detected Pose</div>
                    <div style="font-size:18px;font-weight:700;color:#111827;margin:4px 0;">{det_pose}</div>
                </div>""")
                _h('<div class="section-title">Joint Angles</div>')
                _render_angles(eval_res)
            _h('<div class="section-title">Correction Guidance</div>')
            _render_feedback(eval_res)
        else:
            st.warning("No human pose detected. Try a clearer full-body image in good lighting.")
    else:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}")
        tfile.write(uploaded.read())
        tfile.close()
        uploaded.seek(0)
        st.video(uploaded)

        if st.button("Start Kinematic Analysis", type="primary"):
            cap = cv2.VideoCapture(tfile.name)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_slot = st.empty()
            prog       = st.progress(0.0)
            status_txt = st.empty()
            scores_hist, poses_seen = [], {}

            fi = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                fi += 1
                if fi % 2: continue

                lms = detector.detect(frame)
                if lms:
                    if landmark_filter: lms = landmark_filter.filter(lms)
                    det_pose, conf, _ = classifier.classify(lms)
                    active_pose = target_pose_name or det_pose
                    eval_res    = corrector.evaluate_posture(active_pose, lms)
                    scores_hist.append(eval_res.overall_score)
                    poses_seen[active_pose] = poses_seen.get(active_pose,0)+1
                    frame = Visualizer.draw_skeleton(frame, lms, eval_res, draw_angles)
                    if show_hud: frame = Visualizer.draw_hud(frame, det_pose, eval_res)

                frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                prog.progress(min(1.0, fi/max(total,1)))
                status_txt.text(f"Frame {fi}/{total}")

            cap.release()

            if scores_hist:
                avg, hi, lo = np.mean(scores_hist), np.max(scores_hist), np.min(scores_hist)
                s1,s2,s3 = st.columns(3)
                for col, lbl, val, color in [
                    (s1,"Average Score", f"{avg:.1f}%", score_color_class(avg)),
                    (s2,"Peak Score",    f"{hi:.0f}%",  "#059669"),
                    (s3,"Lowest Score",  f"{lo:.0f}%",  score_color_class(lo)),
                ]:
                    with col:
                        _h(f"""<div class="stat-card" style="text-align:center;">
                            <div class="stat-card-label">{lbl}</div>
                            <div style="font-size:28px;font-weight:800;color:{color};margin-top:6px;">{val}</div>
                        </div>""")
                st.line_chart(scores_hist)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
def page_analytics():
    _h("""<div class="page-header">
        <div class="page-header-eyebrow">Progress Tracking</div>
        <h1 class="page-header-title">Analytics & Insights</h1>
        <p class="page-header-subtitle">Deep dive into your practice trends, posture accuracy, and improvement over time.</p>
    </div>""")

    # ── Summary cards ─────────────────────────────────────────────────────
    total_evals = len(st.session_state.session_history)
    avg_score   = np.mean([h["score"] for h in st.session_state.session_history]) if total_evals else 0.0
    best_hold   = st.session_state.best_hold_time

    c1,c2,c3 = st.columns(3)
    for col, lbl, val, icon_svg, bg, color in [
        (c1, "Session Poses Logged", str(total_evals),    SVG_ICONS["sessions"], "#EFF6FF", "#3B82F6"),
        (c2, "Session Avg Score",    f"{avg_score:.1f}%", SVG_ICONS["accuracy"], "#ECFDF5", score_color_class(avg_score)),
        (c3, "Best Hold Time",       f"{best_hold:.1f}s", SVG_ICONS["duration"], "#F5F3FF", "#7C3AED"),
    ]:
        with col:
            _h(f"""<div class="stat-card" style="text-align:center;">
                <div style="width:40px;height:40px;border-radius:10px;background:{bg};display:inline-flex;align-items:center;justify-content:center;margin-bottom:8px;">{icon_svg}</div>
                <div class="stat-card-label" style="padding-right:0;">{lbl}</div>
                <div style="font-size:28px;font-weight:800;color:{color};margin-top:4px;">{val}</div>
            </div>""")

    _h('<div class="spacer-md"></div>')

    # ── 7-day trend (seeded) ───────────────────────────────────────────────
    with st.container(border=True):
        _h("""<div class="content-card-header">
            <span class="content-card-title">7-Day Accuracy Trend</span>
            <span class="content-card-badge">Score %</span>
        </div>""")
        trend_data = {d: s for d, s in zip(WEEK_DAYS, WEEK_SCORES) if s > 0}
        if trend_data:
            st.line_chart(trend_data, height=180)
        else:
            _h('<div class="empty-state" style="padding:20px;"><div class="empty-state-desc">No data yet.</div></div>')

    _h('<div class="spacer-md"></div>')

    # ── Session history table ─────────────────────────────────────────────
    with st.container(border=True):
        hdr_l, hdr_r = st.columns([4, 1])
        with hdr_l:
            _h('<div class="content-card-title">Session History</div>')
        with hdr_r:
            if st.session_state.session_history:
                summary = (
                    f"=== YogaVision AI — Session Report ===\n"
                    f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                    f"Total Logged: {total_evals}  |  Avg Score: {avg_score:.1f}%  |  Best Hold: {best_hold:.1f}s\n\n"
                    + "\n".join(f"[{h['timestamp']}] {h['pose']} — {h['score']}% — {h['status']}"
                                for h in st.session_state.session_history)
                )
                st.download_button(
                    "Export Report", summary,
                    f"yogavision_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    "text/plain",
                    use_container_width=True,
                )

        if st.session_state.session_history:
            st.dataframe(st.session_state.session_history, use_container_width=True, hide_index=True)
        else:
            _h(f"""<div class="empty-state">
                <div class="empty-state-icon">{SVG_ICONS["chart"]}</div>
                <div class="empty-state-title">No Session Data Yet</div>
                <div class="empty-state-desc">Snap a photo or start the live stream to populate your analytics.</div>
            </div>""")

    # ── Pose-wise accuracy ─────────────────────────────────────────────────
    if st.session_state.session_history:
        _h('<div class="spacer-md"></div>')
        by_pose: Dict[str, List[float]] = {}
        for h in st.session_state.session_history:
            by_pose.setdefault(h["pose"], []).append(h["score"])
        bars_html = ""
        for pose, scs in sorted(by_pose.items(), key=lambda x: -np.mean(x[1])):
            avg_p = np.mean(scs)
            color = score_color_class(avg_p)
            bars_html += f"""<div class="chart-bar-h">
                <div class="chart-bar-h-label">{pose}</div>
                <div class="chart-bar-h-track">
                    <div class="chart-bar-h-fill" style="width:{avg_p}%;background:{color};"></div>
                </div>
                <div class="chart-bar-h-val" style="color:{color};">{avg_p:.0f}%</div>
            </div>"""
        _h(f"""<div class="content-card">
            <div class="content-card-title" style="margin-bottom:14px;">Pose-Wise Performance (This Session)</div>
            {bars_html}
        </div>""")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: POSE LIBRARY
# ══════════════════════════════════════════════════════════════════════════════
POSE_TARGETS = {
    "Tadasana":     "Full body alignment, posture",
    "Tree Pose":    "Balance, ankles, spine",
    "Warrior II":   "Legs, hips, shoulders",
    "Warrior I":    "Legs, hips, chest, spine",
    "Triangle Pose":"Hips, spine, hamstrings",
    "Downward Dog": "Hamstrings, shoulders, calves",
    "Cobra Pose":   "Spine, chest, shoulders",
    "Chair Pose":   "Thighs, glutes, core",
    "Plank Pose":   "Core, arms, shoulders",
    "Child's Pose": "Hips, back, ankles",
}

def page_pose_library():
    _h("""<div class="page-header">
        <div class="page-header-eyebrow">Reference Guide</div>
        <h1 class="page-header-title">Pose Library</h1>
        <p class="page-header-subtitle">Detailed biomechanical criteria, joint angle targets, and benefits for all 10 supported asanas.</p>
    </div>""")

    # Search + filter row
    sc1, sc2 = st.columns([3, 1])
    with sc1:
        search = st.text_input("Search Poses", placeholder="e.g. warrior, balance, beginner…")
    with sc2:
        diff_filter = st.selectbox("Difficulty", ["All", "Beginner", "Intermediate"])

    _h('<div class="spacer-md"></div>')

    # Filter
    filtered = {}
    for name, data in YOGA_POSES.items():
        if search and search.lower() not in name.lower() \
                  and search.lower() not in data["description"].lower() \
                  and search.lower() not in data["difficulty"].lower():
            continue
        if diff_filter != "All" and diff_filter.lower() not in data["difficulty"].lower():
            continue
        filtered[name] = data

    if not filtered:
        _h(f"""<div class="empty-state">
            <div class="empty-state-icon">{SVG_ICONS["search"]}</div>
            <div class="empty-state-title">No Poses Found</div>
            <div class="empty-state-desc">Try a different search term or clear the filter.</div>
        </div>""")
        return

    # Cards in 3-column grid
    items = list(filtered.items())
    rows  = [items[i:i+3] for i in range(0, len(items), 3)]
    for row in rows:
        cols = st.columns(3)
        for col, (name, data) in zip(cols, row):
            with col:
                diff    = data.get("difficulty","Beginner")
                p_cls   = DIFFICULTY_COLORS.get(diff, "pill-gray")
                targets = POSE_TARGETS.get(name, "Full body")
                eng_name = data['name'].split('(')[0].strip()
                sanskrit = data['name'].split('(')[-1].replace(')','').strip() if '(' in data['name'] else ''
                rule_cnt = len(data.get("rules", []))
                _h(f"""<div class="pose-card">
                    <div class="pose-card-body" style="padding:18px 18px 16px;">
                        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;">
                            <span class="pill {p_cls}">{diff}</span>
                            <span style="font-size:11px;font-weight:600;color:#9CA3AF;">{rule_cnt} joint rules</span>
                        </div>
                        <div class="pose-card-name" style="font-size:15.5px;margin-top:6px;">{eng_name}</div>
                        <div class="pose-card-sanskrit">{sanskrit}</div>
                        <div class="pose-card-desc" style="margin-bottom:10px;">{data['description'][:95]}…</div>
                        <div style="font-size:11.5px;color:#6B7280;font-weight:500;">Target: {targets}</div>
                    </div>
                </div>""")
                # Expandable details
                with st.expander("View angle rules"):
                    st.markdown(f"**Benefits:** {data['benefits']}")
                    rules_rows = [{"Joint": r.joint_name,
                                   "Range": f"{r.min_angle:.0f}°–{r.max_angle:.0f}°",
                                   "If too low": r.feedback_too_low,
                                   "If too high": r.feedback_too_high}
                                  for r in data["rules"]]
                    st.dataframe(rules_rows, use_container_width=True, hide_index=True)
        _h('<div class="spacer-md"></div>')


# ══════════════════════════════════════════════════════════════════════════════
# SHARED COMPONENT RENDERERS
# ══════════════════════════════════════════════════════════════════════════════
def _render_feedback(eval_res: Any):
    if not eval_res or not eval_res.feedback_summary:
        _h('<div class="feedback-good"><strong>Optimal:</strong> All joint angles are within target ranges.</div>')
        return
    for fb in eval_res.feedback_summary:
        clean_fb = fb.replace("✓", "").replace("⚠️", "").replace("❌", "").strip()
        if "✓" in fb or "Good" in fb or "Outstanding" in fb or "maintained" in fb.lower():
            _h(f'<div class="feedback-good"><strong>Optimal:</strong> {clean_fb}</div>')
        elif "slightly" in fb or "⚠️" in fb or "under-flexed" in fb or "ease" in fb.lower():
            _h(f'<div class="feedback-warn"><strong>Adjust:</strong> {clean_fb}</div>')
        else:
            _h(f'<div class="feedback-err"><strong>Correction:</strong> {clean_fb}</div>')


def _render_angles(eval_res: Any):
    if not eval_res or not eval_res.joint_evaluations:
        return
    rows_html = ""
    for j in eval_res.joint_evaluations:
        ok    = j.is_correct
        color = score_color_class(100 if ok else (50 if j.status == "NEEDS_IMPROVEMENT" else 0))
        indicator = "●" if ok else ("◑" if j.status == "NEEDS_IMPROVEMENT" else "○")
        rows_html += f"""<div class="joint-row">
            <div style="color:{color};font-size:13px;">{indicator}</div>
            <div class="joint-name">{j.joint_name}</div>
            <div class="joint-angle" style="color:{color};">{j.measured_angle:.0f}°</div>
            <div class="joint-range">{j.target_min:.0f}°–{j.target_max:.0f}°</div>
        </div>"""
    _h(f'<div class="content-card" style="padding:14px 18px;">{rows_html}</div>')


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRYPOINT
# ══════════════════════════════════════════════════════════════════════════════
def main():
    # Sidebar settings
    model_complexity, draw_angles, show_hud, use_smoothing, enable_voice, threshold, target_pose = render_sidebar()

    # Shared singletons
    detector        = get_detector(model_complexity)
    classifier      = get_classifier()
    corrector       = get_corrector()
    landmark_filter = TemporalLandmarkFilter(alpha=0.65) if use_smoothing else None

    # Route
    page = st.session_state.active_page
    if page == "Dashboard":
        page_dashboard()
    elif page == "Live Detection":
        page_live_detection(detector, classifier, corrector, landmark_filter,
                            draw_angles, show_hud, enable_voice, threshold, target_pose)
    elif page == "Pose Studio":
        page_pose_studio(classifier, corrector, draw_angles, show_hud, target_pose)
    elif page == "Upload & Analyze":
        page_upload(detector, classifier, corrector, landmark_filter,
                    draw_angles, show_hud, target_pose)
    elif page == "Analytics":
        page_analytics()
    elif page == "Pose Library":
        page_pose_library()


if __name__ == "__main__":
    main()
