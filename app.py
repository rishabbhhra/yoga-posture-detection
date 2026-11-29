"""
YogaVision AI — Premium Real-Time Yoga Posture Detection & Biomechanical Correction
Production-quality health-tech platform built on MediaPipe + Streamlit.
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

/* ── Global Reset (preserve Material Symbols for sidebar icons) ── */
html, body, [class*="css"], [class*="st-"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
span[data-testid="stIconMaterial"], [data-testid="stIconMaterial"],
.material-symbols-rounded, .material-icons {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, .stDeployButton,
[data-testid="stMainMenu"], [data-testid="stAppDeployButton"] {
    display: none !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.25rem !important;
    min-height: 2.25rem !important;
}
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] {
    visibility: visible !important; display: flex !important;
}

/* ── Tighten top spacing across Streamlit 1.66+ containers ── */
.main .block-container,
div[data-testid="stMainBlockContainer"],
section[data-testid="stMain"] .block-container {
    padding-top: 0.75rem !important;
    padding-bottom: 2rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1400px !important;
}
section[data-testid="stSidebar"] div[data-testid="stSidebarHeader"] {
    height: 2.25rem !important;
    min-height: 2.25rem !important;
    padding: 0.25rem 0.75rem !important;
}
section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
    padding-top: 0 !important;
}
</style>
"""

# ── Theme-aware CSS ───────────────────────────────────────────────────────────
LIGHT_THEME_CSS = """
<style>
/* ═════ LIGHT MODE ═════ */
.stApp { background-color: #F7F8FA !important; }
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] { color: #111827 !important; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E8EAED !important;
}
section[data-testid="stSidebar"] .block-container { padding: 0 !important; }

/* ── Main content padding ── */
.main .block-container {
    padding-top: 1.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1400px !important;
}

/* ══ SIDEBAR BRAND ══ */
.sidebar-brand {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 20px 14px;
    border-bottom: 1px solid #F0F1F3; margin-bottom: 4px;
}
.sidebar-brand-icon {
    width: 36px; height: 36px;
    background: linear-gradient(135deg, #059669, #10b981);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.sidebar-brand-text { font-size: 15px; font-weight: 700; color: #111827; letter-spacing: -0.3px; }
.sidebar-brand-sub  { font-size: 11px; color: #9CA3AF; font-weight: 400; margin-top: 1px; }

/* ══ SIDEBAR NAV ══ */
.nav-section-label {
    font-size: 10px; font-weight: 600; letter-spacing: 0.08em;
    color: #9CA3AF; text-transform: uppercase;
    padding: 10px 20px 4px; margin: 0;
}
section[data-testid="stSidebar"] .stButton { margin-bottom: -6px !important; }
section[data-testid="stSidebar"] .stButton > button {
    padding: 0.4rem 0.75rem !important; min-height: 38px !important;
    justify-content: flex-start !important; text-align: left !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: #ECFDF5 !important; color: #059669 !important;
    border: 1px solid #A7F3D0 !important; font-weight: 600 !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background: transparent !important; color: #374151 !important;
    border: 1px solid transparent !important; font-weight: 500 !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background: #F3F4F6 !important; color: #111827 !important;
}
section[data-testid="stSidebar"] .stCheckbox label p,
section[data-testid="stSidebar"] .stSlider label p,
section[data-testid="stSidebar"] .stSelectbox label p,
section[data-testid="stSidebar"] .stNumberInput label p,
section[data-testid="stSidebar"] .stToggle label p {
    color: #374151 !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    line-height: 1.35 !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
}

/* ══ THEME TOGGLE ══ */
.theme-toggle-wrap {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 20px 8px; margin: 0;
}
.theme-toggle-label {
    font-size: 11px; font-weight: 600; color: #9CA3AF;
    text-transform: uppercase; letter-spacing: 0.06em;
}

/* ══ FEATURE PILL BADGES ══ */
.feature-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; margin-bottom: 2px; }
.feature-pill,
.feature-pill-blue,
.feature-pill-purple,
.feature-pill-amber,
.feature-pill-gray {
    display: inline-flex; align-items: center; gap: 5px;
    font-size: 11px; font-weight: 600; padding: 4px 10px;
    border-radius: 20px; white-space: nowrap; letter-spacing: 0.01em;
    background: #F3F4F6; color: #4B5563; border: 1px solid #E5E7EB;
}

/* ══ PAGE HEADER ══ */
.page-header { margin-bottom: 20px; }
.page-header-eyebrow {
    font-size: 11px; font-weight: 600; color: #059669;
    text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 4px;
}
.page-header-title {
    font-size: 26px; font-weight: 800; color: #111827 !important;
    letter-spacing: -0.5px; line-height: 1.2; margin: 0;
}
.page-header-subtitle { font-size: 14px; color: #6B7280; margin-top: 4px; font-weight: 400; }

/* ══ STAT CARDS ══ */
.stat-card {
    background: #FFFFFF; border: 1px solid #E8EAED; border-radius: 14px;
    padding: 18px 20px; transition: box-shadow 0.2s, transform 0.2s;
    position: relative; overflow: hidden;
}
.stat-card:hover { box-shadow: 0 4px 20px rgba(0,0,0,0.07); transform: translateY(-1px); }
.stat-card-accent { position: absolute; top: 0; left: 0; width: 3.5px; height: 100%; border-radius: 0; }
.stat-card-label {
    font-size: 11px; font-weight: 600; color: #9CA3AF;
    text-transform: uppercase; letter-spacing: 0.06em; padding-right: 44px;
}
.stat-card-value { font-size: 28px; font-weight: 800; color: #111827; letter-spacing: -0.8px; line-height: 1.1; margin: 5px 0 2px; }
.stat-card-delta { font-size: 12px; font-weight: 500; display: flex; align-items: center; gap: 3px; }
.delta-up { color: #059669; } .delta-down { color: #DC2626; } .delta-neutral { color: #9CA3AF; }
.stat-card-icon {
    position: absolute; top: 16px; right: 16px; width: 38px; height: 38px;
    border-radius: 10px; display: flex; align-items: center; justify-content: center;
}

/* ══ CONTENT CARDS ══ */
.content-card {
    background: #FFFFFF; border: 1px solid #E8EAED; border-radius: 14px;
    padding: 20px 22px; margin-bottom: 14px;
}
.content-card-header {
    display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px;
}
.content-card-title { font-size: 15px; font-weight: 700; color: #111827; margin: 0; }
.content-card-badge {
    font-size: 11px; font-weight: 600; padding: 3px 10px;
    border-radius: 20px; background: #F3F4F6; color: #6B7280;
}

/* ══ ACTIVITY ITEMS ══ */
.activity-item {
    display: flex; align-items: center; gap: 12px;
    padding: 9px 0; border-bottom: 1px solid #F3F4F6;
}
.activity-item:last-child { border-bottom: none; }
.activity-dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
.activity-title { font-size: 13.5px; font-weight: 500; color: #111827; }
.activity-meta  { font-size: 11.5px; color: #9CA3AF; }
.activity-score { margin-left: auto; font-size: 13px; font-weight: 700; }

/* ══ WEEKLY BAR CHART ══ */
.week-chart { display: flex; align-items: flex-end; gap: 8px; height: 100px; padding-top: 8px; }
.week-bar-wrap { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: flex-end; gap: 6px; height: 100%; }
.week-bar { width: 100%; border-radius: 5px 5px 0 0; background: linear-gradient(180deg, #10b981, #059669); transition: opacity 0.2s; }
.week-bar:hover { opacity: 0.8; }
.week-bar.empty { background: #F3F4F6; }
.week-day { font-size: 10px; color: #9CA3AF; font-weight: 500; }

/* ══ STREAK TRACKER ══ */
.streak-dots { display: flex; gap: 6px; flex-wrap: wrap; }
.streak-dot {
    width: 30px; height: 30px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 11px; font-weight: 600;
}
.streak-dot.done  { background: #ECFDF5; color: #059669; border: 1.5px solid #A7F3D0; }
.streak-dot.today { background: #059669; color: white; }
.streak-dot.empty { background: #F9FAFB; color: #D1D5DB; border: 1.5px solid #E5E7EB; }

/* ══ PROGRESS BAR ══ */
.progress-wrap { background: #F3F4F6; border-radius: 999px; overflow: hidden; height: 8px; margin: 6px 0; }
.progress-fill  { height: 100%; border-radius: 999px; transition: width 0.6s ease; }

/* ══ HOLD TIMER BAR ══ */
.hold-bar-wrap { background: #EFF6FF; border-radius: 999px; overflow: hidden; height: 12px; margin: 6px 0; }
.hold-bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #2563EB, #7C3AED); transition: width 0.4s; }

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
    background: #F0FDF4; border: 1px solid #BBF7D0; border-left: 3px solid #22C55E;
    border-radius: 8px; padding: 10px 14px; margin-bottom: 6px;
    font-size: 13px; color: #166534;
}
.feedback-warn {
    background: #FFFBEB; border: 1px solid #FDE68A; border-left: 3px solid #F59E0B;
    border-radius: 8px; padding: 10px 14px; margin-bottom: 6px;
    font-size: 13px; color: #92400E;
}
.feedback-err {
    background: #FFF1F2; border: 1px solid #FECDD3; border-left: 3px solid #F43F5E;
    border-radius: 8px; padding: 10px 14px; margin-bottom: 6px;
    font-size: 13px; color: #9F1239;
}

/* ══ JOINT GAUGE ══ */
.joint-row {
    display: flex; align-items: center; gap: 10px;
    padding: 7px 0; border-bottom: 1px solid #F3F4F6;
}
.joint-row:last-child { border-bottom: none; }
.joint-name  { font-size: 12.5px; font-weight: 500; color: #374151; min-width: 165px; }
.joint-angle { font-size: 13px; font-weight: 700; min-width: 46px; text-align: right; }
.joint-range { font-size: 11px; color: #9CA3AF; min-width: 90px; text-align: right; }

/* ══ POSE CARDS ══ */
.pose-card {
    background: #FFFFFF; border: 1px solid #E8EAED; border-radius: 14px;
    overflow: hidden; transition: all 0.2s; cursor: default;
}
.pose-card:hover { box-shadow: 0 8px 24px rgba(0,0,0,0.09); transform: translateY(-2px); border-color: #A7F3D0; }
.pose-card-img {
    width: 100%; height: 100px;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, #F0FDF4, #ECFDF5);
    border-bottom: 1px solid #E8EAED;
}
.pose-card-body { padding: 14px 16px; }
.pose-card-name     { font-size: 14px; font-weight: 700; color: #111827; margin: 0; }
.pose-card-sanskrit { font-size: 11.5px; color: #9CA3AF; margin: 2px 0 8px; font-style: italic; }
.pose-card-desc     { font-size: 12px; color: #6B7280; line-height: 1.5; }

/* ══ ANALYTICS CHART BARS ══ */
.chart-bar-h { display: flex; align-items: center; gap: 10px; margin: 5px 0; }
.chart-bar-h-label {
    font-size: 12.5px; color: #374151; font-weight: 500;
    width: 140px; min-width: 140px; text-align: right;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.chart-bar-h-track { flex: 1; height: 10px; background: #F3F4F6; border-radius: 5px; overflow: hidden; }
.chart-bar-h-fill  { height: 100%; border-radius: 5px; background: linear-gradient(90deg, #10b981, #059669); }
.chart-bar-h-val   { font-size: 12.5px; font-weight: 700; color: #111827; min-width: 38px; text-align: right; }

/* ══ SECTION HELPERS ══ */
.section-divider { border: none; border-top: 1px solid #E8EAED; margin: 16px 0; }
.section-title   { font-size: 14px; font-weight: 700; color: #111827; margin: 16px 0 10px; }
.spacer-md       { height: 16px; }

/* ══ EMPTY STATE ══ */
.empty-state { text-align: center; padding: 48px 24px; color: #9CA3AF; }
.empty-state-icon  { font-size: 48px; margin-bottom: 12px; }
.empty-state-title { font-size: 16px; font-weight: 600; color: #374151; margin-bottom: 6px; }
.empty-state-desc  { font-size: 13.5px; }

/* ══ BIOMECHANICAL SCORE RING ══ */
.score-ring-wrap { text-align: center; padding: 16px 12px; }
.score-ring-num  { font-size: 52px; font-weight: 800; letter-spacing: -2px; line-height: 1; }
.score-ring-pct  { font-size: 22px; }
.score-ring-lbl  { font-size: 14px; font-weight: 600; margin-top: 4px; }
.score-ring-sub  { font-size: 11px; font-weight: 600; color: #9CA3AF; text-transform: uppercase; letter-spacing: .06em; margin-bottom: 6px; }

/* ══ OVERRIDE STREAMLIT DEFAULTS ══ */
.stSelectbox > label, .stRadio > label, .stCheckbox > label,
.stSlider > label, .stTextInput > label, .stNumberInput > label {
    font-size: 12px !important; font-weight: 500 !important;
    color: #374151 !important; text-transform: none !important; letter-spacing: 0 !important;
}
.stButton > button {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important; border-radius: 8px !important; font-size: 13.5px !important;
}
div[data-testid="stTabs"] [role="tab"] { font-size: 13px !important; font-weight: 500 !important; }
div[data-testid="stExpander"] summary { font-size: 13.5px !important; font-weight: 600 !important; color: #111827 !important; }
.stDataFrame { border-radius: 10px !important; border: 1px solid #E8EAED !important; }
.stAlert { border-radius: 10px !important; }
div[data-testid="stCameraInput"] { border-radius: 12px !important; overflow: hidden; }

/* ══ WEBSITE HEADER ══ */
.site-header {
    display: flex; align-items: center; justify-content: space-between;
    background: #FFFFFF; border: 1px solid #E8EAED; border-radius: 14px;
    padding: 12px 20px; margin-bottom: 20px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.03);
}
.site-header-left { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.site-header-breadcrumb {
    display: flex; align-items: center; gap: 8px;
    font-size: 13px; color: #6B7280; font-weight: 500;
}
.site-header-breadcrumb strong { color: #111827; font-weight: 700; }
.site-header-status {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 11px; font-weight: 600; color: #059669;
    background: #ECFDF5; border: 1px solid #A7F3D0;
    padding: 3px 10px; border-radius: 20px;
}
.site-header-dot {
    width: 7px; height: 7px; border-radius: 50%; background: #10B981;
    box-shadow: 0 0 0 2px rgba(16,185,129,0.2);
}

/* ══ WEBSITE FOOTER ══ */
.site-footer {
    margin-top: 40px; padding: 28px 24px 20px;
    background: #FFFFFF; border: 1px solid #E8EAED; border-radius: 14px;
}
.site-footer-grid {
    display: grid; grid-template-columns: 2fr 1fr 1fr; gap: 24px;
    padding-bottom: 20px; border-bottom: 1px solid #F0F1F3;
}
.site-footer-title { font-size: 14px; font-weight: 700; color: #111827; margin-bottom: 8px; }
.site-footer-heading {
    font-size: 11px; font-weight: 700; color: #9CA3AF;
    text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 10px;
}
.site-footer-text { font-size: 12.5px; color: #6B7280; line-height: 1.6; margin: 0; }
.site-footer-list { list-style: none; padding: 0; margin: 0; }
.site-footer-list li { font-size: 12.5px; color: #4B5563; margin-bottom: 6px; }
.site-footer-list a { color: #059669; text-decoration: none; font-weight: 500; }
.site-footer-list a:hover { text-decoration: underline; }
.site-footer-bottom {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    padding-top: 16px; font-size: 11.5px; color: #9CA3AF;
}

/* ══ SETTINGS PAGE ══ */
.settings-section-desc { font-size: 13px; color: #6B7280; margin: -6px 0 14px; }

/* ══ RESPONSIVE ══ */
@media (max-width: 768px) {
    .main .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
    .chart-bar-h-label { width: 100px; min-width: 100px; }
    .joint-name { min-width: 120px; }
    .site-footer-grid { grid-template-columns: 1fr; gap: 16px; }
    .site-header { flex-direction: column; align-items: flex-start; gap: 8px; }
}
</style>
"""

DARK_THEME_CSS = """
<style>
/* ═════ DARK MODE ═════ */
.stApp { background-color: #0D1117 !important; }
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] { color: #E6EDF3 !important; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #161B22 !important;
    border-right: 1px solid #30363D !important;
}
section[data-testid="stSidebar"] .block-container { padding: 0 !important; }

/* ── Main content padding ── */
.main .block-container {
    padding-top: 1.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1400px !important;
}

/* ══ SIDEBAR BRAND ══ */
.sidebar-brand {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 20px 14px;
    border-bottom: 1px solid #30363D; margin-bottom: 4px;
}
.sidebar-brand-icon {
    width: 36px; height: 36px;
    background: linear-gradient(135deg, #059669, #10b981);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.sidebar-brand-text { font-size: 15px; font-weight: 700; color: #E6EDF3; letter-spacing: -0.3px; }
.sidebar-brand-sub  { font-size: 11px; color: #8B949E; font-weight: 400; margin-top: 1px; }

/* ══ SIDEBAR NAV ══ */
.nav-section-label {
    font-size: 10px; font-weight: 600; letter-spacing: 0.08em;
    color: #8B949E; text-transform: uppercase;
    padding: 10px 20px 4px; margin: 0;
}
section[data-testid="stSidebar"] .stButton { margin-bottom: -6px !important; }
section[data-testid="stSidebar"] .stButton > button {
    padding: 0.4rem 0.75rem !important; min-height: 38px !important;
    justify-content: flex-start !important; text-align: left !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: #0D2818 !important; color: #34D399 !important;
    border: 1px solid #065F46 !important; font-weight: 600 !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background: transparent !important; color: #C9D1D9 !important;
    border: 1px solid transparent !important; font-weight: 500 !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background: #21262D !important; color: #E6EDF3 !important;
}
section[data-testid="stSidebar"] .stCheckbox label p,
section[data-testid="stSidebar"] .stSlider label p,
section[data-testid="stSidebar"] .stSelectbox label p,
section[data-testid="stSidebar"] .stNumberInput label p,
section[data-testid="stSidebar"] .stToggle label p {
    color: #C9D1D9 !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    line-height: 1.35 !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
}

/* ══ THEME TOGGLE ══ */
.theme-toggle-wrap {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 20px 8px; margin: 0;
}
.theme-toggle-label {
    font-size: 11px; font-weight: 600; color: #8B949E;
    text-transform: uppercase; letter-spacing: 0.06em;
}

/* ══ FEATURE PILL BADGES ══ */
.feature-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; margin-bottom: 2px; }
.feature-pill,
.feature-pill-blue,
.feature-pill-purple,
.feature-pill-amber,
.feature-pill-gray {
    display: inline-flex; align-items: center; gap: 5px;
    font-size: 11px; font-weight: 600; padding: 4px 10px;
    border-radius: 20px; white-space: nowrap; letter-spacing: 0.01em;
    background: #21262D; color: #9CA3AF; border: 1px solid #30363D;
}

/* ══ PAGE HEADER ══ */
.page-header { margin-bottom: 20px; }
.page-header-eyebrow {
    font-size: 11px; font-weight: 600; color: #34D399;
    text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 4px;
}
.page-header-title {
    font-size: 26px; font-weight: 800; color: #E6EDF3 !important;
    letter-spacing: -0.5px; line-height: 1.2; margin: 0;
}
.page-header-subtitle { font-size: 14px; color: #8B949E; margin-top: 4px; font-weight: 400; }

/* ══ STAT CARDS ══ */
.stat-card {
    background: #161B22; border: 1px solid #30363D; border-radius: 14px;
    padding: 18px 20px; transition: box-shadow 0.2s, transform 0.2s;
    position: relative; overflow: hidden;
}
.stat-card:hover { box-shadow: 0 4px 20px rgba(0,0,0,0.3); transform: translateY(-1px); }
.stat-card-accent { position: absolute; top: 0; left: 0; width: 3.5px; height: 100%; border-radius: 0; }
.stat-card-label {
    font-size: 11px; font-weight: 600; color: #8B949E;
    text-transform: uppercase; letter-spacing: 0.06em; padding-right: 44px;
}
.stat-card-value { font-size: 28px; font-weight: 800; color: #E6EDF3; letter-spacing: -0.8px; line-height: 1.1; margin: 5px 0 2px; }
.stat-card-delta { font-size: 12px; font-weight: 500; display: flex; align-items: center; gap: 3px; }
.delta-up { color: #34D399; } .delta-down { color: #F87171; } .delta-neutral { color: #8B949E; }
.stat-card-icon {
    position: absolute; top: 16px; right: 16px; width: 38px; height: 38px;
    border-radius: 10px; display: flex; align-items: center; justify-content: center;
}

/* ══ CONTENT CARDS ══ */
.content-card {
    background: #161B22; border: 1px solid #30363D; border-radius: 14px;
    padding: 20px 22px; margin-bottom: 14px;
}
.content-card-header {
    display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px;
}
.content-card-title { font-size: 15px; font-weight: 700; color: #E6EDF3; margin: 0; }
.content-card-badge {
    font-size: 11px; font-weight: 600; padding: 3px 10px;
    border-radius: 20px; background: #21262D; color: #8B949E;
}

/* ══ ACTIVITY ITEMS ══ */
.activity-item {
    display: flex; align-items: center; gap: 12px;
    padding: 9px 0; border-bottom: 1px solid #21262D;
}
.activity-item:last-child { border-bottom: none; }
.activity-dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
.activity-title { font-size: 13.5px; font-weight: 500; color: #E6EDF3; }
.activity-meta  { font-size: 11.5px; color: #8B949E; }
.activity-score { margin-left: auto; font-size: 13px; font-weight: 700; }

/* ══ WEEKLY BAR CHART ══ */
.week-chart { display: flex; align-items: flex-end; gap: 8px; height: 100px; padding-top: 8px; }
.week-bar-wrap { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: flex-end; gap: 6px; height: 100%; }
.week-bar { width: 100%; border-radius: 5px 5px 0 0; background: linear-gradient(180deg, #34D399, #059669); transition: opacity 0.2s; }
.week-bar:hover { opacity: 0.8; }
.week-bar.empty { background: #21262D; }
.week-day { font-size: 10px; color: #8B949E; font-weight: 500; }

/* ══ STREAK TRACKER ══ */
.streak-dots { display: flex; gap: 6px; flex-wrap: wrap; }
.streak-dot {
    width: 30px; height: 30px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 11px; font-weight: 600;
}
.streak-dot.done  { background: #0D2818; color: #34D399; border: 1.5px solid #065F46; }
.streak-dot.today { background: #059669; color: white; }
.streak-dot.empty { background: #21262D; color: #484F58; border: 1.5px solid #30363D; }

/* ══ PROGRESS BAR ══ */
.progress-wrap { background: #21262D; border-radius: 999px; overflow: hidden; height: 8px; margin: 6px 0; }
.progress-fill  { height: 100%; border-radius: 999px; transition: width 0.6s ease; }

/* ══ HOLD TIMER BAR ══ */
.hold-bar-wrap { background: #0D1B2A; border-radius: 999px; overflow: hidden; height: 12px; margin: 6px 0; }
.hold-bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #60A5FA, #A78BFA); transition: width 0.4s; }

/* ══ PILL BADGES ══ */
.pill {
    display: inline-flex; align-items: center; gap: 5px;
    font-size: 11.5px; font-weight: 600; padding: 4px 10px;
    border-radius: 20px; white-space: nowrap;
}
.pill-green  { background: #0D2818; color: #34D399; border: 1px solid #065F46; }
.pill-amber  { background: #2A1E0A; color: #FBBF24; border: 1px solid #5F4A1E; }
.pill-red    { background: #2D1215; color: #F87171; border: 1px solid #5F1E1E; }
.pill-blue   { background: #0D1B2A; color: #60A5FA; border: 1px solid #1E3A5F; }
.pill-purple { background: #1A0D2E; color: #A78BFA; border: 1px solid #3B2667; }
.pill-gray   { background: #21262D; color: #8B949E; border: 1px solid #30363D; }

/* ══ FEEDBACK CARDS ══ */
.feedback-good {
    background: #0D2818; border: 1px solid #065F46; border-left: 3px solid #34D399;
    border-radius: 8px; padding: 10px 14px; margin-bottom: 6px;
    font-size: 13px; color: #6EE7B7;
}
.feedback-warn {
    background: #2A1E0A; border: 1px solid #5F4A1E; border-left: 3px solid #FBBF24;
    border-radius: 8px; padding: 10px 14px; margin-bottom: 6px;
    font-size: 13px; color: #FCD34D;
}
.feedback-err {
    background: #2D1215; border: 1px solid #5F1E1E; border-left: 3px solid #F87171;
    border-radius: 8px; padding: 10px 14px; margin-bottom: 6px;
    font-size: 13px; color: #FCA5A5;
}

/* ══ JOINT GAUGE ══ */
.joint-row {
    display: flex; align-items: center; gap: 10px;
    padding: 7px 0; border-bottom: 1px solid #21262D;
}
.joint-row:last-child { border-bottom: none; }
.joint-name  { font-size: 12.5px; font-weight: 500; color: #C9D1D9; min-width: 165px; }
.joint-angle { font-size: 13px; font-weight: 700; min-width: 46px; text-align: right; }
.joint-range { font-size: 11px; color: #8B949E; min-width: 90px; text-align: right; }

/* ══ POSE CARDS ══ */
.pose-card {
    background: #161B22; border: 1px solid #30363D; border-radius: 14px;
    overflow: hidden; transition: all 0.2s; cursor: default;
}
.pose-card:hover { box-shadow: 0 8px 24px rgba(0,0,0,0.35); transform: translateY(-2px); border-color: #065F46; }
.pose-card-img {
    width: 100%; height: 100px;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, #0D2818, #0D1B2A);
    border-bottom: 1px solid #30363D;
}
.pose-card-body { padding: 14px 16px; }
.pose-card-name     { font-size: 14px; font-weight: 700; color: #E6EDF3; margin: 0; }
.pose-card-sanskrit { font-size: 11.5px; color: #8B949E; margin: 2px 0 8px; font-style: italic; }
.pose-card-desc     { font-size: 12px; color: #8B949E; line-height: 1.5; }

/* ══ ANALYTICS CHART BARS ══ */
.chart-bar-h { display: flex; align-items: center; gap: 10px; margin: 5px 0; }
.chart-bar-h-label {
    font-size: 12.5px; color: #C9D1D9; font-weight: 500;
    width: 140px; min-width: 140px; text-align: right;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.chart-bar-h-track { flex: 1; height: 10px; background: #21262D; border-radius: 5px; overflow: hidden; }
.chart-bar-h-fill  { height: 100%; border-radius: 5px; background: linear-gradient(90deg, #34D399, #059669); }
.chart-bar-h-val   { font-size: 12.5px; font-weight: 700; color: #E6EDF3; min-width: 38px; text-align: right; }

/* ══ SECTION HELPERS ══ */
.section-divider { border: none; border-top: 1px solid #30363D; margin: 16px 0; }
.section-title   { font-size: 14px; font-weight: 700; color: #E6EDF3; margin: 16px 0 10px; }
.spacer-md       { height: 16px; }

/* ══ EMPTY STATE ══ */
.empty-state { text-align: center; padding: 48px 24px; color: #8B949E; }
.empty-state-icon  { font-size: 48px; margin-bottom: 12px; }
.empty-state-title { font-size: 16px; font-weight: 600; color: #C9D1D9; margin-bottom: 6px; }
.empty-state-desc  { font-size: 13.5px; }

/* ══ BIOMECHANICAL SCORE RING ══ */
.score-ring-wrap { text-align: center; padding: 16px 12px; }
.score-ring-num  { font-size: 52px; font-weight: 800; letter-spacing: -2px; line-height: 1; }
.score-ring-pct  { font-size: 22px; }
.score-ring-lbl  { font-size: 14px; font-weight: 600; margin-top: 4px; }
.score-ring-sub  { font-size: 11px; font-weight: 600; color: #8B949E; text-transform: uppercase; letter-spacing: .06em; margin-bottom: 6px; }

/* ══ OVERRIDE STREAMLIT DEFAULTS ══ */
.stSelectbox > label, .stRadio > label, .stCheckbox > label,
.stSlider > label, .stTextInput > label, .stNumberInput > label {
    font-size: 12px !important; font-weight: 500 !important;
    color: #C9D1D9 !important; text-transform: none !important; letter-spacing: 0 !important;
}
.stSelectbox [data-baseweb="select"] { background: #0D1117 !important; color: #E6EDF3 !important; border-color: #30363D !important; }
.stSelectbox [data-baseweb="select"] * { color: #E6EDF3 !important; }
.stTextInput input, .stNumberInput input { background: #0D1117 !important; color: #E6EDF3 !important; border-color: #30363D !important; }
.stSlider [data-baseweb="slider"] div { color: #C9D1D9 !important; }
.stCheckbox label span { color: #C9D1D9 !important; }
.stButton > button {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important; border-radius: 8px !important; font-size: 13.5px !important;
}
div[data-testid="stTabs"] [role="tab"] { font-size: 13px !important; font-weight: 500 !important; color: #C9D1D9 !important; }
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] { color: #34D399 !important; }
div[data-testid="stExpander"] summary { font-size: 13.5px !important; font-weight: 600 !important; color: #E6EDF3 !important; }
.stDataFrame { border-radius: 10px !important; border: 1px solid #30363D !important; }
.stAlert { border-radius: 10px !important; }
div[data-testid="stCameraInput"] { border-radius: 12px !important; overflow: hidden; }

/* ── Dark mode: Streamlit container borders ── */
div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #161B22 !important; border-color: #30363D !important;
}

/* ── Dark mode: radio / general text ── */
.stRadio label span, .stRadio div[role="radiogroup"] label { color: #C9D1D9 !important; }
p, span, li, td, th, h1, h2, h3, h4, h5, h6 { color: #E6EDF3 !important; }
.stMarkdown a { color: #58A6FF !important; }

/* ══ WEBSITE HEADER (DARK) ══ */
.site-header {
    display: flex; align-items: center; justify-content: space-between;
    background: #161B22; border: 1px solid #30363D; border-radius: 14px;
    padding: 12px 20px; margin-bottom: 20px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.25);
}
.site-header-left { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.site-header-breadcrumb {
    display: flex; align-items: center; gap: 8px;
    font-size: 13px; color: #8B949E; font-weight: 500;
}
.site-header-breadcrumb strong { color: #E6EDF3; font-weight: 700; }
.site-header-status {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 11px; font-weight: 600; color: #34D399;
    background: #0D2818; border: 1px solid #065F46;
    padding: 3px 10px; border-radius: 20px;
}
.site-header-dot {
    width: 7px; height: 7px; border-radius: 50%; background: #34D399;
    box-shadow: 0 0 0 2px rgba(52,211,153,0.2);
}

/* ══ WEBSITE FOOTER (DARK) ══ */
.site-footer {
    margin-top: 40px; padding: 28px 24px 20px;
    background: #161B22; border: 1px solid #30363D; border-radius: 14px;
}
.site-footer-grid {
    display: grid; grid-template-columns: 2fr 1fr 1fr; gap: 24px;
    padding-bottom: 20px; border-bottom: 1px solid #21262D;
}
.site-footer-title { font-size: 14px; font-weight: 700; color: #E6EDF3; margin-bottom: 8px; }
.site-footer-heading {
    font-size: 11px; font-weight: 700; color: #8B949E;
    text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 10px;
}
.site-footer-text { font-size: 12.5px; color: #8B949E; line-height: 1.6; margin: 0; }
.site-footer-list { list-style: none; padding: 0; margin: 0; }
.site-footer-list li { font-size: 12.5px; color: #C9D1D9; margin-bottom: 6px; }
.site-footer-list a { color: #34D399; text-decoration: none; font-weight: 500; }
.site-footer-list a:hover { text-decoration: underline; }
.site-footer-bottom {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    padding-top: 16px; font-size: 11.5px; color: #8B949E;
}

/* ══ SETTINGS PAGE (DARK) ══ */
.settings-section-desc { font-size: 13px; color: #8B949E; margin: -6px 0 14px; }

/* ══ RESPONSIVE ══ */
@media (max-width: 768px) {
    .main .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
    .chart-bar-h-label { width: 100px; min-width: 100px; }
    .joint-name { min-width: 120px; }
    .site-footer-grid { grid-template-columns: 1fr; gap: 16px; }
    .site-header { flex-direction: column; align-items: flex-start; gap: 8px; }
}
</style>
"""


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
defaults = {
    "session_history":      [],
    "best_hold_time":       0.0,
    "total_sessions":       12,
    "total_practice_min":   183,
    "current_streak":       5,
    "last_spoken_text":     "",
    "last_spoken_time":     0.0,
    "active_page":          "Dashboard",
    "total_reps":           0,
    "dark_mode":            False,
    # Canonical synced configuration
    "cfg_model_complexity": "full",
    "cfg_draw_angles":      True,
    "cfg_show_hud":         True,
    "cfg_use_smoothing":    True,
    "cfg_ema_alpha":        0.65,
    "cfg_enable_voice":     False,
    "cfg_voice_cooldown":   4.0,
    "cfg_threshold":        75,
    "cfg_hold_goal":        15,
    "cfg_target_pose":      "Auto-Detect Pose",
    # User profile
    "user_name":            "Rishabh Raj",
    "user_level":           "Intermediate",
    "daily_goal_min":       20,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

def _sync_cfg(canonical_key: str, widget_key: str):
    """Synchronize widget changes into canonical session_state config."""
    if widget_key in st.session_state:
        st.session_state[canonical_key] = st.session_state[widget_key]

# ── Inject theme CSS ──────────────────────────────────────────────────────────
st.markdown(PREMIUM_CSS, unsafe_allow_html=True)
_active_theme_css = DARK_THEME_CSS if st.session_state.dark_mode else LIGHT_THEME_CSS
st.markdown(_active_theme_css, unsafe_allow_html=True)

# ── Seeded demo/baseline data ─────────────────────────────────────────────────
WEEK_SCORES = [78, 82, 0, 90, 85, 88, 0]
WEEK_DAYS   = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

POSE_EMOJIS = {
    "Tadasana":     "🧍",  "Tree Pose":    "🌳",  "Warrior II":  "⚔️",
    "Warrior I":    "🏹",  "Triangle Pose":"🔺",  "Downward Dog":"🐕",
    "Cobra Pose":   "🐍",  "Chair Pose":   "🪑",  "Plank Pose":  "📏",
    "Child's Pose": "🧒",
}
DIFFICULTY_COLORS = {
    "Beginner": "pill-green",
    "Beginner - Intermediate": "pill-blue",
    "Intermediate": "pill-amber",
    "Beginner (Restorative)": "pill-purple",
}
BASELINE_ACTIVITY = [
    {"pose": "Warrior II",   "time": "Today, 10:12 AM",      "score": 88, "dur": "5 min"},
    {"pose": "Downward Dog", "time": "Today, 10:05 AM",      "score": 93, "dur": "3 min"},
    {"pose": "Tadasana",     "time": "Yesterday, 7:45 AM",   "score": 76, "dur": "2 min"},
    {"pose": "Chair Pose",   "time": "Yesterday, 7:40 AM",   "score": 81, "dur": "4 min"},
    {"pose": "Tree Pose",    "time": "2 days ago, 8:00 AM",  "score": 69, "dur": "3 min"},
]
POSE_TARGETS = {
    "Tadasana":      "Full body alignment, posture",
    "Tree Pose":     "Balance, ankles, spine",
    "Warrior II":    "Legs, hips, shoulders",
    "Warrior I":     "Legs, hips, chest, spine",
    "Triangle Pose": "Hips, spine, hamstrings",
    "Downward Dog":  "Hamstrings, shoulders, calves",
    "Cobra Pose":    "Spine, chest, shoulders",
    "Chair Pose":    "Thighs, glutes, core",
    "Plank Pose":    "Core, arms, shoulders",
    "Child's Pose":  "Hips, back, ankles",
}
POSE_BENEFITS = {
    "Tadasana":      "Improves posture, strengthens thighs, knees and ankles. Firms abdomen and glutes.",
    "Tree Pose":     "Improves balance and stability, strengthens thighs, calves, ankles and spine.",
    "Warrior II":    "Strengthens legs and arms, opens hips and chest, improves concentration.",
    "Warrior I":     "Strengthens shoulders, arms, legs and ankles. Stretches chest, lungs, and hip flexors.",
    "Triangle Pose": "Stretches and strengthens thighs, knees, ankles. Opens hips, groins and hamstrings.",
    "Downward Dog":  "Calms the brain, energizes the body. Stretches shoulders, hamstrings, calves, arches.",
    "Cobra Pose":    "Strengthens spine, firms buttocks. Stimulates organs. Opens heart and lungs.",
    "Chair Pose":    "Strengthens ankles, thighs, calves and spine. Stretches shoulders and chest.",
    "Plank Pose":    "Strengthens arms, wrists, and spine. Builds core endurance and shoulder stability.",
    "Child's Pose":  "Gently stretches hips, thighs and ankles. Calms the brain. Relieves back tension.",
}

SVG_ICONS = {
    "logo":     '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="5" r="2.2"/><path d="M12 9v6m0 0-4 5m4-5 4 5M7 12l5-2 5 2"/></svg>',
    "sessions": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#6B7280" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/></svg>',
    "accuracy": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#6B7280" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5" fill="#6B7280"/></svg>',
    "duration": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#6B7280" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
    "streak":   '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#6B7280" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2 4 14h7l-1 8 9-12h-7l1-8z"/></svg>',
    "reps":     '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#6B7280" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>',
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

def trigger_voice(text: str, cooldown: Optional[float] = None):
    if cooldown is None:
        cooldown = float(st.session_state.get("cfg_voice_cooldown", 4.0))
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

def _h(html: str):
    st.markdown(html, unsafe_allow_html=True)

def render_progress(value: float, color: str = "#059669", height: int = 8):
    _h(f"""<div class="progress-wrap">
      <div class="progress-fill" style="width:{min(value,100):.1f}%;background:{color};height:{height}px;"></div>
    </div>""")

def render_hold_bar(hold_s: float, goal_s: float):
    pct = min(100.0, (hold_s / goal_s * 100)) if goal_s > 0 else 0
    _h(f"""<div class="hold-bar-wrap">
      <div class="hold-bar-fill" style="width:{pct:.1f}%;"></div>
    </div>""")


# ══════════════════════════════════════════════════════════════════════════════
# WEBSITE HEADER & FOOTER
# ══════════════════════════════════════════════════════════════════════════════
def render_top_header():
    page = st.session_state.active_page
    complexity = st.session_state.cfg_model_complexity.upper()
    ema_label = "EMA On" if st.session_state.cfg_use_smoothing else "EMA Off"
    user_name = st.session_state.user_name
    initial = (user_name.strip()[0].upper() if user_name.strip() else "U")

    c_nav, c_act1, c_act2, c_act3 = st.columns([5.5, 1.8, 1.3, 1.4], gap="small", vertical_alignment="center")
    with c_nav:
        _h(f"""<div class="site-header" style="margin-bottom:0;">
            <div class="site-header-left">
                <div class="site-header-breadcrumb">
                    <span>YogaVision AI</span>
                    <span>/</span>
                    <strong>{page}</strong>
                </div>
                <span class="site-header-status">
                    <span class="site-header-dot"></span>
                    Engine Ready &middot; {complexity} &middot; {ema_label}
                </span>
            </div>
            <div style="display:flex;align-items:center;gap:8px;">
                <span style="font-size:12px;color:#6B7280;font-weight:500;">{user_name}</span>
                <div style="width:28px;height:28px;border-radius:50%;
                    background:linear-gradient(135deg,#059669,#10b981);
                    display:flex;align-items:center;justify-content:center;
                    font-size:12px;color:white;font-weight:700;">{initial}</div>
            </div>
        </div>""")
    with c_act1:
        if page != "Live Detection":
            if st.button("Start Live Session", key="hdr_live_btn", type="primary", use_container_width=True):
                st.session_state.active_page = "Live Detection"
                st.rerun()
        else:
            if st.button("View Analytics", key="hdr_analytics_btn", type="secondary", use_container_width=True):
                st.session_state.active_page = "Analytics"
                st.rerun()
    with c_act2:
        if page != "Settings":
            if st.button("Settings", key="hdr_settings_btn", type="secondary", use_container_width=True):
                st.session_state.active_page = "Settings"
                st.rerun()
        else:
            if st.button("Dashboard", key="hdr_dash_btn", type="secondary", use_container_width=True):
                st.session_state.active_page = "Dashboard"
                st.rerun()
    with c_act3:
        mode_lbl = "Light Mode" if st.session_state.dark_mode else "Dark Mode"
        if st.button(mode_lbl, key="hdr_theme_btn", type="secondary", use_container_width=True):
            st.session_state.dark_mode = not st.session_state.dark_mode
            st.rerun()
    _h('<div style="height:14px;"></div>')


def render_footer():
    _h("""<footer class="site-footer">
        <div class="site-footer-grid">
            <div>
                <div class="site-footer-title">YogaVision AI</div>
                <p class="site-footer-text">
                    Real-time 33-landmark MediaPipe posture detection and biomechanical correction platform.
                    Computes 8 key joint angles with sub-degree precision and delivers instant alignment feedback —
                    100% locally on your device.
                </p>
            </div>
            <div>
                <div class="site-footer-heading">Platform</div>
                <ul class="site-footer-list">
                    <li>Dashboard &amp; Weekly Trends</li>
                    <li>Live Webcam Vision Coach</li>
                    <li>10-Pose Biomechanical Studio</li>
                    <li>Media Upload &amp; Pose Library</li>
                </ul>
            </div>
            <div>
                <div class="site-footer-heading">Resources</div>
                <ul class="site-footer-list">
                    <li><a href="https://github.com/rishabbhhra/yoga-posture-detection" target="_blank">GitHub Repository</a></li>
                    <li>Engine: MediaPipe + OpenCV</li>
                    <li>Version: v2.4.0 Production</li>
                    <li>Privacy: On-Device Processing</li>
                </ul>
            </div>
        </div>
        <div class="site-footer-bottom">
            <span>&copy; 2026 YogaVision AI &middot; Built by Rishabh Raj</span>
            <span>Medical Disclaimer: For fitness &amp; educational posture guidance only.</span>
        </div>
    </footer>""")


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        # Brand header
        _h(f"""<div class="sidebar-brand">
            <div class="sidebar-brand-icon">{SVG_ICONS["logo"]}</div>
            <div>
                <div class="sidebar-brand-text">YogaVision AI</div>
                <div class="sidebar-brand-sub">Posture Intelligence Platform</div>
            </div>
        </div>""")

        # ── Theme Toggle ──────────────────────────────────────────────────────
        _h('<div class="theme-toggle-wrap">')
        is_dark = st.toggle(
            "Dark Mode",
            value=st.session_state.dark_mode,
            key="theme_toggle",
            help="Switch between light and dark interface"
        )
        _h('</div>')
        if is_dark != st.session_state.dark_mode:
            st.session_state.dark_mode = is_dark
            st.rerun()

        # ── Navigation ───────────────────────────────────────────────────────
        PAGES = [
            ("Dashboard",        "Overview & session stats"),
            ("Live Detection",   "Real-time webcam analysis"),
            ("Pose Studio",      "10-pose biomechanical sandbox"),
            ("Upload & Analyze", "Image / video analysis"),
            ("Analytics",        "Progress charts & history"),
            ("Pose Library",     "10 asana reference guide"),
            ("Settings",         "System, vision & profile settings"),
        ]
        _h('<p class="nav-section-label">Navigation</p>')
        for name, desc in PAGES:
            is_active = st.session_state.active_page == name
            if st.button(name, key=f"nav_{name}", type="primary" if is_active else "secondary",
                         use_container_width=True, help=desc):
                st.session_state.active_page = name
                st.rerun()

        _h('<hr class="section-divider">')

        # ── Pose Guidance ────────────────────────────────────────────────────
        _h('<p class="nav-section-label">Target Pose Guidance</p>')
        pose_opts = ["Auto-Detect Pose"] + list(YOGA_POSES.keys())
        pose_idx = pose_opts.index(st.session_state.cfg_target_pose) if st.session_state.cfg_target_pose in pose_opts else 0
        pose_sel = st.selectbox(
            "Target Pose",
            pose_opts,
            index=pose_idx, label_visibility="collapsed",
            key="sb_target_pose",
            on_change=_sync_cfg, args=("cfg_target_pose", "sb_target_pose"),
            help="Lock analysis to a specific asana for guided mode"
        )
        target_pose = None if pose_sel == "Auto-Detect Pose" else pose_sel

        _h('<hr class="section-divider">')

        # ── MediaPipe Model ──────────────────────────────────────────────────
        _h('<p class="nav-section-label">MediaPipe Model Complexity</p>')
        comp_opts = ["full", "lite"]
        comp_idx = comp_opts.index(st.session_state.cfg_model_complexity) if st.session_state.cfg_model_complexity in comp_opts else 0
        model_complexity = st.selectbox(
            "Model Complexity", comp_opts, index=comp_idx,
            label_visibility="collapsed",
            key="sb_model_complexity",
            on_change=_sync_cfg, args=("cfg_model_complexity", "sb_model_complexity"),
            help="'full' = 33 landmarks, higher accuracy. 'lite' = faster FPS on low-end hardware."
        )

        _h('<hr class="section-divider">')

        # ── Vision & Feedback Options ─────────────────────────────────────────
        _h('<p class="nav-section-label">Vision & Feedback Options</p>')
        draw_angles = st.checkbox(
            "Show Joint Angle Badges",
            value=st.session_state.cfg_draw_angles,
            key="sb_draw_angles",
            on_change=_sync_cfg, args=("cfg_draw_angles", "sb_draw_angles"),
            help="Overlay measured joint angles on the skeleton"
        )
        show_hud = st.checkbox(
            "Show Glass HUD Overlay",
            value=st.session_state.cfg_show_hud,
            key="sb_show_hud",
            on_change=_sync_cfg, args=("cfg_show_hud", "sb_show_hud"),
            help="Display posture score + pose name on-frame"
        )
        use_smoothing = st.checkbox(
            "Landmark Temporal Smoothing (EMA)",
            value=st.session_state.cfg_use_smoothing,
            key="sb_use_smoothing",
            on_change=_sync_cfg, args=("cfg_use_smoothing", "sb_use_smoothing"),
            help="Exponential moving average to reduce landmark jitter"
        )
        enable_voice = st.checkbox(
            "Enable Hands-Free Voice Coach",
            value=st.session_state.cfg_enable_voice,
            key="sb_enable_voice",
            on_change=_sync_cfg, args=("cfg_enable_voice", "sb_enable_voice"),
            help="Audio coaching cues via browser speech synthesis"
        )
        threshold = st.slider(
            "Correct Posture Threshold (%)", 60, 95,
            int(st.session_state.cfg_threshold), 5,
            key="sb_threshold",
            on_change=_sync_cfg, args=("cfg_threshold", "sb_threshold"),
            help="Minimum score to register a successful pose hold"
        )
        hold_goal = st.number_input(
            "Hold Duration Goal (s)", 5, 120,
            int(st.session_state.cfg_hold_goal), 5,
            key="sb_hold_goal",
            on_change=_sync_cfg, args=("cfg_hold_goal", "sb_hold_goal"),
            help="Target hold time for a single pose in live mode"
        )

        _h('<hr class="section-divider">')

        # ── User profile chip ─────────────────────────────────────────────────
        live_avg = (
            f"{np.mean([h['score'] for h in st.session_state.session_history]):.0f}%"
            if st.session_state.session_history else "—"
        )
        _chip_name_c = "#E6EDF3" if st.session_state.dark_mode else "#111827"
        _chip_meta_c = "#8B949E" if st.session_state.dark_mode else "#9CA3AF"
        _u_name = st.session_state.user_name
        _u_initial = (_u_name.strip()[0].upper() if _u_name.strip() else "R")
        _h(f"""<div style="display:flex;align-items:center;gap:10px;padding:10px 20px 20px;">
            <div style="width:36px;height:36px;border-radius:50%;
                background:linear-gradient(135deg,#059669,#10b981);
                display:flex;align-items:center;justify-content:center;
                font-size:15px;color:white;font-weight:700;flex-shrink:0;">{_u_initial}</div>
            <div>
                <div style="font-size:13px;font-weight:600;color:{_chip_name_c};">{_u_name}</div>
                <div style="font-size:11px;color:{_chip_meta_c};">
                    {st.session_state.user_level} &nbsp;&middot;&nbsp; Streak: {st.session_state.current_streak}d &nbsp;&middot;&nbsp; Avg: {live_avg}
                </div>
            </div>
        </div>""")

    return model_complexity, draw_angles, show_hud, use_smoothing, enable_voice, threshold, hold_goal, target_pose


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
def page_dashboard():
    _h("""<div class="page-header">
        <div class="page-header-eyebrow">Practice Overview</div>
        <h1 class="page-header-title">Your Yoga Dashboard</h1>
        <p class="page-header-subtitle">Session history, posture accuracy trends, and weekly performance at a glance.</p>
        <div class="feature-pills">
            <span class="feature-pill">MediaPipe 33-Landmarks</span>
            <span class="feature-pill feature-pill-blue">10 Supported Asanas</span>
            <span class="feature-pill feature-pill-purple">Sub-Degree Kinematics</span>
            <span class="feature-pill feature-pill-amber">Live Hold Timer</span>
            <span class="feature-pill feature-pill-gray">Hands-Free Voice Coach</span>
        </div>
    </div>""")

    live_hist = st.session_state.session_history
    total_sessions_all = st.session_state.total_sessions + len(live_hist)
    avg_acc = (
        f"{np.mean([h['score'] for h in live_hist]):.0f}%"
        if live_hist else "84%"
    )
    total_reps = st.session_state.total_reps

    # ── KPI row ───────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    _kpi_accent = "#30363D" if st.session_state.dark_mode else "#E5E7EB"
    _kpi_icon_bg = "#21262D" if st.session_state.dark_mode else "#F3F4F6"
    kpis = [
        (c1, "Total Sessions",    str(total_sessions_all),                "2 this week",   "up",      _kpi_accent, _kpi_icon_bg, SVG_ICONS["sessions"]),
        (c2, "Avg Accuracy",      avg_acc,                                "3% vs last wk", "up",      _kpi_accent, _kpi_icon_bg, SVG_ICONS["accuracy"]),
        (c3, "Practice Time",     f"{st.session_state.total_practice_min}m","18 min",      "up",      _kpi_accent, _kpi_icon_bg, SVG_ICONS["duration"]),
        (c4, "Current Streak",    f"{st.session_state.current_streak}d",  "Personal best", "neutral", _kpi_accent, _kpi_icon_bg, SVG_ICONS["streak"]),
    ]
    for col, label, val, delta, dir_, accent, bg, icon_svg in kpis:
        with col:
            arrow = "↑" if dir_ == "up" else ("↓" if dir_ == "down" else "·")
            _h(f"""<div class="stat-card">
                <div class="stat-card-accent" style="background:{accent};"></div>
                <div class="stat-card-label">{label}</div>
                <div class="stat-card-value">{val}</div>
                <div class="stat-card-delta delta-{dir_}">{arrow} {delta}</div>
                <div class="stat-card-icon" style="background:{bg};">{icon_svg}</div>
            </div>""")

    _h('<div class="spacer-md"></div>')

    # ── Row 2: Recent Activity + Weekly Chart ─────────────────────────────────
    left, right = st.columns([3, 2], gap="medium")

    with left:
        display_items = (
            [{"pose": h["pose"], "time": f"Today, {h['timestamp']}",
              "score": int(round(h["score"])), "dur": "Snapshot"}
             for h in reversed(live_hist[-5:])]
            if live_hist else BASELINE_ACTIVITY
        )
        rows_html = ""
        for item in display_items:
            sc = item["score"]
            dot = "#10b981" if sc >= 80 else ("#F59E0B" if sc >= 60 else "#EF4444")
            col = score_color_class(sc)
            rows_html += f"""<div class="activity-item">
                <div class="activity-dot" style="background:{dot};"></div>
                <div>
                    <div class="activity-title">{item['pose']}</div>
                    <div class="activity-meta">{item['time']} · {item['dur']}</div>
                </div>
                <div class="activity-score" style="color:{col};">{sc}%</div>
            </div>"""
        _h(f"""<div class="content-card">
            <div class="content-card-header">
                <span class="content-card-title">Recent Activity</span>
                <span class="content-card-badge">Last {len(display_items)} sessions</span>
            </div>
            {rows_html}
        </div>""")

    with right:
        max_s = max((s for s in WEEK_SCORES if s > 0), default=100)
        bars  = ""
        for day, score in zip(WEEK_DAYS, WEEK_SCORES):
            if score > 0:
                h = int((score / max_s) * 76)
                bars += f'<div class="week-bar-wrap"><div class="week-bar" style="height:{h}px;" title="{score}%"></div><div class="week-day">{day}</div></div>'
            else:
                bars += f'<div class="week-bar-wrap"><div class="week-bar empty" style="height:12px;"></div><div class="week-day">{day}</div></div>'

        today_idx = datetime.now().weekday()
        dots = ""
        for i, day in enumerate(WEEK_DAYS):
            if i < today_idx:
                cls = "done" if WEEK_SCORES[i] > 0 else "empty"
                inner = "✓" if cls == "done" else "·"
            elif i == today_idx:
                cls, inner = "today", "●"
            else:
                cls, inner = "empty", day[0]
            dots += f'<div class="streak-dot {cls}">{inner}</div>'

        _h(f"""<div class="content-card">
            <div class="content-card-header">
                <span class="content-card-title">Weekly Activity</span>
                <span class="content-card-badge">Accuracy %</span>
            </div>
            <div class="week-chart">{bars}</div>
            <div style="margin-top:18px;">
                <div class="content-card-title" style="font-size:13px;margin-bottom:10px;">This Week's Practice Streak</div>
                <div class="streak-dots">{dots}</div>
            </div>
        </div>""")

    # ── Row 3: Pose Accuracy Breakdown ────────────────────────────────────────
    _h('<div class="spacer-md"></div>')
    seeded = {
        "Downward Dog": 91, "Cobra Pose": 88, "Warrior II": 85, "Tadasana": 83,
        "Chair Pose": 79,   "Tree Pose": 74,  "Warrior I": 71,  "Triangle Pose": 68,
        "Plank Pose": 65,   "Child's Pose": 62,
    }
    # Merge live session history averages
    if live_hist:
        by_pose: Dict[str, List[float]] = {}
        for h in live_hist:
            by_pose.setdefault(h["pose"], []).append(h["score"])
        for pose, scs in by_pose.items():
            seeded[pose] = round(np.mean(scs))

    items_sorted = sorted(seeded.items(), key=lambda x: -x[1])
    left_items  = items_sorted[::2]
    right_items = items_sorted[1::2]

    def _bar_row(pose, sc):
        color = score_color_class(sc)
        emoji = POSE_EMOJIS.get(pose, "")
        return f"""<div class="chart-bar-h">
            <div class="chart-bar-h-label">{emoji} {pose}</div>
            <div class="chart-bar-h-track">
                <div class="chart-bar-h-fill" style="width:{sc}%;background:{color};"></div>
            </div>
            <div class="chart-bar-h-val" style="color:{color};">{sc}%</div>
        </div>"""

    left_html  = "".join(_bar_row(p, s) for p, s in left_items)
    right_html = "".join(_bar_row(p, s) for p, s in right_items)

    bl, br = st.columns(2)
    _h(f"""<div class="content-card">
        <div class="content-card-header">
            <span class="content-card-title">Pose Accuracy Breakdown</span>
            <span class="content-card-badge">All-time average</span>
        </div>
    </div>""")
    # Re-render as actual two columns via Streamlit
    cb1, cb2 = st.columns(2)
    with cb1:
        _h(left_html)
    with cb2:
        _h(right_html)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LIVE DETECTION
# ══════════════════════════════════════════════════════════════════════════════
def page_live_detection(detector, classifier, corrector, landmark_filter,
                        draw_angles, show_hud, enable_voice, threshold,
                        hold_goal, target_pose_name):
    _h("""<div class="page-header">
        <div class="page-header-eyebrow">Real-Time AI Analysis</div>
        <h1 class="page-header-title">Live Posture Detection</h1>
        <p class="page-header-subtitle">Position yourself in front of the camera — YogaVision AI analyzes your form in real time using MediaPipe 33-landmark tracking.</p>
        <div class="feature-pills">
            <span class="feature-pill">33-Landmark Skeleton</span>
            <span class="feature-pill feature-pill-purple">EMA Smoothing</span>
            <span class="feature-pill feature-pill-amber">Hold Timer</span>
            <span class="feature-pill feature-pill-blue">Biomechanical Scoring</span>
        </div>
    </div>""")

    tab_snap, tab_live = st.tabs(["📸  Snapshot Check", "🎥  Continuous Stream"])

    # ── TAB 1: Snapshot ───────────────────────────────────────────────────────
    with tab_snap:
        col_cam, col_panel = st.columns([3, 2], gap="large")
        with col_cam:
            _h('<div class="content-card-title" style="margin-bottom:8px;">Camera Feed</div>')
            camera_img    = st.camera_input("Capture your pose", label_visibility="collapsed")
            annotated_slot = st.empty()

        with col_panel:
            if camera_img:
                pil_img = Image.open(camera_img)
                frame   = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                with st.spinner("Running biomechanical analysis…"):
                    lms = detector.detect(frame)

                if lms:
                    if landmark_filter:
                        lms = landmark_filter.filter(lms)
                    det_pose, conf, all_scores = classifier.classify(lms)
                    active_pose = target_pose_name or det_pose
                    eval_res    = corrector.evaluate_posture(active_pose, lms)

                    ann = Visualizer.draw_skeleton(frame, lms, eval_res, draw_angles)
                    if show_hud:
                        ann = Visualizer.draw_hud(ann, det_pose, eval_res)
                    annotated_slot.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB),
                                         use_container_width=True, caption="Annotated Frame")

                    sc    = eval_res.overall_score
                    color = score_color_class(sc)
                    conf_pct = min(conf * 100, 100.0)

                    # Score ring
                    _h(f"""<div class="content-card" style="text-align:center;padding:20px;">
                        <div class="score-ring-sub">Posture Score</div>
                        <div class="score-ring-num" style="color:{color};">{sc:.0f}<span class="score-ring-pct">%</span></div>
                        <div class="score-ring-lbl" style="color:{color};">{eval_res.overall_status}</div>
                    </div>""")

                    # Detected pose + confidence
                    _h(f"""<div class="content-card">
                        <div class="stat-card-label">Detected Pose</div>
                        <div style="font-size:20px;font-weight:700;color:#111827;margin:4px 0;">{POSE_EMOJIS.get(det_pose,"🧘")} {det_pose}</div>
                        <div style="font-size:11.5px;color:#9CA3AF;margin-bottom:4px;">Confidence: {conf_pct:.1f}%</div>
                        <div class="progress-wrap">
                            <div class="progress-fill" style="width:{conf_pct:.1f}%;background:#059669;height:7px;"></div>
                        </div>
                    </div>""")

                    # Top-N pose candidates
                    if all_scores:
                        top3 = sorted(all_scores.items(), key=lambda x: -x[1])[:3]
                        rows = "".join(
                            f'<div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid #F3F4F6;">'
                            f'<span style="font-size:12px;color:#374151;">{p}</span>'
                            f'<span style="font-size:12px;font-weight:700;color:{score_color_class(s*100)};">{s*100:.0f}%</span>'
                            f'</div>'
                            for p, s in top3
                        )
                        _h(f"""<div class="content-card">
                            <div class="content-card-title" style="font-size:13px;margin-bottom:8px;">Top Pose Candidates</div>
                            {rows}
                        </div>""")

                    _h('<div class="section-title">Correction Guidance</div>')
                    _render_feedback(eval_res)
                    _h('<div class="section-title">Joint Angles</div>')
                    _render_angles(eval_res)

                    # Log
                    st.session_state.session_history.append({
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "pose": active_pose, "score": sc,
                        "status": eval_res.overall_status, "duration_s": 0.0,
                    })
                    if enable_voice and eval_res.feedback_summary:
                        trigger_voice(eval_res.feedback_summary[0])
                else:
                    _h("""<div class="empty-state">
                        <div class="empty-state-icon">⚠️</div>
                        <div class="empty-state-title">No Pose Detected</div>
                        <div class="empty-state-desc">Make sure your full body is visible in good lighting. Step back so head-to-ankle landmarks are captured.</div>
                    </div>""")
            else:
                _h("""<div class="empty-state" style="padding-top:48px;">
                    <div class="empty-state-icon">📸</div>
                    <div class="empty-state-title">Take a Photo to Begin</div>
                    <div class="empty-state-desc">Click <strong>Take Photo</strong> to capture your yoga pose for instant biomechanical analysis.</div>
                </div>""")

    # ── TAB 2: Continuous Stream ──────────────────────────────────────────────
    with tab_live:
        _h("""<div class="content-card" style="padding:14px 18px;margin-bottom:12px;">
            <div style="font-size:13px;color:#374151;font-weight:500;">
                Real-time webcam pose tracking with hold timer and voice coaching. Set your target hold duration and enable the stream.
            </div>
        </div>""")

        ctrl1, ctrl2, ctrl3 = st.columns(3)
        with ctrl1: run_live  = st.checkbox("▶  Start Live Stream", value=False)
        with ctrl2: pass  # hold_goal already in sidebar
        with ctrl3: show_top  = st.checkbox("Show top-3 candidates", value=False)

        # Live metric placeholders
        frame_slot   = st.empty()
        metrics_slot = st.empty()
        guide_slot   = st.empty()
        hold_slot    = st.empty()

        if run_live:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Cannot access webcam. Check System Settings → Privacy & Security → Camera.")
            else:
                prev_t = time.time()
                hold_start, hold_s = None, 0.0

                while run_live:
                    ret, frame = cap.read()
                    if not ret: break

                    curr_t = time.time()
                    fps    = 1.0 / max(curr_t - prev_t, 1e-4)
                    prev_t = curr_t

                    lms = detector.detect(frame)
                    eval_res = None; det_pose = "Scanning…"; conf = 0.0; all_scores = {}

                    if lms:
                        if landmark_filter: lms = landmark_filter.filter(lms)
                        det_pose, conf, all_scores = classifier.classify(lms)
                        active_pose = target_pose_name or det_pose
                        eval_res    = corrector.evaluate_posture(active_pose, lms)
                        frame       = Visualizer.draw_skeleton(frame, lms, eval_res, draw_angles)

                        if eval_res.overall_score >= threshold:
                            if hold_start is None: hold_start = curr_t
                            hold_s = curr_t - hold_start
                            st.session_state.best_hold_time = max(st.session_state.best_hold_time, hold_s)
                            if enable_voice and int(hold_s) == hold_goal:
                                trigger_voice(f"Excellent! {hold_goal}-second hold complete.")
                        else:
                            hold_start = None; hold_s = 0.0
                            if enable_voice and eval_res and eval_res.feedback_summary:
                                trigger_voice(eval_res.feedback_summary[0])

                    if show_hud:
                        frame = Visualizer.draw_hud(frame, det_pose, eval_res, fps=fps)

                    frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)

                    if eval_res:
                        sc    = eval_res.overall_score
                        color = score_color_class(sc)
                        emoji = POSE_EMOJIS.get(det_pose, "🧘")

                        with metrics_slot.container():
                            ma, mb, mc, md = st.columns(4)
                            for col, lbl, val, clr in [
                                (ma, "Active Pose",   f"{emoji} {det_pose}", "#111827"),
                                (mb, "Posture Score", f"{sc:.0f}%",          color),
                                (mc, "Hold",          f"{hold_s:.1f}s / {hold_goal}s", "#7C3AED"),
                                (md, "FPS",           f"{fps:.0f}",          "#6B7280"),
                            ]:
                                with col:
                                    _h(f"""<div class="stat-card" style="padding:12px 14px;">
                                        <div class="stat-card-label" style="padding-right:0;">{lbl}</div>
                                        <div style="font-size:17px;font-weight:800;color:{clr};margin-top:4px;">{val}</div>
                                    </div>""")

                        with hold_slot.container():
                            if hold_goal > 0:
                                pct = min(100, hold_s / hold_goal * 100)
                                _h(f"""<div class="content-card" style="padding:12px 18px;">
                                    <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                                        <span style="font-size:12px;font-weight:600;color:#374151;">Hold Progress</span>
                                        <span style="font-size:12px;font-weight:700;color:#7C3AED;">{hold_s:.1f}s / {hold_goal}s</span>
                                    </div>
                                    <div class="hold-bar-wrap"><div class="hold-bar-fill" style="width:{pct:.0f}%;"></div></div>
                                </div>""")

                        with guide_slot.container():
                            if eval_res.feedback_summary:
                                _h(f'<div class="feedback-warn"><strong>Coach:</strong> {eval_res.feedback_summary[0]}</div>')
                            if show_top and all_scores:
                                top3 = sorted(all_scores.items(), key=lambda x: -x[1])[:3]
                                rows = " · ".join(f"{p}: {s*100:.0f}%" for p, s in top3)
                                _h(f'<div style="font-size:11px;color:#9CA3AF;margin-top:4px;">{rows}</div>')

                cap.release()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: POSE STUDIO — 10-pose Biomechanical Sandbox
# ══════════════════════════════════════════════════════════════════════════════
_GEN_METHOD_MAP = {
    "Tadasana":      "generate_tadasana",
    "Tree Pose":     "generate_tree_pose",
    "Warrior II":    "generate_warrior_ii",
    "Warrior I":     "generate_warrior_i",
    "Triangle Pose": "generate_triangle_pose",
    "Downward Dog":  "generate_downward_dog",
    "Cobra Pose":    "generate_cobra_pose",
    "Chair Pose":    "generate_chair_pose",
    "Plank Pose":    "generate_plank_pose",
    "Child's Pose":  "generate_childs_pose",
}

def _get_gen_map():
    """Build GEN_MAP lazily using getattr to avoid stale module cache issues."""
    from src.sample_generator import SamplePoseGenerator as _SPG
    result = {}
    for pose_name, method_name in _GEN_METHOD_MAP.items():
        method = getattr(_SPG, method_name, None)
        if method is not None:
            result[pose_name] = method
    return result

def page_pose_studio(classifier, corrector, draw_angles, show_hud, target_pose_name):
    _h("""<div class="page-header">
        <div class="page-header-eyebrow">Biomechanical Sandbox</div>
        <h1 class="page-header-title">Interactive Pose Studio</h1>
        <p class="page-header-subtitle">Inspect and validate all 10 supported asanas with anatomically correct form and common beginner compensation patterns.</p>
        <div class="feature-pills">
            <span class="feature-pill">10 Supported Asanas</span>
            <span class="feature-pill feature-pill-blue">Correct vs Deviation</span>
            <span class="feature-pill feature-pill-purple">Joint Angle Rules</span>
            <span class="feature-pill feature-pill-amber">Sub-Degree Kinematics</span>
        </div>
    </div>""")

    r1, r2 = st.columns([2, 1])
    with r1:
        demo_pose = st.selectbox("Select Target Asana", list(YOGA_POSES.keys()), index=0)
    with r2:
        pose_condition = st.radio("Posture Condition",
                                  ["✅ Correct Form", "⚠️ Common Deviations / Faults"],
                                  horizontal=True)

    is_correct  = "Correct" in pose_condition
    _gen_map    = _get_gen_map()
    lms         = _gen_map[demo_pose](correct=is_correct) if demo_pose in _gen_map else _gen_map.get("Tadasana")(correct=is_correct)
    det_pose, conf, all_scores = classifier.classify(lms)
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

        # Pose info card below image
        pose_data = YOGA_POSES.get(demo_pose, {})
        _h(f"""<div class="content-card" style="margin-top:12px;">
            <div class="content-card-title" style="margin-bottom:8px;">{POSE_EMOJIS.get(demo_pose,'🧘')} {pose_data.get('name', demo_pose)}</div>
            <div style="font-size:12.5px;color:#6B7280;line-height:1.6;margin-bottom:8px;">{pose_data.get('description','')}</div>
            <div style="font-size:12px;color:#374151;font-weight:600;margin-bottom:4px;">Benefits</div>
            <div style="font-size:12px;color:#6B7280;line-height:1.6;">{POSE_BENEFITS.get(demo_pose,'')}</div>
            <div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap;">
                <span class="pill {DIFFICULTY_COLORS.get(pose_data.get('difficulty','Beginner'),'pill-gray')}">{pose_data.get('difficulty','Beginner')}</span>
                <span class="pill pill-gray">Target: {POSE_TARGETS.get(demo_pose,'Full body')}</span>
                <span class="pill pill-blue">{len(pose_data.get('rules',[]))} joint rules</span>
            </div>
        </div>""")

    with col_info:
        sc    = eval_res.overall_score
        color = score_color_class(sc)

        _h(f"""<div class="content-card" style="text-align:center;padding:22px;">
            <div class="score-ring-sub">Biomechanical Score</div>
            <div class="score-ring-num" style="color:{color};">{sc:.0f}<span class="score-ring-pct">%</span></div>
            <div class="score-ring-lbl" style="color:{color};">{eval_res.overall_status}</div>
        </div>""")

        conf_pct = min(conf * 100, 100.0)
        _h(f"""<div class="content-card">
            <div class="stat-card-label">Classifier Result</div>
            <div style="font-size:17px;font-weight:700;color:#111827;margin:4px 0;">{POSE_EMOJIS.get(det_pose,'🧘')} {det_pose}</div>
            <div style="font-size:11.5px;color:#9CA3AF;margin-bottom:4px;">Confidence: {conf_pct:.1f}%</div>
            <div class="progress-wrap">
                <div class="progress-fill" style="width:{conf_pct:.1f}%;background:#059669;height:7px;"></div>
            </div>
        </div>""")

        # All-pose confidence breakdown
        if all_scores:
            top5 = sorted(all_scores.items(), key=lambda x: -x[1])[:5]
            rows_html = ""
            for pose, s in top5:
                s_pct = s * 100
                c = score_color_class(s_pct)
                rows_html += f"""<div style="display:flex;align-items:center;gap:8px;margin:5px 0;">
                    <div style="font-size:11.5px;color:#374151;width:110px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{pose}</div>
                    <div style="flex:1;height:7px;background:#F3F4F6;border-radius:4px;overflow:hidden;">
                        <div style="width:{s_pct:.0f}%;height:100%;background:{c};border-radius:4px;"></div>
                    </div>
                    <div style="font-size:11.5px;font-weight:700;color:{c};width:34px;text-align:right;">{s_pct:.0f}%</div>
                </div>"""
            _h(f"""<div class="content-card">
                <div class="content-card-title" style="font-size:13px;margin-bottom:10px;">All-Pose Confidence</div>
                {rows_html}
            </div>""")

        _h('<div class="section-title">Joint Angle Analysis</div>')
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
        <div class="page-header-eyebrow">Media Analysis Hub</div>
        <h1 class="page-header-title">Upload & Analyze</h1>
        <p class="page-header-subtitle">Upload a photo or video clip for frame-by-frame biomechanical analysis and posture scoring.</p>
        <div class="feature-pills">
            <span class="feature-pill">JPG / PNG / MP4 / MOV</span>
            <span class="feature-pill feature-pill-blue">Frame-by-Frame</span>
            <span class="feature-pill feature-pill-purple">Score Timeline</span>
            <span class="feature-pill feature-pill-amber">Export Report</span>
        </div>
    </div>""")

    uploaded = st.file_uploader(
        "Drop your image (JPG / PNG) or video (MP4 / MOV / AVI) here",
        type=["jpg", "jpeg", "png", "mp4", "mov", "avi"]
    )

    if not uploaded:
        _h("""<div class="empty-state">
            <div class="empty-state-icon">📂</div>
            <div class="empty-state-title">No File Selected</div>
            <div class="empty-state-desc">Upload a photo or short video of your yoga practice to get a detailed biomechanical analysis report.</div>
        </div>""")
        return

    ext = uploaded.name.split(".")[-1].lower()

    # ── Image ─────────────────────────────────────────────────────────────────
    if ext in ["jpg", "jpeg", "png"]:
        pil_img = Image.open(uploaded)
        frame   = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        with st.spinner("Processing image…"):
            lms = detector.detect(frame)

        if lms:
            if landmark_filter: lms = landmark_filter.filter(lms)
            det_pose, conf, all_scores = classifier.classify(lms)
            active_pose = target_pose_name or det_pose
            eval_res    = corrector.evaluate_posture(active_pose, lms)
            ann = Visualizer.draw_skeleton(frame, lms, eval_res, draw_angles)
            if show_hud: ann = Visualizer.draw_hud(ann, det_pose, eval_res)

            c1, c2 = st.columns([3, 2], gap="large")
            with c1:
                st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_container_width=True,
                         caption=f"Analyzed: {uploaded.name}")
            with c2:
                sc    = eval_res.overall_score
                color = score_color_class(sc)
                _h(f"""<div class="content-card" style="text-align:center;padding:22px;">
                    <div class="score-ring-sub">Posture Score</div>
                    <div class="score-ring-num" style="color:{color};">{sc:.0f}<span class="score-ring-pct">%</span></div>
                    <div class="score-ring-lbl" style="color:{color};">{eval_res.overall_status}</div>
                </div>""")
                _h(f"""<div class="content-card">
                    <div class="stat-card-label">Detected Pose</div>
                    <div style="font-size:18px;font-weight:700;color:#111827;margin:4px 0;">{POSE_EMOJIS.get(det_pose,'🧘')} {det_pose}</div>
                    <div style="font-size:11.5px;color:#9CA3AF;">Confidence: {conf*100:.1f}%</div>
                </div>""")
                # Top-N breakdown
                if all_scores:
                    top3 = sorted(all_scores.items(), key=lambda x: -x[1])[:3]
                    rows = "".join(
                        f'<div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid #F3F4F6;">'
                        f'<span style="font-size:12px;color:#374151;">{p}</span>'
                        f'<span style="font-size:12px;font-weight:700;color:{score_color_class(s*100)};">{s*100:.0f}%</span>'
                        f'</div>'
                        for p, s in top3
                    )
                    _h(f"""<div class="content-card">
                        <div class="content-card-title" style="font-size:13px;margin-bottom:8px;">Top Candidates</div>
                        {rows}
                    </div>""")
                _h('<div class="section-title">Joint Angles</div>')
                _render_angles(eval_res)

            _h('<div class="section-title">Correction Guidance</div>')
            _render_feedback(eval_res)

            # Log
            st.session_state.session_history.append({
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "pose": active_pose, "score": sc,
                "status": eval_res.overall_status, "duration_s": 0.0,
            })
        else:
            st.warning("No human pose detected. Try a clearer full-body image in good lighting.")

    # ── Video ─────────────────────────────────────────────────────────────────
    else:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}")
        tfile.write(uploaded.read())
        tfile.close()
        uploaded.seek(0)
        st.video(uploaded)

        if st.button("🚀  Start Frame-by-Frame Analysis", type="primary"):
            cap    = cv2.VideoCapture(tfile.name)
            total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps_in = cap.get(cv2.CAP_PROP_FPS) or 30

            frame_slot  = st.empty()
            prog        = st.progress(0.0)
            status_txt  = st.empty()
            scores_hist: List[float] = []
            poses_seen:  Dict[str, int] = {}
            frame_scores: List[float] = []

            fi = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                fi += 1
                if fi % 3: continue  # analyze every 3rd frame for speed

                lms = detector.detect(frame)
                if lms:
                    if landmark_filter: lms = landmark_filter.filter(lms)
                    det_pose, conf, _ = classifier.classify(lms)
                    active_pose       = target_pose_name or det_pose
                    eval_res          = corrector.evaluate_posture(active_pose, lms)
                    scores_hist.append(eval_res.overall_score)
                    frame_scores.append(eval_res.overall_score)
                    poses_seen[active_pose] = poses_seen.get(active_pose, 0) + 1
                    frame = Visualizer.draw_skeleton(frame, lms, eval_res, draw_angles)
                    if show_hud: frame = Visualizer.draw_hud(frame, det_pose, eval_res)
                else:
                    frame_scores.append(None)

                frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                prog.progress(min(1.0, fi / max(total, 1)))
                status_txt.text(f"Analyzing frame {fi} / {total}")

            cap.release()
            prog.progress(1.0)
            status_txt.empty()

            if scores_hist:
                avg, hi, lo = np.mean(scores_hist), np.max(scores_hist), np.min(scores_hist)
                s1, s2, s3, s4 = st.columns(4)
                for col, lbl, val, color in [
                    (s1, "Average Score", f"{avg:.1f}%", score_color_class(avg)),
                    (s2, "Peak Score",    f"{hi:.0f}%",  "#059669"),
                    (s3, "Lowest Score",  f"{lo:.0f}%",  score_color_class(lo)),
                    (s4, "Frames Scored", f"{len(scores_hist)}", "#6B7280"),
                ]:
                    with col:
                        _h(f"""<div class="stat-card" style="text-align:center;">
                            <div class="stat-card-label" style="padding-right:0;">{lbl}</div>
                            <div style="font-size:26px;font-weight:800;color:{color};margin-top:6px;">{val}</div>
                        </div>""")

                _h('<div class="section-title">Score Timeline</div>')
                st.line_chart(scores_hist, height=160)

                # Dominant pose
                if poses_seen:
                    dominant = max(poses_seen, key=poses_seen.get)
                    _h(f"""<div class="content-card">
                        <div class="content-card-title" style="margin-bottom:8px;">Dominant Pose Detected</div>
                        <div style="font-size:18px;font-weight:700;color:#111827;">{POSE_EMOJIS.get(dominant,'🧘')} {dominant}</div>
                        <div style="font-size:12px;color:#9CA3AF;">{poses_seen[dominant]} frames out of {len(scores_hist)} analyzed</div>
                    </div>""")

                # Export
                report = (
                    f"=== YogaVision AI — Video Analysis Report ===\n"
                    f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                    f"File: {uploaded.name}\n"
                    f"Avg Score: {avg:.1f}%  |  Peak: {hi:.0f}%  |  Low: {lo:.0f}%\n"
                    f"Frames Analyzed: {len(scores_hist)}\n"
                    f"Poses: {poses_seen}\n"
                )
                st.download_button("📥  Export Analysis Report", report,
                                   f"yogavision_video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                                   "text/plain")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
def page_analytics():
    _h("""<div class="page-header">
        <div class="page-header-eyebrow">Progress Tracking</div>
        <h1 class="page-header-title">Analytics & Insights</h1>
        <p class="page-header-subtitle">Session trends, posture accuracy over time, pose-wise performance, and exportable reports.</p>
        <div class="feature-pills">
            <span class="feature-pill">Session History</span>
            <span class="feature-pill feature-pill-blue">7-Day Trend</span>
            <span class="feature-pill feature-pill-purple">Pose-Wise Accuracy</span>
            <span class="feature-pill feature-pill-amber">CSV Export</span>
        </div>
    </div>""")

    total_evals = len(st.session_state.session_history)
    avg_score   = np.mean([h["score"] for h in st.session_state.session_history]) if total_evals else 0.0
    best_hold   = st.session_state.best_hold_time
    best_score  = max((h["score"] for h in st.session_state.session_history), default=0.0)

    # ── KPI row ───────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    for col, lbl, val, icon_svg, bg, color in [
        (c1, "Poses Logged",   str(total_evals),    SVG_ICONS["sessions"], "#EFF6FF", "#3B82F6"),
        (c2, "Session Avg",    f"{avg_score:.1f}%", SVG_ICONS["accuracy"], "#ECFDF5", score_color_class(avg_score)),
        (c3, "Best Hold",      f"{best_hold:.1f}s", SVG_ICONS["duration"], "#F5F3FF", "#7C3AED"),
        (c4, "Best Score",     f"{best_score:.0f}%",SVG_ICONS["streak"],   "#FFFBEB", score_color_class(best_score)),
    ]:
        with col:
            _h(f"""<div class="stat-card" style="text-align:center;">
                <div style="width:36px;height:36px;border-radius:9px;background:{bg};
                    display:inline-flex;align-items:center;justify-content:center;margin-bottom:8px;">{icon_svg}</div>
                <div class="stat-card-label" style="padding-right:0;">{lbl}</div>
                <div style="font-size:26px;font-weight:800;color:{color};margin-top:4px;">{val}</div>
            </div>""")

    _h('<div class="spacer-md"></div>')

    # ── 7-day seeded trend + live overlay ────────────────────────────────────
    with st.container(border=True):
        _h("""<div class="content-card-header">
            <span class="content-card-title">7-Day Accuracy Trend</span>
            <span class="content-card-badge">Score %</span>
        </div>""")
        trend_base = {d: s for d, s in zip(WEEK_DAYS, WEEK_SCORES) if s > 0}
        # Overlay live session averages by day-of-week label
        today_lbl = WEEK_DAYS[datetime.now().weekday()]
        if st.session_state.session_history:
            live_avg = np.mean([h["score"] for h in st.session_state.session_history])
            trend_base[today_lbl] = round(live_avg, 1)
        st.line_chart(trend_base, height=180)

    _h('<div class="spacer-md"></div>')

    # ── Session history table ─────────────────────────────────────────────────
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
                    + "\n".join(
                        f"[{h['timestamp']}] {h['pose']} — {h['score']}% — {h['status']}"
                        for h in st.session_state.session_history
                    )
                )
                st.download_button(
                    "📥  Export Report", summary,
                    f"yogavision_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    "text/plain", use_container_width=True,
                )

        if st.session_state.session_history:
            st.dataframe(
                st.session_state.session_history,
                use_container_width=True, hide_index=True,
                column_config={
                    "score":      st.column_config.NumberColumn("Score (%)", format="%.0f"),
                    "duration_s": st.column_config.NumberColumn("Duration (s)", format="%.1f"),
                }
            )
        else:
            _h("""<div class="empty-state" style="padding:32px;">
                <div class="empty-state-icon">📊</div>
                <div class="empty-state-title">No Session Data Yet</div>
                <div class="empty-state-desc">Complete a snapshot or live stream session to populate your analytics.</div>
            </div>""")

    # ── Pose-wise accuracy ─────────────────────────────────────────────────────
    if st.session_state.session_history:
        _h('<div class="spacer-md"></div>')
        by_pose: Dict[str, List[float]] = {}
        for h in st.session_state.session_history:
            by_pose.setdefault(h["pose"], []).append(h["score"])
        bars_html = ""
        for pose, scs in sorted(by_pose.items(), key=lambda x: -np.mean(x[1])):
            avg_p = np.mean(scs)
            color = score_color_class(avg_p)
            emoji = POSE_EMOJIS.get(pose, "🧘")
            bars_html += f"""<div class="chart-bar-h">
                <div class="chart-bar-h-label">{emoji} {pose}</div>
                <div class="chart-bar-h-track">
                    <div class="chart-bar-h-fill" style="width:{avg_p}%;background:{color};"></div>
                </div>
                <div class="chart-bar-h-val" style="color:{color};">{avg_p:.0f}%</div>
            </div>"""
        _h(f"""<div class="content-card">
            <div class="content-card-header">
                <span class="content-card-title">Pose-Wise Performance (This Session)</span>
                <span class="content-card-badge">{len(by_pose)} poses</span>
            </div>
            {bars_html}
        </div>""")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: POSE LIBRARY
# ══════════════════════════════════════════════════════════════════════════════
def page_pose_library():
    _h("""<div class="page-header">
        <div class="page-header-eyebrow">Biomechanical Reference Guide</div>
        <h1 class="page-header-title">Yoga Pose Library</h1>
        <p class="page-header-subtitle">Detailed joint angle targets, benefits, difficulty ratings, and correction rules for all 10 supported asanas.</p>
        <div class="feature-pills">
            <span class="feature-pill">10 Asanas</span>
            <span class="feature-pill feature-pill-blue">Joint Angle Rules</span>
            <span class="feature-pill feature-pill-purple">Search & Filter</span>
            <span class="feature-pill feature-pill-amber">Difficulty Levels</span>
        </div>
    </div>""")

    # ── Search + filter ────────────────────────────────────────────────────────
    sc1, sc2, sc3 = st.columns([3, 1, 1])
    with sc1:
        search = st.text_input("Search Poses", placeholder="Search by name, description, difficulty…")
    with sc2:
        diff_filter = st.selectbox("Difficulty", ["All", "Beginner", "Intermediate"])
    with sc3:
        sort_by = st.selectbox("Sort By", ["Name", "Difficulty"])

    _h('<div class="spacer-md"></div>')

    # ── Filter & sort ──────────────────────────────────────────────────────────
    filtered: Dict[str, Any] = {}
    for name, data in YOGA_POSES.items():
        q = search.lower().strip()
        if q and q not in name.lower() \
              and q not in data.get("description","").lower() \
              and q not in data.get("difficulty","").lower() \
              and q not in POSE_TARGETS.get(name,"").lower():
            continue
        if diff_filter != "All" and diff_filter.lower() not in data.get("difficulty","").lower():
            continue
        filtered[name] = data

    if sort_by == "Difficulty":
        order = {"Beginner": 0, "Beginner - Intermediate": 1, "Beginner (Restorative)": 1, "Intermediate": 2}
        filtered = dict(sorted(filtered.items(), key=lambda x: order.get(x[1].get("difficulty",""), 3)))

    if not filtered:
        _h("""<div class="empty-state">
            <div class="empty-state-icon">🔍</div>
            <div class="empty-state-title">No Poses Found</div>
            <div class="empty-state-desc">Try a different search term or clear the filter.</div>
        </div>""")
        return

    _h(f'<div style="font-size:12px;color:#9CA3AF;margin-bottom:12px;">{len(filtered)} of {len(YOGA_POSES)} poses shown</div>')

    items = list(filtered.items())
    rows  = [items[i:i+3] for i in range(0, len(items), 3)]
    for row in rows:
        cols = st.columns(3)
        for col, (name, data) in zip(cols, row):
            with col:
                emoji   = POSE_EMOJIS.get(name, "🧘")
                diff    = data.get("difficulty", "Beginner")
                p_cls   = DIFFICULTY_COLORS.get(diff, "pill-gray")
                targets = POSE_TARGETS.get(name, "Full body")
                benefits= POSE_BENEFITS.get(name, "")
                rule_cnt = len(data.get("rules", []))
                eng_name = data['name'].split('(')[0].strip()
                sanskrit = ""
                if '(' in data['name']:
                    sanskrit = data['name'].split('(')[-1].replace(')', '').strip()

                _h(f"""<div class="pose-card">
                    <div class="pose-card-img" style="font-size:48px;">{emoji}</div>
                    <div class="pose-card-body">
                        <div class="pose-card-name">{eng_name}</div>
                        <div class="pose-card-sanskrit">{sanskrit}</div>
                        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
                            <span class="pill {p_cls}">{diff}</span>
                            <span class="pill pill-blue">{rule_cnt} rules</span>
                        </div>
                        <div class="pose-card-desc" style="margin-bottom:6px;">{data.get('description','')[:85]}…</div>
                        <div style="font-size:11px;color:#059669;font-weight:600;">Target: {targets}</div>
                    </div>
                </div>""")

                with st.expander(f"Joint angle rules & benefits →"):
                    if benefits:
                        st.markdown(f"**Benefits:** {benefits}")
                    rules_data = [
                        {
                            "Joint":       r.joint_name,
                            "Target Range": f"{r.min_angle:.0f}° – {r.max_angle:.0f}°",
                            "If too low":   r.feedback_too_low,
                            "If too high":  r.feedback_too_high,
                        }
                        for r in data.get("rules", [])
                    ]
                    if rules_data:
                        st.dataframe(rules_data, use_container_width=True, hide_index=True)

        _h('<div class="spacer-md"></div>')


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SETTINGS
# ══════════════════════════════════════════════════════════════════════════════
def page_settings():
    _h("""<div class="page-header">
        <div class="page-header-eyebrow">System Configuration</div>
        <h1 class="page-header-title">Platform Settings</h1>
        <p class="page-header-subtitle">Configure your profile, MediaPipe AI engine parameters, visual overlays, voice coaching, and session data.</p>
        <div class="feature-pills">
            <span class="feature-pill">Profile &amp; Goals</span>
            <span class="feature-pill feature-pill-blue">MediaPipe Engine</span>
            <span class="feature-pill feature-pill-purple">Appearance</span>
            <span class="feature-pill feature-pill-amber">Data Export</span>
        </div>
    </div>""")

    col_left, col_right = st.columns(2, gap="large")

    # ── Profile & Goals ────────────────────────────────────────────────────────
    with col_left:
        with st.container(border=True):
            _h("""<div class="content-card-header">
                <span class="content-card-title">User Profile &amp; Practice Goals</span>
                <span class="content-card-badge">Account</span>
            </div>
            <p class="settings-section-desc">Personalize your display profile and daily practice targets.</p>""")
            st.text_input(
                "Display Name",
                value=st.session_state.user_name,
                key="set_user_name",
                on_change=_sync_cfg, args=("user_name", "set_user_name"),
            )
            lvl_opts = ["Beginner", "Intermediate", "Advanced"]
            lvl_idx = lvl_opts.index(st.session_state.user_level) if st.session_state.user_level in lvl_opts else 1
            st.selectbox(
                "Experience Level",
                lvl_opts,
                index=lvl_idx,
                key="set_user_level",
                on_change=_sync_cfg, args=("user_level", "set_user_level"),
            )
            st.number_input(
                "Daily Practice Goal (minutes)",
                min_value=5, max_value=180,
                value=int(st.session_state.daily_goal_min), step=5,
                key="set_daily_goal",
                on_change=_sync_cfg, args=("daily_goal_min", "set_daily_goal"),
            )

        _h('<div class="spacer-md"></div>')

        # ── Appearance & Coaching ──────────────────────────────────────────────
        with st.container(border=True):
            _h("""<div class="content-card-header">
                <span class="content-card-title">Appearance &amp; Coaching Feedback</span>
                <span class="content-card-badge">UI / Audio</span>
            </div>
            <p class="settings-section-desc">Customize theme, skeleton overlays, and hands-free audio cues.</p>""")
            theme_choice = st.radio(
                "Interface Theme",
                ["Light Mode", "Dark Mode"],
                index=1 if st.session_state.dark_mode else 0,
                horizontal=True,
                key="set_theme_radio",
            )
            if (theme_choice == "Dark Mode") != st.session_state.dark_mode:
                st.session_state.dark_mode = (theme_choice == "Dark Mode")
                st.rerun()

            st.checkbox(
                "Show Joint Angle Badges",
                value=st.session_state.cfg_draw_angles,
                key="set_draw_angles",
                on_change=_sync_cfg, args=("cfg_draw_angles", "set_draw_angles"),
            )
            st.checkbox(
                "Show Glass HUD Overlay",
                value=st.session_state.cfg_show_hud,
                key="set_show_hud",
                on_change=_sync_cfg, args=("cfg_show_hud", "set_show_hud"),
            )
            st.checkbox(
                "Enable Hands-Free Voice Coach",
                value=st.session_state.cfg_enable_voice,
                key="set_enable_voice",
                on_change=_sync_cfg, args=("cfg_enable_voice", "set_enable_voice"),
            )
            st.slider(
                "Voice Coaching Cooldown (seconds)",
                min_value=2.0, max_value=10.0,
                value=float(st.session_state.cfg_voice_cooldown), step=0.5,
                key="set_voice_cooldown",
                on_change=_sync_cfg, args=("cfg_voice_cooldown", "set_voice_cooldown"),
            )

    # ── AI & Computer Vision Engine ────────────────────────────────────────────
    with col_right:
        with st.container(border=True):
            _h("""<div class="content-card-header">
                <span class="content-card-title">AI &amp; Computer Vision Engine</span>
                <span class="content-card-badge">MediaPipe</span>
            </div>
            <p class="settings-section-desc">Tune landmark detection complexity, temporal filtering, and scoring thresholds.</p>""")
            comp_opts = ["full", "lite"]
            comp_idx = comp_opts.index(st.session_state.cfg_model_complexity) if st.session_state.cfg_model_complexity in comp_opts else 0
            st.selectbox(
                "MediaPipe Model Complexity",
                comp_opts,
                index=comp_idx,
                key="set_model_complexity",
                on_change=_sync_cfg, args=("cfg_model_complexity", "set_model_complexity"),
                help="'full' = higher 33-landmark precision; 'lite' = higher FPS on lower-power CPUs.",
            )
            pose_opts = ["Auto-Detect Pose"] + list(YOGA_POSES.keys())
            pose_idx = pose_opts.index(st.session_state.cfg_target_pose) if st.session_state.cfg_target_pose in pose_opts else 0
            st.selectbox(
                "Default Target Pose Guidance",
                pose_opts,
                index=pose_idx,
                key="set_target_pose",
                on_change=_sync_cfg, args=("cfg_target_pose", "set_target_pose"),
            )
            st.checkbox(
                "Landmark Temporal Smoothing (EMA)",
                value=st.session_state.cfg_use_smoothing,
                key="set_use_smoothing",
                on_change=_sync_cfg, args=("cfg_use_smoothing", "set_use_smoothing"),
            )
            st.slider(
                "EMA Smoothing Factor (alpha)",
                min_value=0.30, max_value=0.90,
                value=float(st.session_state.cfg_ema_alpha), step=0.05,
                key="set_ema_alpha",
                on_change=_sync_cfg, args=("cfg_ema_alpha", "set_ema_alpha"),
                help="Lower values = smoother landmarks; higher values = faster response.",
            )
            st.slider(
                "Correct Posture Threshold (%)",
                min_value=60, max_value=95,
                value=int(st.session_state.cfg_threshold), step=5,
                key="set_threshold",
                on_change=_sync_cfg, args=("cfg_threshold", "set_threshold"),
            )
            st.number_input(
                "Hold Duration Goal (seconds)",
                min_value=5, max_value=120,
                value=int(st.session_state.cfg_hold_goal), step=5,
                key="set_hold_goal",
                on_change=_sync_cfg, args=("cfg_hold_goal", "set_hold_goal"),
            )

        _h('<div class="spacer-md"></div>')

        # ── Data & Session Management ──────────────────────────────────────────
        with st.container(border=True):
            _h("""<div class="content-card-header">
                <span class="content-card-title">Data &amp; Session Management</span>
                <span class="content-card-badge">Storage</span>
            </div>
            <p class="settings-section-desc">Export your workout logs or reset local application state.</p>""")
            history_count = len(st.session_state.session_history)
            st.caption(f"Logged poses in current session: **{history_count}** · Best hold: **{st.session_state.best_hold_time:.1f}s**")

            d1, d2 = st.columns(2)
            with d1:
                export_json = json.dumps({
                    "user": st.session_state.user_name,
                    "level": st.session_state.user_level,
                    "best_hold_time": st.session_state.best_hold_time,
                    "session_history": st.session_state.session_history,
                }, indent=2)
                st.download_button(
                    "Export Session JSON",
                    data=export_json,
                    file_name=f"yogavision_session_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with d2:
                if st.button("Clear Session History", type="secondary", use_container_width=True):
                    st.session_state.session_history = []
                    st.session_state.best_hold_time = 0.0
                    st.session_state.total_reps = 0
                    st.success("Session history cleared.")
                    st.rerun()

            if st.button("Reset All Settings to Defaults", type="secondary", use_container_width=True):
                for key in [
                    "cfg_model_complexity", "cfg_draw_angles", "cfg_show_hud",
                    "cfg_use_smoothing", "cfg_ema_alpha", "cfg_enable_voice",
                    "cfg_voice_cooldown", "cfg_threshold", "cfg_hold_goal",
                    "cfg_target_pose", "user_name", "user_level", "daily_goal_min",
                ]:
                    st.session_state[key] = defaults[key]
                st.success("All settings restored to defaults.")
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# SHARED COMPONENT RENDERERS
# ══════════════════════════════════════════════════════════════════════════════
def _render_feedback(eval_res: Any):
    if not eval_res or not eval_res.feedback_summary:
        _h('<div class="feedback-good"><strong>Optimal:</strong> All joint angles are within target ranges. Great form!</div>')
        return
    for fb in eval_res.feedback_summary:
        clean = fb.replace("✓","").replace("⚠️","").replace("❌","").strip()
        if "✓" in fb or "Good" in fb or "Outstanding" in fb or "maintained" in fb.lower():
            _h(f'<div class="feedback-good"><strong>Optimal:</strong> {clean}</div>')
        elif "slightly" in fb or "⚠️" in fb or "under-flexed" in fb or "ease" in fb.lower():
            _h(f'<div class="feedback-warn"><strong>Adjust:</strong> {clean}</div>')
        else:
            _h(f'<div class="feedback-err"><strong>Correction required:</strong> {clean}</div>')


def _render_angles(eval_res: Any):
    if not eval_res or not eval_res.joint_evaluations:
        return
    rows_html = ""
    for j in eval_res.joint_evaluations:
        ok    = j.is_correct
        color = score_color_class(100 if ok else (50 if j.status == "NEEDS_IMPROVEMENT" else 0))
        indicator = "●" if ok else ("◑" if j.status == "NEEDS_IMPROVEMENT" else "○")
        rows_html += f"""<div class="joint-row">
            <div style="color:{color};font-size:13px;flex-shrink:0;">{indicator}</div>
            <div class="joint-name">{j.joint_name}</div>
            <div class="joint-angle" style="color:{color};">{j.measured_angle:.0f}°</div>
            <div class="joint-range">{j.target_min:.0f}°–{j.target_max:.0f}°</div>
        </div>"""
    _h(f'<div class="content-card" style="padding:12px 16px;">{rows_html}</div>')


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRYPOINT
# ══════════════════════════════════════════════════════════════════════════════
def main():
    model_complexity, draw_angles, show_hud, use_smoothing, \
        enable_voice, threshold, hold_goal, target_pose = render_sidebar()

    render_top_header()

    detector        = get_detector(model_complexity)
    classifier      = get_classifier()
    corrector       = get_corrector()
    landmark_filter = TemporalLandmarkFilter(alpha=float(st.session_state.cfg_ema_alpha)) if use_smoothing else None

    page = st.session_state.active_page
    if page == "Dashboard":
        page_dashboard()
    elif page == "Live Detection":
        page_live_detection(detector, classifier, corrector, landmark_filter,
                            draw_angles, show_hud, enable_voice, threshold,
                            hold_goal, target_pose)
    elif page == "Pose Studio":
        page_pose_studio(classifier, corrector, draw_angles, show_hud, target_pose)
    elif page == "Upload & Analyze":
        page_upload(detector, classifier, corrector, landmark_filter,
                    draw_angles, show_hud, target_pose)
    elif page == "Analytics":
        page_analytics()
    elif page == "Pose Library":
        page_pose_library()
    elif page == "Settings":
        page_settings()

    render_footer()


if __name__ == "__main__":
    main()
