"""
Real-Time Yoga Posture Detection & Biomechanical Correction System
Streamlit Web Application - High-Accuracy Professional Fitness AI Edition
Featuring:
- 10 Asanas (Tadasana, Tree Pose, Warrior II, Warrior I, Triangle, Downward Dog, Cobra, Chair, Plank, Child's Pose)
- Real-Time Pose Hold Timer & Repetitions Tracker
- Hands-Free Voice Guidance (Web Speech Audio Coach)
- Biomechanical Joint Angle Telemetry & Delta Gauges
- Temporal Landmark Smoothing Filter (EMA Jitter Reduction)
- Session Workout Analytics & Downloadable Performance Report
"""
import os
import sys
import time
import json
import tempfile
from datetime import datetime
from typing import Any, Optional, Dict, List, Tuple
import cv2
import numpy as np
import streamlit as st
from PIL import Image

# Ensure project root is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import importlib
try:
    import src.pose_detector
    importlib.reload(src.pose_detector)
    from src.pose_detector import PoseDetector, TemporalLandmarkFilter
except Exception:
    try:
        from src.pose_detector import PoseDetector, TemporalLandmarkFilter
    except Exception:
        from src.pose_detector import PoseDetector
        class TemporalLandmarkFilter:
            def __init__(self, alpha: float = 0.65):
                self.alpha = alpha
                self.prev_landmarks = None
            def filter(self, landmarks):
                if not landmarks:
                    self.prev_landmarks = None
                    return None
                if not self.prev_landmarks or len(self.prev_landmarks) != len(landmarks):
                    self.prev_landmarks = [dict(lm) for lm in landmarks]
                    return landmarks
                smoothed = []
                for curr, prev in zip(landmarks, self.prev_landmarks):
                    s_lm = {
                        "x": self.alpha * curr["x"] + (1 - self.alpha) * prev["x"],
                        "y": self.alpha * curr["y"] + (1 - self.alpha) * prev["y"],
                        "z": self.alpha * curr["z"] + (1 - self.alpha) * prev["z"],
                        "visibility": curr.get("visibility", 1.0),
                        "presence": curr.get("presence", 1.0),
                    }
                    smoothed.append(s_lm)
                self.prev_landmarks = smoothed
                return smoothed
            def reset(self):
                self.prev_landmarks = None

from src.angle_calculator import AngleCalculator
from src.classifier import YogaPoseClassifier
from src.corrector import PostureCorrector
from src.visualizer import Visualizer
from src.sample_generator import SamplePoseGenerator
from src.config import (
    YOGA_POSES,
    COLOR_CORRECT,
    COLOR_WARNING,
    COLOR_INCORRECT
)

# -----------------------------------------------------------------------------
# Streamlit Page Config & Theme
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Yoga Posture AI | Smart Biomechanical Coach",
    page_icon="🧘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-End Cyberpunk / Dark Glassmorphism CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    code, pre, .mono-font {
        font-family: 'JetBrains Mono', monospace;
    }

    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #10b981 0%, #06b6d4 50%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.02em;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        color: #94a3b8;
        font-size: 1.0rem;
        font-weight: 400;
        margin-bottom: 1.4rem;
    }

    .tag-badge {
        display: inline-block;
        padding: 3px 10px;
        font-size: 0.75rem;
        font-weight: 600;
        border-radius: 9999px;
        background: rgba(16, 185, 129, 0.12);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.25);
        margin-right: 6px;
    }

    .metric-card {
        background: linear-gradient(145deg, #1e293b, #0f172a);
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        border: 1px solid rgba(148, 163, 184, 0.15);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.2);
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        border-color: rgba(16, 185, 129, 0.4);
    }
    .metric-label {
        color: #94a3b8;
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-val {
        font-size: 1.85rem;
        font-weight: 800;
        margin-top: 0.25rem;
        letter-spacing: -0.02em;
    }
    .metric-sub {
        font-size: 0.82rem;
        font-weight: 500;
        margin-top: 0.2rem;
    }

    .feedback-box-good {
        background: rgba(16, 185, 129, 0.10);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-left: 5px solid #10b981;
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 8px;
        color: #e2e8f0;
    }
    .feedback-box-warn {
        background: rgba(245, 158, 11, 0.10);
        border: 1px solid rgba(245, 158, 11, 0.3);
        border-left: 5px solid #f59e0b;
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 8px;
        color: #e2e8f0;
    }
    .feedback-box-err {
        background: rgba(239, 68, 68, 0.10);
        border: 1px solid rgba(239, 68, 68, 0.3);
        border-left: 5px solid #ef4444;
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 8px;
        color: #e2e8f0;
    }

    .gauge-container {
        background: #1e293b;
        border-radius: 8px;
        padding: 8px 12px;
        margin-bottom: 6px;
        border: 1px solid #334155;
    }
    .gauge-bar-bg {
        width: 100%;
        height: 8px;
        background: #334155;
        border-radius: 4px;
        overflow: hidden;
        margin-top: 4px;
        position: relative;
    }
    .gauge-bar-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 0.3s ease;
    }

    .hold-timer-active {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.2), rgba(6, 182, 212, 0.2));
        border: 2px solid #10b981;
        animation: pulse 2s infinite;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Cached Singletons
# -----------------------------------------------------------------------------
@st.cache_resource
def get_detector(complexity: str):
    return PoseDetector(model_complexity=complexity)

@st.cache_resource
def get_classifier():
    return YogaPoseClassifier()

@st.cache_resource
def get_corrector():
    return PostureCorrector()

# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
if "session_history" not in st.session_state:
    st.session_state.session_history = []
if "best_hold_time" not in st.session_state:
    st.session_state.best_hold_time = 0.0
if "last_spoken_text" not in st.session_state:
    st.session_state.last_spoken_text = ""
if "last_spoken_time" not in st.session_state:
    st.session_state.last_spoken_time = 0.0


# -----------------------------------------------------------------------------
# Audio Guidance Helper (Web Speech API)
# -----------------------------------------------------------------------------
def trigger_voice_coach(text: str, cooldown: float = 3.5):
    """Speaks feedback aloud using the browser's native Web Speech API with throttle cooldown."""
    curr_time = time.time()
    if text and (curr_time - st.session_state.last_spoken_time > cooldown):
        if text != st.session_state.last_spoken_text:
            st.session_state.last_spoken_text = text
            st.session_state.last_spoken_time = curr_time
            clean_text = text.replace("✓", "").replace("⚠️", "").replace("❌", "").replace("•", "").strip()
            # Clean prompt for speech
            safe_text = json.dumps(clean_text)
            st.markdown(f"""
            <script>
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
                let utterance = new SpeechSynthesisUtterance({safe_text});
                utterance.rate = 1.05;
                utterance.pitch = 1.0;
                window.speechSynthesis.speak(utterance);
            }}
            </script>
            """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Main Application
# -----------------------------------------------------------------------------
def main():
    st.markdown('<div class="main-title">🧘 Real-Time Yoga Posture Detection & Biomechanical Correction</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="sub-title">
        <span class="tag-badge">MediaPipe 33-Landmarks</span>
        <span class="tag-badge">10 Supported Asanas</span>
        <span class="tag-badge">Sub-Degree Kinematics</span>
        <span class="tag-badge">Live Hold Timer</span>
        <span class="tag-badge">Hands-Free Voice Coach</span>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar Navigation & Settings
    st.sidebar.header("⚙️ System Configuration")

    mode = st.sidebar.radio(
        "Navigation Mode:",
        [
            "🧪 Interactive Pose Studio (10 Poses)",
            "📷 Live Webcam Vision Coach",
            "📁 Media Analysis Hub (Video / Image)",
            "📖 Biomechanical Yoga Library (10 Poses)",
            "📊 Workout Analytics & Export"
        ],
        index=0
    )

    pose_selection = st.sidebar.selectbox(
        "Target Pose Guidance:",
        ["Auto-Detect Pose"] + list(YOGA_POSES.keys()),
        index=0,
        help="Select a specific pose to enforce rules, or leave on Auto-Detect to classify automatically."
    )
    target_pose_name = None if pose_selection == "Auto-Detect Pose" else pose_selection

    model_complexity = st.sidebar.selectbox(
        "MediaPipe Model Complexity:",
        ["full", "lite"],
        index=0,
        help="'full' delivers highest keypoint precision; 'lite' provides ultra-fast FPS for low-power devices."
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("🎛️ Vision & Feedback Options")
    draw_angles = st.sidebar.checkbox("Show Joint Angle Badges", value=True)
    show_hud = st.sidebar.checkbox("Show Glass HUD Overlay", value=True)
    use_smoothing = st.sidebar.checkbox("Landmark Temporal Smoothing (EMA)", value=True, help="Eliminates video landmark jitter to stabilize angle metrics.")
    enable_voice = st.sidebar.checkbox("Enable Hands-Free Voice Coach 🔊", value=False, help="Speaks real-time alignment corrections aloud via browser Web Speech API.")
    target_score_threshold = st.sidebar.slider("Correct Posture Threshold (%)", min_value=60, max_value=95, value=75, step=5)

    detector = get_detector(model_complexity)
    classifier = get_classifier()
    corrector = get_corrector()
    landmark_filter = TemporalLandmarkFilter(alpha=0.65) if use_smoothing else None

    # =========================================================================
    # MODE 1: Interactive Pose Studio (10 Poses)
    # =========================================================================
    if mode == "🧪 Interactive Pose Studio (10 Poses)":
        st.subheader("🧪 Interactive Pose Studio & Biomechanical Sandbox")
        st.caption("Inspect and validate all 10 supported yoga postures with both anatomically aligned correct form and common beginner compensation patterns.")

        col_cfg1, col_cfg2 = st.columns([2, 1])
        with col_cfg1:
            demo_pose = st.selectbox("Select Target Asana:", list(YOGA_POSES.keys()), index=0)
        with col_cfg2:
            pose_condition = st.radio("Posture Condition:", ["Correct Form ✓", "Common Deviations / Faults ⚠️"], horizontal=True)

        is_correct = (pose_condition == "Correct Form ✓")

        # 10 Pose Generator mapping
        gen_map = {
            "Tadasana": SamplePoseGenerator.generate_tadasana,
            "Tree Pose": SamplePoseGenerator.generate_tree_pose,
            "Warrior II": SamplePoseGenerator.generate_warrior_ii,
            "Warrior I": SamplePoseGenerator.generate_warrior_i,
            "Triangle Pose": SamplePoseGenerator.generate_triangle_pose,
            "Downward Dog": SamplePoseGenerator.generate_downward_dog,
            "Cobra Pose": SamplePoseGenerator.generate_cobra_pose,
            "Chair Pose": SamplePoseGenerator.generate_chair_pose,
            "Plank Pose": SamplePoseGenerator.generate_plank_pose,
            "Child's Pose": SamplePoseGenerator.generate_childs_pose,
        }

        lms = gen_map[demo_pose](correct=is_correct)
        detected_pose, conf, scores = classifier.classify(lms)
        active_pose = target_pose_name if target_pose_name else detected_pose
        eval_res = corrector.evaluate_posture(active_pose, lms)

        # Render annotated frame
        canvas = SamplePoseGenerator.render_pose_frame(lms, width=760, height=540)
        canvas = Visualizer.draw_skeleton(canvas, lms, eval_res, draw_angles=draw_angles)
        if show_hud:
            canvas = Visualizer.draw_hud(canvas, f"{detected_pose} ({int(conf * 100)}%)", eval_res, fps=60.0)

        col_view, col_stats = st.columns([3, 2])

        with col_view:
            st.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), caption=f"Biomechanical Skeleton: {demo_pose} ({pose_condition})", use_container_width=True)

        with col_stats:
            render_dashboard_metrics(detected_pose, conf, eval_res)
            render_joint_angle_gauges(eval_res)

        st.markdown("---")
        render_feedback_cards(eval_res)

        if enable_voice and eval_res.feedback_summary:
            trigger_voice_coach(eval_res.feedback_summary[0])

    # =========================================================================
    # MODE 2: Live Webcam Vision Coach
    # =========================================================================
    elif mode == "📷 Live Webcam Vision Coach":
        st.subheader("📷 Live Webcam Vision Coach & Pose Hold Tracker")
        st.caption("Engage in live yoga practice with real-time pose classification, form evaluation, posture hold timing, and audible voice coaching.")

        tab_cam1, tab_cam2 = st.tabs(["📸 High-Res Snapshot Check", "🎥 Continuous Live Stream & Hold Tracker"])

        with tab_cam1:
            st.caption("Capture a still photo for instant sub-degree joint angle breakdown and corrective guidance.")
            camera_img = st.camera_input("Take a photo in your yoga pose")

            if camera_img is not None:
                pil_image = Image.open(camera_img)
                frame = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

                with st.spinner("Analyzing posture with MediaPipe..."):
                    lms = detector.detect(frame)

                if lms:
                    detected_pose, conf, scores = classifier.classify(lms)
                    active_pose = target_pose_name if target_pose_name else detected_pose
                    eval_res = corrector.evaluate_posture(active_pose, lms)

                    annotated = Visualizer.draw_skeleton(frame, lms, eval_res, draw_angles=draw_angles)
                    if show_hud:
                        annotated = Visualizer.draw_hud(annotated, f"{detected_pose}", eval_res)

                    col_img, col_metrics = st.columns([3, 2])
                    with col_img:
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Analyzed Snapshot: {active_pose}", use_container_width=True)
                    with col_metrics:
                        render_dashboard_metrics(detected_pose, conf, eval_res)
                        render_joint_angle_gauges(eval_res)

                    render_feedback_cards(eval_res)

                    # Log to session
                    st.session_state.session_history.append({
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "pose": active_pose,
                        "score": eval_res.overall_score,
                        "status": eval_res.overall_status,
                        "duration_s": 0.0
                    })

                    if enable_voice and eval_res.feedback_summary:
                        trigger_voice_coach(eval_res.feedback_summary[0])
                else:
                    st.warning("⚠️ No person detected in camera view. Ensure your full body is visible and well lit.")

        with tab_cam2:
            st.info("Continuous live stream with automatic pose hold duration tracker. Click Start to begin.")
            col_ctrl1, col_ctrl2 = st.columns([1, 1])
            with col_ctrl1:
                run_live = st.checkbox("🟢 Start Live Video Stream", value=False)
            with col_ctrl2:
                target_hold_goal = st.number_input("Target Hold Time (seconds):", min_value=5, max_value=120, value=15, step=5)

            frame_slot = st.empty()
            metric_slot = st.empty()
            feedback_slot = st.empty()

            if run_live:
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    st.error("❌ Unable to access webcam (device index 0). Please check camera privacy permissions.")
                else:
                    prev_t = time.time()
                    hold_start_t = None
                    current_hold_s = 0.0
                    last_logged_pose = None

                    while run_live:
                        ret, frame = cap.read()
                        if not ret:
                            st.warning("Webcam frame capture failed.")
                            break

                        curr_t = time.time()
                        fps = 1.0 / max(curr_t - prev_t, 1e-4)
                        prev_t = curr_t

                        lms = detector.detect(frame)
                        eval_res = None
                        detected_pose = "Scanning..."
                        conf = 0.0

                        if lms:
                            if landmark_filter:
                                lms = landmark_filter.filter(lms)

                            detected_pose, conf, _ = classifier.classify(lms)
                            active_pose = target_pose_name if target_pose_name else detected_pose
                            eval_res = corrector.evaluate_posture(active_pose, lms)
                            frame = Visualizer.draw_skeleton(frame, lms, eval_res, draw_angles=draw_angles)

                            # Pose Hold Timer Logic
                            if eval_res.overall_score >= target_score_threshold:
                                if hold_start_t is None:
                                    hold_start_t = curr_t
                                current_hold_s = curr_t - hold_start_t
                                if current_hold_s > st.session_state.best_hold_time:
                                    st.session_state.best_hold_time = current_hold_s

                                # Voice coach celebration on goal
                                if enable_voice and int(current_hold_s) == target_hold_goal:
                                    trigger_voice_coach(f"Target hold goal of {target_hold_goal} seconds completed! Excellent form.")
                            else:
                                hold_start_t = None
                                current_hold_s = 0.0
                                if enable_voice and eval_res.feedback_summary:
                                    trigger_voice_coach(eval_res.feedback_summary[0])

                        if show_hud:
                            frame = Visualizer.draw_hud(frame, detected_pose, eval_res, fps=fps)

                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        frame_slot.image(frame_rgb, use_container_width=True)

                        if eval_res:
                            with metric_slot.container():
                                col_a, col_b, col_c, col_d = st.columns(4)
                                col_a.metric("Active Pose", active_pose)
                                col_b.metric("Posture Score", f"{eval_res.overall_score:.0f}%")
                                col_c.metric("Hold Duration", f"{current_hold_s:.1f}s / {target_hold_goal}s")
                                col_d.metric("Status", eval_res.overall_status)

                            with feedback_slot.container():
                                if eval_res.feedback_summary:
                                    top_cues = eval_res.feedback_summary[:2]
                                    cue_text = " • ".join(top_cues)
                                    st.info(f"💡 **Guidance:** {cue_text}")

                    cap.release()

    # =========================================================================
    # MODE 3: Media Analysis Hub (Video / Image)
    # =========================================================================
    elif mode == "📁 Media Analysis Hub (Video / Image)":
        st.subheader("📁 Upload Media for In-Depth Posture Analysis")
        uploaded_file = st.file_uploader(
            "Upload an image (JPG, PNG) or video clip (MP4, MOV, AVI):",
            type=["jpg", "jpeg", "png", "mp4", "mov", "avi"]
        )

        if uploaded_file is not None:
            file_ext = uploaded_file.name.split(".")[-1].lower()

            if file_ext in ["jpg", "jpeg", "png"]:
                pil_image = Image.open(uploaded_file)
                frame = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

                with st.spinner("Processing image through MediaPipe & biomechanical kinematic model..."):
                    lms = detector.detect(frame)

                if lms:
                    detected_pose, conf, scores = classifier.classify(lms)
                    active_pose = target_pose_name if target_pose_name else detected_pose
                    eval_res = corrector.evaluate_posture(active_pose, lms)

                    annotated = Visualizer.draw_skeleton(frame, lms, eval_res, draw_angles=draw_angles)
                    if show_hud:
                        annotated = Visualizer.draw_hud(annotated, detected_pose, eval_res)

                    col1, col2 = st.columns([3, 2])
                    with col1:
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Analyzed {uploaded_file.name}", use_container_width=True)
                    with col2:
                        render_dashboard_metrics(detected_pose, conf, eval_res)
                        render_joint_angle_gauges(eval_res)

                    render_feedback_cards(eval_res)
                else:
                    st.warning("No human pose detected in uploaded image.")

            else:
                # Video processing
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}")
                tfile.write(uploaded_file.read())
                video_path = tfile.name

                st.video(uploaded_file)
                if st.button("🚀 Run Frame-by-Frame Kinematic Analysis"):
                    cap = cv2.VideoCapture(video_path)
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    st_frame_slot = st.empty()
                    prog_bar = st.progress(0.0)
                    status_text = st.empty()

                    frame_idx = 0
                    scores_history = []
                    poses_detected = {}

                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break

                        frame_idx += 1
                        if frame_idx % 2 != 0:
                            continue

                        lms = detector.detect(frame)
                        eval_res = None
                        detected_pose = "Analyzing..."
                        if lms:
                            if landmark_filter:
                                lms = landmark_filter.filter(lms)
                            detected_pose, conf, _ = classifier.classify(lms)
                            active_pose = target_pose_name if target_pose_name else detected_pose
                            eval_res = corrector.evaluate_posture(active_pose, lms)
                            scores_history.append(eval_res.overall_score)
                            poses_detected[active_pose] = poses_detected.get(active_pose, 0) + 1
                            frame = Visualizer.draw_skeleton(frame, lms, eval_res, draw_angles=draw_angles)

                        if show_hud:
                            frame = Visualizer.draw_hud(frame, detected_pose, eval_res)

                        st_frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                        prog_bar.progress(min(1.0, frame_idx / max(total_frames, 1)))
                        status_text.text(f"Processed frame {frame_idx}/{total_frames}...")

                    cap.release()
                    if scores_history:
                        avg_s = np.mean(scores_history)
                        max_s = np.max(scores_history)
                        min_s = np.min(scores_history)
                        st.success(f"Video analysis complete! Average Score: {avg_s:.1f}% • Peak Score: {max_s:.1f}% • Min Score: {min_s:.1f}%")
                        st.line_chart(scores_history)

    # =========================================================================
    # MODE 4: Biomechanical Yoga Library (10 Poses)
    # =========================================================================
    elif mode == "📖 Biomechanical Yoga Library (10 Poses)":
        st.subheader("📖 10 Target Yoga Asanas - Biomechanical & Anatomical Reference")
        st.caption("Exhaustive anatomical criteria, joint degree intervals, physiological benefits, and common compensation mechanisms for all 10 evaluated poses.")

        for p_name, p_data in YOGA_POSES.items():
            with st.expander(f"🧘 {p_data['name']} ({p_data.get('difficulty', 'Beginner')})", expanded=False):
                col_d1, col_d2 = st.columns([2, 1])
                with col_d1:
                    st.markdown(f"**Description:** {p_data['description']}")
                    st.markdown(f"**Physiological Benefits:** {p_data['benefits']}")
                with col_d2:
                    st.markdown(f"**Difficulty Level:** `{p_data.get('difficulty', 'Beginner')}`")
                    st.markdown(f"**Target Joints:** {len(p_data['rules'])} Monitored Vectors")

                st.markdown("##### 📐 Anatomical Joint Range Rules")
                rules_table = []
                for r in p_data["rules"]:
                    rules_table.append({
                        "Joint Landmark": r.joint_name,
                        "Biomechanical Range": f"{r.min_angle:.0f}° – {r.max_angle:.0f}°",
                        "Insufficient Angle Cue (< Min)": r.feedback_too_low,
                        "Excessive Angle Cue (> Max)": r.feedback_too_high,
                    })
                st.dataframe(rules_table, use_container_width=True)

    # =========================================================================
    # MODE 5: Workout Analytics & Export
    # =========================================================================
    elif mode == "📊 Workout Analytics & Export":
        st.subheader("📊 Session Workout Analytics & Performance Summary")
        st.caption("Review your training history, posture consistency across asanas, and export your session log.")

        col_m1, col_m2, col_m3 = st.columns(3)
        total_evals = len(st.session_state.session_history)
        avg_score = (
            np.mean([h["score"] for h in st.session_state.session_history])
            if total_evals > 0 else 0.0
        )

        with col_m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">TOTAL POSES LOGGED</div>
                <div class="metric-val" style="color: #38bdf8;">{total_evals}</div>
                <div class="metric-sub" style="color: #64748b;">Evaluated Snapshots</div>
            </div>
            """, unsafe_allow_html=True)

        with col_m2:
            score_col = "#10b981" if avg_score >= 80 else ("#f59e0b" if avg_score >= 50 else "#ef4444")
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">AVERAGE SESSION SCORE</div>
                <div class="metric-val" style="color: {score_col};">{avg_score:.1f}%</div>
                <div class="metric-sub" style="color: #64748b;">Biomechanical Accuracy</div>
            </div>
            """, unsafe_allow_html=True)

        with col_m3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">LONGEST POSE HOLD</div>
                <div class="metric-val" style="color: #a855f7;">{st.session_state.best_hold_time:.1f}s</div>
                <div class="metric-sub" style="color: #64748b;">Continuous Form ≥ {target_score_threshold}%</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        if total_evals > 0:
            st.markdown("#### 📜 Practice History Log")
            st.dataframe(st.session_state.session_history, use_container_width=True)

            # Export summary
            summary_txt = f"""=== YOGA POSTURE AI WORKOUT SESSION REPORT ===
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Total Poses Analyzed: {total_evals}
Average Posture Score: {avg_score:.1f}%
Longest Continuous Form Hold: {st.session_state.best_hold_time:.1f}s

Session Details:
"""
            for h in st.session_state.session_history:
                summary_txt += f"[{h['timestamp']}] {h['pose']} - Score: {h['score']}% - Status: {h['status']}\n"

            st.download_button(
                label="📥 Download Session Performance Report (TXT)",
                data=summary_txt,
                file_name=f"yoga_workout_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )
        else:
            st.info("No postures logged yet in this session. Practice in Live Webcam or Snapshot mode to populate analytics!")


# -----------------------------------------------------------------------------
# UI Component Renderers
# -----------------------------------------------------------------------------
def render_dashboard_metrics(detected_pose: str, conf: float, eval_res: Any):
    """Renders sleek top metric cards."""
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">CLASSIFIED ASANA</div>
            <div class="metric-val" style="color: #38bdf8;">{detected_pose}</div>
            <div class="metric-sub" style="color: #64748b;">Confidence: {conf*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        score_val = eval_res.overall_score if eval_res else 0.0
        score_color = "#10b981" if score_val >= 80 else ("#f59e0b" if score_val >= 50 else "#ef4444")
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">POSTURE ALIGNMENT SCORE</div>
            <div class="metric-val" style="color: {score_color};">{score_val:.0f}%</div>
            <div class="metric-sub" style="color: {score_color}; font-weight: 700;">{eval_res.overall_status if eval_res else 'N/A'}</div>
        </div>
        """, unsafe_allow_html=True)


def render_joint_angle_gauges(eval_res: Any):
    """Renders visual progress bar gauges for measured vs target joint angles."""
    if not eval_res or not eval_res.joint_evaluations:
        return

    st.markdown("##### 📐 Joint Angle Telemetry & Target Gauges")
    for j in eval_res.joint_evaluations:
        # Determine deviation
        is_ok = j.is_correct
        val = j.measured_angle
        min_t, max_t = j.target_min, j.target_max
        bar_color = "#10b981" if is_ok else ("#f59e0b" if j.status == "NEEDS_IMPROVEMENT" else "#ef4444")
        
        # Calculate visual fill percent based on 0-180 scale
        fill_pct = min(100.0, max(0.0, (val / 180.0) * 100))

        delta_text = ""
        if not is_ok:
            if val < min_t:
                delta_text = f"<span style='color:#f59e0b; font-size:0.78rem;'>({min_t - val:.0f}° under target)</span>"
            else:
                delta_text = f"<span style='color:#ef4444; font-size:0.78rem;'>({val - max_t:.0f}° over target)</span>"

        st.markdown(f"""
        <div class="gauge-container">
            <div style="display: flex; justify-content: space-between; align-items: baseline;">
                <span style="font-weight: 600; font-size: 0.85rem; color: #f1f5f9;">{j.joint_name}</span>
                <span style="font-size: 0.85rem; font-weight: 700; color: {bar_color};">{val:.0f}° {delta_text}</span>
            </div>
            <div style="font-size: 0.72rem; color: #94a3b8;">Target Range: {min_t:.0f}° – {max_t:.0f}°</div>
            <div class="gauge-bar-bg">
                <div class="gauge-bar-fill" style="width: {fill_pct}%; background-color: {bar_color};"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)


def render_feedback_cards(eval_res: Any):
    """Renders color-coded actionable corrective items."""
    st.markdown("#### 💡 Corrective Biomechanical Guidance")
    if not eval_res or not eval_res.feedback_summary:
        st.info("No corrective feedback needed. All joint angles match anatomical targets!")
        return

    for fb in eval_res.feedback_summary:
        if "✓" in fb or "Good" in fb or "Outstanding" in fb or "Alignment maintained" in fb:
            st.markdown(f'<div class="feedback-box-good">✅ <strong>Alignment:</strong> {fb}</div>', unsafe_allow_html=True)
        elif "⚠️" in fb or "slightly" in fb or "under-flexed" in fb or "over-extended" in fb:
            st.markdown(f'<div class="feedback-box-warn">⚠️ <strong>Correction:</strong> {fb}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="feedback-box-err">❌ <strong>Correction:</strong> {fb}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
