"""
Visualizer module for rendering skeleton landmarks, joint angles, color-coded feedback,
and sleek HUD overlays onto video frames with modern aesthetics.
"""
from typing import Dict, List, Optional, Tuple, Any
import math
import cv2
import numpy as np
from .config import (
    POSE_CONNECTIONS,
    COLOR_CORRECT,
    COLOR_WARNING,
    COLOR_INCORRECT,
    COLOR_NEUTRAL,
    COLOR_SKELETON,
    COLOR_LANDMARK,
    COLOR_BG_CARD,
    LEFT_SHOULDER, RIGHT_SHOULDER,
    LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_WRIST, RIGHT_WRIST,
    LEFT_HIP, RIGHT_HIP,
    LEFT_KNEE, RIGHT_KNEE,
    LEFT_ANKLE, RIGHT_ANKLE
)
from .corrector import PostureEvaluationResult


class Visualizer:
    """Renders pose skeletons, real-time angle annotations, and HUD feedback onto frames."""

    @staticmethod
    def draw_rounded_rect(
        img: np.ndarray,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        color: Tuple[int, int, int],
        radius: int = 10,
        thickness: int = -1
    ):
        """Draws a rectangle with rounded corners."""
        x1, y1 = pt1
        x2, y2 = pt2
        w = x2 - x1
        h = y2 - y1
        r = min(radius, abs(w) // 2, abs(h) // 2)

        if thickness == -1:
            # Filled rounded rectangle
            cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
            cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
            cv2.circle(img, (x1 + r, y1 + r), r, color, -1, cv2.LINE_AA)
            cv2.circle(img, (x2 - r, y1 + r), r, color, -1, cv2.LINE_AA)
            cv2.circle(img, (x1 + r, y2 - r), r, color, -1, cv2.LINE_AA)
            cv2.circle(img, (x2 - r, y2 - r), r, color, -1, cv2.LINE_AA)
        else:
            # Outlined rounded rectangle
            cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
            cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
            cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
            cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
            cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
            cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
            cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
            cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)

    @classmethod
    def draw_skeleton(
        cls,
        frame: np.ndarray,
        landmarks: List[Dict[str, float]],
        eval_result: Optional[PostureEvaluationResult] = None,
        draw_angles: bool = True
    ) -> np.ndarray:
        """
        Draws skeleton connections and joints color-coded by posture correctness
        with smooth anti-aliased rendering and angle callout badges.
        """
        out = frame.copy()
        h, w, _ = out.shape

        if not landmarks or len(landmarks) < 33:
            return out

        incorrect_set = set(eval_result.incorrect_landmarks) if eval_result else set()
        correct_set = set(eval_result.correct_landmarks) if eval_result else set()

        def to_px(idx: int) -> Tuple[int, int]:
            lm = landmarks[idx]
            return (int(lm["x"] * w), int(lm["y"] * h))

        # 1. Draw glowing background lines for enhanced contrast
        glow_layer = out.copy()
        for p1_idx, p2_idx in POSE_CONNECTIONS:
            pt1 = to_px(p1_idx)
            pt2 = to_px(p2_idx)
            if p1_idx in incorrect_set or p2_idx in incorrect_set:
                glow_color = (0, 0, 180)
            elif p1_idx in correct_set and p2_idx in correct_set:
                glow_color = (0, 180, 80)
            else:
                glow_color = (60, 60, 60)
            cv2.line(glow_layer, pt1, pt2, glow_color, 6, cv2.LINE_AA)

        cv2.addWeighted(glow_layer, 0.4, out, 0.6, 0, out)

        # 2. Draw crisp foreground connections
        for p1_idx, p2_idx in POSE_CONNECTIONS:
            pt1 = to_px(p1_idx)
            pt2 = to_px(p2_idx)
            if p1_idx in incorrect_set or p2_idx in incorrect_set:
                color = COLOR_INCORRECT
                thickness = 3
            elif p1_idx in correct_set and p2_idx in correct_set:
                color = COLOR_CORRECT
                thickness = 3
            else:
                color = COLOR_SKELETON
                thickness = 2

            cv2.line(out, pt1, pt2, color, thickness, cv2.LINE_AA)

        # 3. Draw landmarks
        for idx, lm in enumerate(landmarks):
            px, py = to_px(idx)
            if px < 0 or px >= w or py < 0 or py >= h:
                continue

            if idx in incorrect_set:
                # Warning ring with pulse
                cv2.circle(out, (px, py), 9, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(out, (px, py), 7, COLOR_INCORRECT, -1, cv2.LINE_AA)
                cv2.circle(out, (px, py), 12, (0, 80, 255), 2, cv2.LINE_AA)
            elif idx in correct_set:
                cv2.circle(out, (px, py), 8, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(out, (px, py), 6, COLOR_CORRECT, -1, cv2.LINE_AA)
                cv2.circle(out, (px, py), 9, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                cv2.circle(out, (px, py), 4, COLOR_LANDMARK, -1, cv2.LINE_AA)

        # 4. Draw key angle callouts next to joints
        if draw_angles and eval_result and eval_result.measured_angles:
            joint_map = {
                "Left Knee": (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
                "Right Knee": (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
                "Front Knee (Left)": (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
                "Front Knee (Right)": (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
                "Back Knee (Left)": (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
                "Back Knee (Right)": (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
                "Left Elbow": (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
                "Right Elbow": (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
                "Left Hip": (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE),
                "Right Hip": (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE),
                "Left Shoulder": (LEFT_HIP, LEFT_SHOULDER, LEFT_ELBOW),
                "Right Shoulder": (RIGHT_HIP, RIGHT_SHOULDER, RIGHT_ELBOW),
            }

            for name, angle_val in eval_result.measured_angles.items():
                for k, (p_prev, p_center, p_next) in joint_map.items():
                    if k.lower() in name.lower():
                        pt = to_px(p_center)
                        text = f"{int(round(angle_val))}°"
                        text_sz, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.48, 1)

                        badge_w = text_sz[0] + 16
                        badge_h = text_sz[1] + 12
                        badge_x = pt[0] + 14
                        badge_y = pt[1] - 8

                        # Keep badge within frame bounds
                        if badge_x + badge_w > w - 10:
                            badge_x = pt[0] - badge_w - 14
                        if badge_y - badge_h < 10:
                            badge_y = pt[1] + badge_h + 10

                        tag_color = COLOR_INCORRECT if p_center in incorrect_set else COLOR_CORRECT
                        
                        # Translucent pill badge
                        pill_overlay = out.copy()
                        cls.draw_rounded_rect(
                            pill_overlay,
                            (badge_x, badge_y - badge_h),
                            (badge_x + badge_w, badge_y),
                            (15, 23, 42),
                            radius=6,
                            thickness=-1
                        )
                        cv2.addWeighted(pill_overlay, 0.85, out, 0.15, 0, out)

                        # Border
                        cls.draw_rounded_rect(
                            out,
                            (badge_x, badge_y - badge_h),
                            (badge_x + badge_w, badge_y),
                            tag_color,
                            radius=6,
                            thickness=1
                        )

                        cv2.putText(
                            out,
                            text,
                            (badge_x + 8, badge_y - 6),
                            cv2.FONT_HERSHEY_DUPLEX,
                            0.48,
                            tag_color,
                            1,
                            cv2.LINE_AA
                        )
                        break

        return out

    @classmethod
    def draw_hud(
        cls,
        frame: np.ndarray,
        pose_name: str,
        eval_result: Optional[PostureEvaluationResult] = None,
        fps: Optional[float] = None
    ) -> np.ndarray:
        """
        Renders sleek translucent HUD cards displaying Pose, Status, Score, and dynamic feedback.
        """
        out = frame.copy()
        h, w, _ = out.shape

        # ---------------------------------------------------------------------
        # Top Header Glass Card
        # ---------------------------------------------------------------------
        header_h = 76
        margin = 16
        c1 = (margin, margin)
        c2 = (w - margin, margin + header_h)

        overlay = out.copy()
        cls.draw_rounded_rect(overlay, c1, c2, COLOR_BG_CARD, radius=12, thickness=-1)
        cv2.addWeighted(overlay, 0.82, out, 0.18, 0, out)

        # Border color based on score
        score_val = eval_result.overall_score if eval_result else 0.0
        if score_val >= 80:
            border_color = COLOR_CORRECT
        elif score_val >= 50:
            border_color = COLOR_WARNING
        else:
            border_color = (100, 116, 139)

        cls.draw_rounded_rect(out, c1, c2, border_color, radius=12, thickness=2)

        # Pose Title
        cv2.putText(
            out,
            f"POSE: {pose_name.upper()}",
            (margin + 18, margin + 30),
            cv2.FONT_HERSHEY_DUPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        # Status text & Score
        if eval_result:
            status_color = COLOR_CORRECT if score_val >= 80 else (COLOR_WARNING if score_val >= 50 else COLOR_INCORRECT)
            cv2.putText(
                out,
                f"STATUS: {eval_result.overall_status}",
                (margin + 18, margin + 56),
                cv2.FONT_HERSHEY_DUPLEX,
                0.50,
                status_color,
                1,
                cv2.LINE_AA
            )

            # Score badge on right
            score_str = f"{int(score_val)}%"
            score_x = w - margin - 150
            cv2.putText(
                out,
                f"SCORE: {score_str}",
                (score_x, margin + 32),
                cv2.FONT_HERSHEY_DUPLEX,
                0.68,
                status_color,
                2,
                cv2.LINE_AA
            )

            # Mini score progress bar
            bar_w = 120
            bar_h = 6
            bar_x = score_x
            bar_y = margin + 46
            cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 60, 75), -1)
            fill_w = int(bar_w * (score_val / 100.0))
            if fill_w > 0:
                cv2.rectangle(out, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), status_color, -1)

        # FPS pill indicator
        if fps is not None:
            fps_text = f"{fps:.1f} FPS"
            cv2.putText(
                out,
                fps_text,
                (w - margin - 120, margin + 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (148, 163, 184),
                1,
                cv2.LINE_AA
            )

        # ---------------------------------------------------------------------
        # Bottom Feedback Card (if feedback items exist)
        # ---------------------------------------------------------------------
        if eval_result and eval_result.feedback_summary:
            max_feedback = min(2, len(eval_result.feedback_summary))
            fb_h = 34 + max_feedback * 26
            b_top = h - margin - fb_h
            b_bot = h - margin

            fb_overlay = out.copy()
            cls.draw_rounded_rect(fb_overlay, (margin, b_top), (w - margin, b_bot), COLOR_BG_CARD, radius=12, thickness=-1)
            cv2.addWeighted(fb_overlay, 0.85, out, 0.15, 0, out)
            cls.draw_rounded_rect(out, (margin, b_top), (w - margin, b_bot), (71, 85, 105), radius=12, thickness=1)

            cv2.putText(
                out,
                "REAL-TIME BIOMECHANICAL CUES:",
                (margin + 18, b_top + 22),
                cv2.FONT_HERSHEY_DUPLEX,
                0.48,
                (250, 204, 21),
                1,
                cv2.LINE_AA
            )

            for i in range(max_feedback):
                fb_msg = eval_result.feedback_summary[i]
                y_pos = b_top + 45 + i * 24
                # Choose bullet icon color
                is_positive = "✓" in fb_msg or "Good" in fb_msg or "Outstanding" in fb_msg
                bullet_color = COLOR_CORRECT if is_positive else (COLOR_WARNING if "⚠️" in fb_msg else COLOR_INCORRECT)
                cv2.circle(out, (margin + 26, y_pos - 4), 4, bullet_color, -1, cv2.LINE_AA)
                cv2.putText(
                    out,
                    fb_msg,
                    (margin + 40, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (241, 245, 249),
                    1,
                    cv2.LINE_AA
                )

        return out
