"""
Real-Time Yoga Posture Detection and Correction System
Using MediaPipe Pose, OpenCV, and Streamlit
"""
__version__ = "1.0.0"

from .pose_detector import PoseDetector, TemporalLandmarkFilter
from .angle_calculator import AngleCalculator
from .classifier import YogaPoseClassifier
from .corrector import PostureCorrector
from .visualizer import Visualizer
from .sample_generator import SamplePoseGenerator
