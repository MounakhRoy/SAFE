"""Capture spoof (printed photo / phone or screen replay) face crops for
anti-spoof training data.

Hold up a printed photo, or a phone/tablet/monitor playing a photo or video
of a face, to the camera. Run across a few different sittings -- see
train_spoof_model.py for why session diversity matters for a fair
train/test split.
"""
from pathlib import Path

from common import create_directories, capture_face_crops

BASE_DIR = Path(__file__).resolve().parent

_, spoof_dir = create_directories(BASE_DIR)
capture_face_crops("spoof", spoof_dir, num_images=100)
