"""Capture genuine (live person) face crops for anti-spoof training data.

Run this across a few different sittings (lighting, angle, distance, day)
rather than one long session -- train_spoof_model.py splits train/test by
session, so more sessions means a more meaningful validation split.
"""
from pathlib import Path

from common import create_directories, capture_face_crops

BASE_DIR = Path(__file__).resolve().parent

genuine_dir, _ = create_directories(BASE_DIR)
capture_face_crops("genuine", genuine_dir, num_images=100)
