"""Tests for the webcam app helpers (no camera needed). Run: python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

cv2 = pytest.importorskip("cv2")
from app.realtime_fer import FaceTracker, crop_face, label_for, to_model_input  # noqa: E402
from scripts.choose_confidence_threshold import choose_threshold, threshold_table  # noqa: E402


def test_crop_is_square_and_padded_at_the_edge():
    gray = np.arange(100 * 120, dtype=np.uint32).reshape(100, 120).astype(np.uint8)
    inside = crop_face(gray, (40, 30, 20, 30), margin=0.1)
    edge = crop_face(gray, (0, 0, 50, 50), margin=0.2)          # box touching the corner
    assert inside.shape == (36, 36)
    assert edge.shape == (70, 70)


def test_model_input_is_48x48_uint8():
    face = np.random.default_rng(0).integers(0, 256, (157, 157), dtype=np.uint8)
    out = to_model_input(face)
    assert out.shape == (48, 48) and out.dtype == np.uint8


def test_tracker_smooths_one_face_and_separates_two():
    tracker = FaceTracker(frames=3)
    a, b = np.eye(7)[0], np.eye(7)[1]
    tracker.update([(100, 100, 50, 50)], [a])
    smoothed = tracker.update([(104, 102, 50, 50)], [b])           # same face, moved slightly
    assert np.allclose(smoothed[0], (a + b) / 2)
    two = tracker.update([(104, 102, 50, 50), (400, 100, 50, 50)], [a, b])
    assert np.allclose(two[1], b)                                 # far-away face = new track


def test_uncertain_label_below_threshold():
    names = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    probs = np.array([0.1, 0.0, 0.45, 0.05, 0.2, 0.2, 0.0])
    assert label_for(probs, names, 0.5)[3] is True
    assert label_for(probs, names, 0.4)[0].startswith("Fear")


def test_threshold_rule_picks_lowest_threshold_meeting_target():
    conf = np.array([0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 0.95])
    correct = np.array([0, 0, 0, 1, 1, 1, 1, 1], dtype=bool)
    table = threshold_table(conf, correct)
    assert isinstance(table, pd.DataFrame)
    # t = 0.50 shows 6 faces, 5 correct (83%); t = 0.45 adds a wrong one (5 of 7 = 71%)
    assert choose_threshold(table, 0.80) == 0.50
