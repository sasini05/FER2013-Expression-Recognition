"""Tests for the webcam app helpers (no camera needed). Run: python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

cv2 = pytest.importorskip("cv2")
from app.realtime_fer import (LOG_HEADER, FaceTracker, crop_face, label_for, live_log_path,  # noqa: E402
                              should_detect, to_model_input, yunet_to_boxes)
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


# ---- Stage 7B ----------------------------------------------------------------
def test_time_window_smoothing_forgets_old_predictions():
    tracker = FaceTracker(frames=8, window_s=0.5)
    a, b = np.eye(7)[0], np.eye(7)[1]
    box = (100, 100, 50, 50)
    tracker.update([box], [a], now=0.0)
    assert np.allclose(tracker.update([box], [b], now=0.3)[0], (a + b) / 2)   # both inside 0.5 s
    assert np.allclose(tracker.update([box], [b], now=0.9)[0], b)             # a is 0.9 s old: dropped


def test_detection_runs_every_nth_frame():
    assert [f for f in range(1, 8) if should_detect(f, 2)] == [1, 3, 5, 7]
    assert all(should_detect(f, 1) for f in range(1, 5))


def test_yunet_rows_become_full_frame_boxes():
    faces = np.zeros((2, 15), dtype=np.float32)
    faces[0, :4] = [10, 20, 40, 40]          # on a half-size copy -> 80x80 in the frame
    faces[1, :4] = [100, 20, 20, 20]         # -> 40x40: smaller than min_face 60, dropped
    assert yunet_to_boxes(faces, scale=0.5, min_face=60, max_faces=3) == [(20, 40, 80, 80)]
    assert yunet_to_boxes(None, 0.5, 60, 3) == []


def test_new_log_file_when_an_old_header_exists(tmp_path):
    (tmp_path / "live_test_20261222.csv").write_text("timestamp,tester\n", encoding="utf-8")
    assert live_log_path(tmp_path, "20261222").name == "live_test_20261222_b.csv"
    (tmp_path / "live_test_20261223.csv").write_text(",".join(LOG_HEADER) + "\n", encoding="utf-8")
    assert live_log_path(tmp_path, "20261223").name == "live_test_20261223.csv"
