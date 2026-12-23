"""
realtime_fer.py
---------------
Phase 7 (Task 3): real-time facial expression recognition from a webcam.

It uses the FROZEN final model (configs/deployment.yaml: the 3-seed ensemble of
c3_vggbn_robust_aug), checks the checkpoint hashes before use, and prepares every face
exactly as the training and test images were prepared:

  webcam frame -> grayscale -> Haar face detection -> square face crop
  -> resize to 48x48 (OpenCV INTER_AREA, chosen in verify_frozen_model.py)
  -> scale to 0-1 and normalise with the training mean/std
  -> 3 models, probabilities averaged -> temperature applied (confidence only)
  -> averaged over the last few frames (stable label) -> label + confidence on screen

Predictions describe VISIBLE facial expressions, not a person's internal emotions.

Stage 7B (speed and robustness; the model and its preprocessing are unchanged):
  - face detection runs every 2nd frame (--detect-every); the boxes are reused in between,
  - the number of CPU threads can be set (--threads) and --check benchmarks 1/2/4 threads,
  - smoothing averages the last 0.5 s of predictions (--smoothing-seconds), so the label
    reacts equally fast on fast and slow laptops (0 = the old 8-frame average),
  - optional YuNet face detector (--detector yunet), off by default; it needs the file
    models/face_detection_yunet_2023mar.onnx (see the README / Stage 7B notes).

Sources and references:
  - YuNet face-detection model: OpenCV Zoo (https://github.com/opencv/opencv_zoo, MIT licence);
    Wu et al. (2023) "YuNet: A Tiny Millisecond-level Face Detector". Used for detection only.
  - Haar cascade: shipped with OpenCV (cv2.data.haarcascades).
  - This file was developed with assistance from Claude (Anthropic), then reviewed, run and
    tested by the team; see docs/ai_use_log.md.

Run from the project root (any OS: Windows, macOS, Linux):
    python app/realtime_fer.py --check        # first time on each laptop: setup check, no window
    python app/realtime_fer.py                # start the webcam app
    python app/realtime_fer.py --camera 1     # use another camera
    python app/realtime_fer.py --tester Visha --condition "daylight"   # live testing (Phase 8)
    python app/realtime_fer.py --detector yunet                        # optional DNN detector

Keys in the window:
    q or Esc   quit                         p   show/hide probability bars
    1-7        set the intended expression  c   show/hide the 48x48 model input
    space      log one live-test row        s   save a screenshot
"""

import argparse
import csv
import json
import os
import platform
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import cv2
except ImportError:  # pragma: no cover - message for a missing install
    sys.exit('OpenCV is not installed. Run:  pip install "opencv-python>=4.10,<5"')
try:                                    # hide OpenCV's internal warnings while probing cameras
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass

from src.config import CONFIGS_DIR, IMAGE_SIZE, NORM_STATS_JSON, RESULTS_DIR  # noqa: E402
from src.deployment import (deployed_probs, load_deployment, load_ensemble,  # noqa: E402
                            predict_probs_per_model, preprocess_gray, verify_checkpoints)

APP_CONFIG = CONFIGS_DIR / "app.yaml"           # written by scripts/choose_confidence_threshold.py
CASCADE_FILE = "haarcascade_frontalface_default.xml"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"   # optional; put it in models/ (git-ignored)
YUNET_PAGE = ("https://huggingface.co/opencv/face_detection_yunet/tree/main (or "
              "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)")
WINDOW = "FER2013 - real-time expression recognition (q to quit)"
SPEED_CSV = RESULTS_DIR / "tables" / "app_speed.csv"   # one row per laptop and thread setting (--check)
DEFAULTS = {"uncertain_threshold": None, "crop_margin": 0.10, "smoothing_frames": 8,
            "min_face_size": 60, "max_faces": 3,
            # Stage 7B (can also be set on the command line)
            "smoothing_seconds": 0.5,    # time window for smoothing; 0 or null = use smoothing_frames
            "detect_every": 2,           # run face detection on every Nth frame (1 = every frame)
            "detector": "haar",          # haar | yunet
            "threads": 0}                # CPU threads for PyTorch; 0 = PyTorch's default
LOG_HEADER = ["timestamp", "tester", "condition", "intended", "predicted", "confidence", "uncertain",
              "correct", "second", "second_conf", "fps", "faces",
              "detector", "detect_every", "threads", "smoothing"]

# colours (BGR)
WHITE, BLACK, GREEN, AMBER, GREY = (255, 255, 255), (0, 0, 0), (60, 180, 75), (0, 170, 255), (160, 160, 160)


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------
def load_app_settings() -> dict:
    """Settings chosen on validation (configs/app.yaml), falling back to safe defaults."""
    settings = dict(DEFAULTS)
    if APP_CONFIG.exists():
        with open(APP_CONFIG, encoding="utf-8") as handle:
            settings.update({k: v for k, v in (yaml.safe_load(handle) or {}).items() if k in DEFAULTS})
    return settings


def find_cascade() -> str:
    """Path of OpenCV's frontal-face Haar cascade (ships with opencv-python 4.x)."""
    candidates = []
    if hasattr(cv2, "data"):
        candidates.append(Path(cv2.data.haarcascades) / CASCADE_FILE)
    candidates.append(PROJECT_ROOT / "app" / CASCADE_FILE)        # optional local copy
    for path in candidates:
        if path.exists():
            return str(path)
    raise FileNotFoundError(
        f"{CASCADE_FILE} not found. Install OpenCV 4.x:  pip install \"opencv-python>=4.10,<5\" "
        "(OpenCV 5 no longer includes the Haar face detector).")


def camera_backends() -> list:
    """Camera APIs to try, fastest/most reliable first for each operating system."""
    system = platform.system()
    if system == "Windows":
        names = ["CAP_DSHOW", "CAP_MSMF", "CAP_ANY"]
    elif system == "Darwin":
        names = ["CAP_AVFOUNDATION", "CAP_ANY"]
    else:
        names = ["CAP_V4L2", "CAP_ANY"]
    return [(n, getattr(cv2, n)) for n in names if hasattr(cv2, n)]


def open_source(source, width: int = 640, height: int = 480):
    """Open a camera index (trying each backend) or a video file. Returns (capture, description)."""
    if isinstance(source, str) and not source.isdigit():
        cap = cv2.VideoCapture(source)
        if cap.isOpened() and cap.read()[0]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return cap, f"video file {source}"
        raise RuntimeError(f"Cannot read video file: {source}")
    index = int(source)
    for name, backend in camera_backends():
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok, _ = cap.read()
            if ok:
                return cap, f"camera {index} ({name})"
        cap.release()
    raise RuntimeError(
        f"Camera {index} could not be opened. Close other apps using the camera (Teams, Zoom, browser), "
        "try --camera 1, and check the OS camera permission (Windows: Settings > Privacy > Camera; "
        "macOS: System Settings > Privacy & Security > Camera for your terminal or VS Code).")


def load_norm_stats() -> tuple:
    stats = json.loads(Path(NORM_STATS_JSON).read_text())
    return float(stats["mean"]), float(stats["std"])


def find_yunet(path=None) -> Path:
    """Path of the optional YuNet face-detector file (models/ by default)."""
    candidate = Path(path) if path else PROJECT_ROOT / "models" / YUNET_FILE
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    if not candidate.exists():
        raise FileNotFoundError(
            f"YuNet file not found: {candidate}. Download {YUNET_FILE} from {YUNET_PAGE} "
            "and put it in models/ (about 230 kB). Or use --detector haar.")
    return candidate


def configure_threads(threads: int) -> int:
    """Set PyTorch's CPU threads (0 = keep the default). Returns the number in use."""
    if threads and threads > 0:
        torch.set_num_threads(int(threads))
    return torch.get_num_threads()


def should_detect(frame_no: int, every: int) -> bool:
    """Run detection on frames 1, 1+every, 1+2*every, ... (every <= 1 means every frame)."""
    return every <= 1 or (frame_no - 1) % every == 0


def live_log_path(log_dir: Path, day: str) -> Path:
    """Today's live-test CSV. If an older file of today has a different header (written by the
    pre-Stage-7B app), a second file is used, so one CSV never mixes two column layouts."""
    path = log_dir / f"live_test_{day}.csv"
    if path.exists():
        with open(path, encoding="utf-8") as handle:
            if handle.readline().strip().split(",") != LOG_HEADER:
                return log_dir / f"live_test_{day}_b.csv"
    return path


# ---------------------------------------------------------------------------
# Face preparation and smoothing (pure functions, unit-tested)
# ---------------------------------------------------------------------------
def crop_face(gray: np.ndarray, box, margin: float) -> np.ndarray:
    """Square crop centred on a detected face box, enlarged by `margin` on each side.

    Parts outside the frame are filled by repeating the edge pixels, so the face is never
    squashed (FER2013 faces are square crops).
    """
    x, y, w, h = [int(v) for v in box]
    side = int(round(max(w, h) * (1 + 2 * margin)))
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + side, y0 + side
    height, width = gray.shape[:2]
    pad = max(0, -x0, -y0, x1 - width, y1 - height)
    if pad:
        gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return gray[y0:y1, x0:x1]


def to_model_input(face_gray: np.ndarray) -> np.ndarray:
    """Any-size grayscale face -> 48x48 uint8, resized with INTER_AREA (closest to training)."""
    return cv2.resize(face_gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


class FaceTracker:
    """Keeps a short history of probabilities per face so the shown label does not flicker.

    A new detection is matched to the nearest face from earlier frames (by box centre);
    faces not seen for `max_missing` frames are forgotten.

    Smoothing window:
      window_s = None  -> average of the last `frames` predictions (original behaviour);
      window_s = 0.5   -> average of the predictions from the last 0.5 seconds (Stage 7B), so the
                          lag is the same on a 10 FPS and a 25 FPS laptop.
    """

    MAX_HISTORY = 120             # safety cap for the time-based window

    def __init__(self, frames: int = 8, max_missing: int = 10, window_s: float = None):
        self.frames, self.max_missing = frames, max_missing
        self.window_s = window_s if window_s else None
        self.tracks = []          # dicts: centre, history (deque of (time, probs)), missing

    def update(self, boxes, probs, now: float = None) -> list:
        now = time.perf_counter() if now is None else now
        for track in self.tracks:
            track["missing"] += 1
        smoothed = []
        for box, p in zip(boxes, probs):
            x, y, w, h = box
            centre = np.array([x + w / 2, y + h / 2])
            best, best_dist = None, 0.6 * max(w, h)
            for track in self.tracks:
                dist = float(np.linalg.norm(track["centre"] - centre))
                if track["missing"] > 0 and dist < best_dist:
                    best, best_dist = track, dist
            if best is None:
                size = self.MAX_HISTORY if self.window_s else self.frames
                best = {"history": deque(maxlen=size)}
                self.tracks.append(best)
            best.update(centre=centre, missing=0)
            history = best["history"]
            history.append((now, np.asarray(p, dtype=np.float64)))
            if self.window_s:
                while len(history) > 1 and now - history[0][0] > self.window_s:
                    history.popleft()     # keep only the last window_s seconds (always >= 1 entry)
            smoothed.append(np.mean([q for _, q in history], axis=0))
        self.tracks = [t for t in self.tracks if t["missing"] <= self.max_missing]
        return smoothed


# ---------------------------------------------------------------------------
# The recogniser
# ---------------------------------------------------------------------------
class ExpressionRecognizer:
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.deployment = load_deployment()
        self.models = load_ensemble(self.deployment, self.device)      # stops if a hash differs
        self.class_names = self.deployment["class_names"]
        self.mean, self.std = load_norm_stats()

    def predict(self, faces_48: list) -> np.ndarray:
        """List of 48x48 uint8 faces -> calibrated ensemble probabilities (N, 7)."""
        x = preprocess_gray(np.stack(faces_48), self.mean, self.std)
        per_model = predict_probs_per_model(self.models, x, self.device)
        return deployed_probs(self.deployment, per_model, calibrated=True)


def detect_faces(detector, gray: np.ndarray, min_face: int, max_faces: int):
    """Haar detection on a reduced, contrast-equalised copy (detection only; the model input is not equalised)."""
    scale = min(1.0, 320 / gray.shape[1])
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    small = cv2.equalizeHist(small)
    min_side = max(20, int(min_face * scale))
    found = detector.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
    boxes = [tuple(int(round(v / scale)) for v in b) for b in found]
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes[:max_faces]


def yunet_to_boxes(faces, scale: float, min_face: int, max_faces: int) -> list:
    """YuNet output rows [x, y, w, h, 10 landmark values, score] on the reduced image
    -> (x, y, w, h) boxes in full-frame pixels, largest first, small faces dropped."""
    if faces is None or len(faces) == 0:
        return []
    boxes = []
    for row in np.asarray(faces, dtype=np.float32):
        x, y, w, h = (float(v) / scale for v in row[:4])
        if min(w, h) >= min_face:
            boxes.append((int(round(x)), int(round(y)), int(round(w)), int(round(h))))
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes[:max_faces]


class HaarDetector:
    """Default detector: OpenCV's frontal-face Haar cascade (front-facing faces only)."""
    name = "haar"

    def __init__(self):
        self.cascade = cv2.CascadeClassifier(find_cascade())

    def detect(self, frame_bgr, gray, min_face: int, max_faces: int) -> list:
        return detect_faces(self.cascade, gray, min_face, max_faces)


class YuNetDetector:
    """Optional detector: OpenCV's YuNet face-detection network (OpenCV >= 4.8, cv2.FaceDetectorYN).
    Copes better with turned heads, distance and partly covered faces. Detection only: the
    expression model, its input and its preprocessing are unchanged."""
    name = "yunet"
    WIDTH = 320                   # detection runs on a copy this wide (speed)

    def __init__(self, model_path=None, score_threshold: float = 0.7):
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("This OpenCV has no FaceDetectorYN (needs 4.8 or newer). Use --detector haar.")
        self.path = find_yunet(model_path)
        self.net = cv2.FaceDetectorYN.create(str(self.path), "", (self.WIDTH, 240), score_threshold, 0.3, 5000)
        self.size = None

    def detect(self, frame_bgr, gray, min_face: int, max_faces: int) -> list:
        scale = min(1.0, self.WIDTH / frame_bgr.shape[1])
        small = (cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                 if scale < 1 else frame_bgr)
        height, width = small.shape[:2]
        if self.size != (width, height):
            self.net.setInputSize((width, height))
            self.size = (width, height)
        _, faces = self.net.detect(small)
        return yunet_to_boxes(faces, scale, min_face, max_faces)


def build_detector(name: str, yunet_model=None):
    if name == "yunet":
        return YuNetDetector(yunet_model)
    if name == "haar":
        return HaarDetector()
    raise ValueError(f"Unknown detector '{name}' (use haar or yunet)")


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def put_text(img, text, org, scale=0.6, colour=WHITE, thickness=1, bg=None):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - 3, y - th - 5), (x + tw + 3, y + base + 1), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


def label_for(probs, class_names, threshold):
    top = int(np.argmax(probs))
    conf = float(probs[top])
    uncertain = threshold is not None and conf < threshold
    text = f"Uncertain ({class_names[top]}? {conf:.0%})" if uncertain else f"{class_names[top].capitalize()} {conf:.0%}"
    return text, top, conf, uncertain


def draw_prob_bars(img, probs, class_names, x0=10, y0=40):
    for i, (name, p) in enumerate(zip(class_names, probs)):
        y = y0 + i * 20
        cv2.rectangle(img, (x0 + 75, y - 11), (x0 + 75 + int(120 * p), y + 3), GREEN, -1)
        cv2.rectangle(img, (x0 + 75, y - 11), (x0 + 195, y + 3), GREY, 1)
        put_text(img, f"{name[:8]}", (x0, y), 0.45, WHITE, 1, bg=BLACK)
        put_text(img, f"{p:.0%}", (x0 + 200, y), 0.45, WHITE, 1, bg=BLACK)


# ---------------------------------------------------------------------------
# Setup check (run on every laptop before the demo)
# ---------------------------------------------------------------------------
def median_ms(fn, repeats: int = 30, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def save_speed_rows(rows: list, args, detect_ms) -> None:
    """Append this laptop's speed results to results/tables/app_speed.csv (for the report)."""
    SPEED_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_file = not SPEED_CSV.exists()
    with open(SPEED_CSV, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["date", "tester", "os", "cpu_cores", "torch", "opencv", "threads",
                             "model_ms_per_face", "detector", "detect_ms_per_frame"])
        for row in rows:
            writer.writerow([datetime.now().date().isoformat(), args.tester or "(not given)",
                             f"{platform.system()} {platform.release()}", os.cpu_count(), torch.__version__,
                             cv2.__version__, row["threads"], row["model_ms_per_face"], args.detector,
                             "" if detect_ms is None else round(detect_ms, 1)])
    print(f"  Speed results added to {SPEED_CSV.relative_to(PROJECT_ROOT)}")


def run_check(args, settings) -> int:
    problems = []
    print("FER2013 webcam app - setup check")
    print(f"  OS           : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"  Python       : {platform.python_version()}")
    print(f"  PyTorch      : {torch.__version__}")
    print(f"  OpenCV       : {cv2.__version__}")
    if not cv2.__version__.startswith("4."):
        problems.append('OpenCV must be 4.x: pip install "opencv-python>=4.10,<5"')
    try:
        print(f"  Face detector: {find_cascade()}")
    except FileNotFoundError as error:
        problems.append(str(error))
    try:
        deployment = load_deployment()
        for path, _, actual, ok in verify_checkpoints(deployment):
            print(f"  Checkpoint   : {'OK  ' if ok else 'FAIL'} {path}" + ("" if actual else "  (missing)"))
            if not ok:
                problems.append(f"{path} missing or different from the frozen file - copy the 3 .pt files "
                                "from Drive PUSL3123_FER/models into models/")
    except FileNotFoundError as error:
        problems.append(str(error))
    if settings["uncertain_threshold"] is None:
        print("  Uncertain threshold: not set (configs/app.yaml missing) - no 'Uncertain' label")
    else:
        print(f"  Uncertain threshold: {settings['uncertain_threshold']} (chosen on validation)")
    try:
        print(f"  YuNet (optional): found {find_yunet(args.yunet_model)}")
    except FileNotFoundError:
        message = f"  YuNet (optional): not found (only needed for --detector yunet; see {YUNET_PAGE})"
        print(message)
        if args.detector == "yunet":
            problems.append(f"--detector yunet chosen but models/{YUNET_FILE} is missing")
    print(f"  Settings     : detector {args.detector}, detection every {args.detect_every} frame(s), "
          f"smoothing {args.smoothing_seconds or 0} s" + ("" if args.smoothing_seconds
                                                         else f" ({settings['smoothing_frames']} frames)"))

    speed_rows = []
    if not problems:
        recogniser = ExpressionRecognizer(args.device)
        face = np.random.default_rng(0).integers(0, 256, (IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        default_threads = torch.get_num_threads()
        options = sorted({t for t in (1, 2, 4, default_threads) if t <= (os.cpu_count() or 1)})
        print(f"  Model speed  : ensemble of {len(recogniser.models)}, CPU cores {os.cpu_count()} "
              f"(PyTorch default {default_threads} threads)")
        for threads in options:
            torch.set_num_threads(threads)
            ms = median_ms(lambda: recogniser.predict([face]))
            speed_rows.append({"threads": threads, "model_ms_per_face": round(ms, 1)})
            print(f"    {threads} thread(s): {ms:5.1f} ms per face")
        best = min(speed_rows, key=lambda r: r["model_ms_per_face"])
        torch.set_num_threads(default_threads)
        print(f"    fastest: {best['threads']} thread(s) -> start the app with --threads {best['threads']}"
              + ("  (same as the default)" if best["threads"] == default_threads else ""))
        if best["model_ms_per_face"] > 50:
            print("  Note: slow CPU - the app will still run, at a lower frame rate.")

    print("  Cameras      :")
    working, sample = [], None
    for index in range(args.check_cameras):
        try:
            cap, description = open_source(str(index))
            ok, frame = cap.read()
            cap.release()
            if ok:
                working.append(index)
                sample = frame if sample is None else sample
                print(f"    {description}: OK, {frame.shape[1]}x{frame.shape[0]}")
        except RuntimeError:
            print(f"    camera {index}: not available")
    if not working:
        problems.append("No working camera found (check permissions and that no other app is using it).")

    detect_ms = None
    if sample is not None:
        try:
            detector = build_detector(args.detector, args.yunet_model)
            gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
            detect_ms = median_ms(lambda: detector.detect(sample, gray, settings["min_face_size"],
                                                          settings["max_faces"]), repeats=20)
            print(f"  Detection    : {detect_ms:.1f} ms per frame ({args.detector}, camera {working[0]} frame)")
        except (FileNotFoundError, RuntimeError, cv2.error) as error:
            problems.append(f"Face detector '{args.detector}' failed: {error}")

    if speed_rows:
        save_speed_rows(speed_rows, args, detect_ms)

    print("\nRESULT: " + ("PASS - start the app with: python app/realtime_fer.py"
                          + (f" --camera {working[0]}" if working and working[0] != 0 else "")
                          if not problems else "FAIL"))
    for problem in problems:
        print(f"  - {problem}")
    return 0 if not problems else 1


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def run_app(args, settings) -> int:
    threshold = settings["uncertain_threshold"] if args.uncertain_threshold is None else args.uncertain_threshold
    threads = configure_threads(args.threads)
    recogniser = ExpressionRecognizer(args.device)
    names = recogniser.class_names
    detector = build_detector(args.detector, args.yunet_model)
    source = str(args.source) if args.source is not None else str(args.camera)
    cap, description = open_source(source)
    is_camera = source.isdigit()
    window_s = args.smoothing_seconds if args.smoothing_seconds else None
    tracker = FaceTracker(frames=settings["smoothing_frames"], window_s=window_s)
    smoothing_text = f"{window_s} s" if window_s else f"{settings['smoothing_frames']} frames"

    log_path = None
    if is_camera and not args.no_display:
        log_dir = RESULTS_DIR / "live_tests"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = live_log_path(log_dir, f"{datetime.now():%Y%m%d}")
    intended = None
    show_bars, show_crop = True, True
    fps, last = 0.0, time.perf_counter()
    misses, frame_no = 0, 0
    boxes = []                                   # last detected boxes (reused between detections)
    fps_log, face_fps_log, detect_log, model_log = [], [], [], []  # for the session summary at the end

    print(f"Model: {recogniser.deployment['experiment']} ensemble of {len(recogniser.models)} "
          f"(hashes verified) | input: {description}")
    print(f"Uncertain below: {threshold if threshold is not None else 'not set'} | smoothing: "
          f"{smoothing_text} | crop margin: {settings['crop_margin']}")
    print(f"Detector: {detector.name}, every {args.detect_every} frame(s) | PyTorch threads: {threads}")
    if not args.no_display:
        print("Keys: q/Esc quit | 1-7 intended expression | space log row | p bars | c crop | s screenshot")
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if not is_camera:
                    break                                   # end of video file
                misses += 1
                if misses > 30:
                    print("[STOP] The camera stopped sending frames.")
                    return 1
                continue
            misses = 0
            frame_no += 1
            if is_camera and not args.no_mirror:
                frame = cv2.flip(frame, 1)                  # mirror view, like a selfie camera
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if should_detect(frame_no, args.detect_every):
                start = time.perf_counter()
                boxes = detector.detect(frame, gray, settings["min_face_size"], settings["max_faces"])
                detect_log.append((time.perf_counter() - start) * 1000)
            results = []
            if boxes:
                inputs = [to_model_input(crop_face(gray, b, settings["crop_margin"])) for b in boxes]
                start = time.perf_counter()
                probs = recogniser.predict(inputs)
                model_log.append((time.perf_counter() - start) * 1000)
                smoothed = tracker.update(boxes, probs)
                results = list(zip(boxes, inputs, smoothed))
            else:
                tracker.update([], [])

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if fps else 1.0 / max(now - last, 1e-6)
            last = now
            if frame_no > 30:                                # skip the start-up frames
                fps_log.append(fps)
                if results:                                  # frames with a face (model ran)
                    face_fps_log.append(fps)
            for log in (fps_log, face_fps_log, detect_log, model_log):
                if len(log) > 5000:
                    del log[:1000]

            if args.no_display:
                if results and frame_no % args.print_every == 0:
                    text, *_ = label_for(results[0][2], names, threshold)
                    print(f"frame {frame_no}: {text} | {len(results)} face(s) | {fps:.1f} FPS")
                if args.max_frames and frame_no >= args.max_frames:
                    break
                continue

            # ---- draw ------------------------------------------------------------
            # Panels first, face boxes and labels last, so a label is never hidden under a panel.
            if results:
                if show_bars:
                    draw_prob_bars(frame, results[0][2], names)
                if show_crop:
                    preview = cv2.cvtColor(cv2.resize(results[0][1], (120, 120), interpolation=cv2.INTER_NEAREST),
                                           cv2.COLOR_GRAY2BGR)
                    frame[10:130, frame.shape[1] - 130:frame.shape[1] - 10] = preview
                    put_text(frame, "model input", (frame.shape[1] - 128, 145), 0.4, WHITE, 1, bg=BLACK)
            for box, face48, probs in results:
                x, y, w, h = box
                text, _, _, uncertain = label_for(probs, names, threshold)
                colour = AMBER if uncertain else GREEN
                cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
                put_text(frame, text, (x, max(y - 8, 20)), 0.7, BLACK, 2, bg=colour)
            if not results:
                put_text(frame, "No face detected - face the camera, good front lighting", (10, 30), 0.6,
                         WHITE, 1, bg=BLACK)
            status = f"{fps:4.1f} FPS"
            if log_path is not None:
                status += f" | intended: {names[intended] if intended is not None else '- (press 1-7)'}"
            put_text(frame, status, (10, frame.shape[0] - 32), 0.55, WHITE, 1, bg=BLACK)
            put_text(frame, "Visible expression, not emotion | q quit 1-7 space p c s", (10, frame.shape[0] - 10),
                     0.45, WHITE, 1, bg=BLACK)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:      # window closed with X
                break
            if ord("1") <= key <= ord("7"):
                intended = key - ord("1")
                print(f"Intended expression: {names[intended]}")
            elif key == ord("p"):
                show_bars = not show_bars
            elif key == ord("c"):
                show_crop = not show_crop
            elif key == ord("s"):
                shot_dir = RESULTS_DIR / "app_screenshots"
                shot_dir.mkdir(parents=True, exist_ok=True)
                path = shot_dir / f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(str(path), frame)
                print(f"Saved {path.relative_to(PROJECT_ROOT)}")
            elif key == ord(" ") and log_path is not None:
                if not results:
                    print("Not logged: no face detected.")
                elif intended is None:
                    print("Not logged: press 1-7 first to set the intended expression.")
                else:
                    text, top, conf, uncertain = label_for(results[0][2], names, threshold)
                    order = np.argsort(results[0][2])[::-1]
                    new_file = not log_path.exists()
                    with open(log_path, "a", newline="", encoding="utf-8") as handle:
                        writer = csv.writer(handle)
                        if new_file:
                            writer.writerow(LOG_HEADER)
                        writer.writerow([datetime.now().isoformat(timespec="seconds"), args.tester,
                                         args.condition, names[intended], names[top], round(conf, 3),
                                         uncertain, names[top] == names[intended], names[order[1]],
                                         round(float(results[0][2][order[1]]), 3), round(fps, 1), len(results),
                                         detector.name, args.detect_every, threads, smoothing_text])
                    print(f"Logged: intended {names[intended]}, predicted {text}")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.no_display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
    if fps_log:
        face_text = (f"{np.mean(face_fps_log):.1f} FPS with a face (min {np.min(face_fps_log):.1f}), "
                     if face_fps_log else "no face seen, ")
        print(f"Session: {face_text}{np.mean(fps_log):.1f} FPS overall | detection "
              f"{np.median(detect_log) if detect_log else 0:.1f} ms ({detector.name}, every {args.detect_every}) | "
              f"model {np.median(model_log) if model_log else 0:.1f} ms | threads {threads}")
    if log_path is not None and log_path.exists():
        print(f"Live-test log: {log_path.relative_to(PROJECT_ROOT)}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time facial expression recognition (Phase 7).")
    parser.add_argument("--check", action="store_true", help="setup check only (no window)")
    parser.add_argument("--check-cameras", type=int, default=3, help="camera indices tried by --check")
    parser.add_argument("--camera", type=int, default=0, help="camera index (0 = built-in webcam)")
    parser.add_argument("--source", default=None, help="video file instead of a camera")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--uncertain-threshold", type=float, default=None,
                        help="override the threshold chosen on validation (configs/app.yaml)")
    parser.add_argument("--tester", default="", help="name recorded in the live-test log")
    parser.add_argument("--condition", default="", help="e.g. 'daylight', 'dim', 'glasses' (live-test log)")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--no-display", action="store_true", help="no window (for video files or tests)")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--print-every", type=int, default=10)
    # Stage 7B options (defaults come from configs/app.yaml or DEFAULTS)
    parser.add_argument("--detector", choices=["haar", "yunet"], default=None,
                        help="face detector (default haar; yunet needs models/" + YUNET_FILE + ")")
    parser.add_argument("--yunet-model", default=None, help="path of the YuNet .onnx file")
    parser.add_argument("--detect-every", type=int, default=None, help="detect faces every N frames (default 2)")
    parser.add_argument("--threads", type=int, default=None, help="PyTorch CPU threads (0 = default)")
    parser.add_argument("--smoothing-seconds", type=float, default=None,
                        help="smoothing window in seconds (default 0.5; 0 = use smoothing_frames)")
    args = parser.parse_args()
    settings = load_app_settings()
    for key in ("detector", "detect_every", "threads", "smoothing_seconds"):
        if getattr(args, key) is None:
            setattr(args, key, settings[key])
    args.detect_every = max(1, int(args.detect_every))
    if args.check:
        sys.exit(run_check(args, settings))
    try:
        sys.exit(run_app(args, settings))
    except (FileNotFoundError, RuntimeError) as error:     # missing file, camera or detector: no traceback
        sys.exit(f"[STOP] {error}")


if __name__ == "__main__":
    main()
