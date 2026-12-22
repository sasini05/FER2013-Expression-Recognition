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

Run from the project root (any OS: Windows, macOS, Linux):
    python app/realtime_fer.py --check        # first time on each laptop: setup check, no window
    python app/realtime_fer.py                # start the webcam app
    python app/realtime_fer.py --camera 1     # use another camera
    python app/realtime_fer.py --tester Visha --condition "daylight"   # live testing (Phase 8)

Keys in the window:
    q or Esc   quit                         p   show/hide probability bars
    1-7        set the intended expression  c   show/hide the 48x48 model input
    space      log one live-test row        s   save a screenshot
"""

import argparse
import csv
import json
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
WINDOW = "FER2013 - real-time expression recognition (q to quit)"
DEFAULTS = {"uncertain_threshold": None, "crop_margin": 0.10, "smoothing_frames": 8,
            "min_face_size": 60, "max_faces": 3}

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
    """

    def __init__(self, frames: int = 8, max_missing: int = 10):
        self.frames, self.max_missing = frames, max_missing
        self.tracks = []          # dicts: centre, size, history (deque), missing

    def update(self, boxes, probs) -> list:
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
                best = {"history": deque(maxlen=self.frames)}
                self.tracks.append(best)
            best.update(centre=centre, missing=0)
            best["history"].append(np.asarray(p, dtype=np.float64))
            smoothed.append(np.mean(best["history"], axis=0))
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

    if not problems:
        recogniser = ExpressionRecognizer(args.device)
        face = np.random.default_rng(0).integers(0, 256, (IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        for _ in range(5):
            recogniser.predict([face])
        times = []
        for _ in range(30):
            start = time.perf_counter()
            recogniser.predict([face])
            times.append((time.perf_counter() - start) * 1000)
        ms = float(np.median(times))
        print(f"  Model speed  : {ms:.1f} ms per face (ensemble of {len(recogniser.models)})")
        if ms > 50:
            print("  Note: slow CPU - the app will still run, at a lower frame rate.")

    print("  Cameras      :")
    working = []
    for index in range(args.check_cameras):
        try:
            cap, description = open_source(str(index))
            ok, frame = cap.read()
            cap.release()
            if ok:
                working.append(index)
                print(f"    {description}: OK, {frame.shape[1]}x{frame.shape[0]}")
        except RuntimeError:
            print(f"    camera {index}: not available")
    if not working:
        problems.append("No working camera found (check permissions and that no other app is using it).")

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
    recogniser = ExpressionRecognizer(args.device)
    names = recogniser.class_names
    detector = cv2.CascadeClassifier(find_cascade())
    source = str(args.source) if args.source is not None else str(args.camera)
    cap, description = open_source(source)
    is_camera = source.isdigit()
    tracker = FaceTracker(frames=settings["smoothing_frames"])

    log_path = None
    if is_camera and not args.no_display:
        log_dir = RESULTS_DIR / "live_tests"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"live_test_{datetime.now():%Y%m%d}.csv"
    intended = None
    show_bars, show_crop = True, True
    fps, last = 0.0, time.perf_counter()
    misses, frame_no = 0, 0

    print(f"Model: {recogniser.deployment['experiment']} ensemble of {len(recogniser.models)} "
          f"(hashes verified) | input: {description}")
    print(f"Uncertain below: {threshold if threshold is not None else 'not set'} | smoothing: "
          f"{settings['smoothing_frames']} frames | crop margin: {settings['crop_margin']}")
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

            boxes = detect_faces(detector, gray, settings["min_face_size"], settings["max_faces"])
            results = []
            if boxes:
                inputs = [to_model_input(crop_face(gray, b, settings["crop_margin"])) for b in boxes]
                smoothed = tracker.update(boxes, recogniser.predict(inputs))
                results = list(zip(boxes, inputs, smoothed))
            else:
                tracker.update([], [])

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if fps else 1.0 / max(now - last, 1e-6)
            last = now

            if args.no_display:
                if results and frame_no % args.print_every == 0:
                    text, *_ = label_for(results[0][2], names, threshold)
                    print(f"frame {frame_no}: {text} | {len(results)} face(s) | {fps:.1f} FPS")
                if args.max_frames and frame_no >= args.max_frames:
                    break
                continue

            # ---- draw ------------------------------------------------------------
            for box, face48, probs in results:
                x, y, w, h = box
                text, _, _, uncertain = label_for(probs, names, threshold)
                colour = AMBER if uncertain else GREEN
                cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
                put_text(frame, text, (x, max(y - 8, 20)), 0.7, BLACK, 2, bg=colour)
            if results:
                if show_bars:
                    draw_prob_bars(frame, results[0][2], names)
                if show_crop:
                    preview = cv2.cvtColor(cv2.resize(results[0][1], (120, 120), interpolation=cv2.INTER_NEAREST),
                                           cv2.COLOR_GRAY2BGR)
                    frame[10:130, frame.shape[1] - 130:frame.shape[1] - 10] = preview
                    put_text(frame, "model input", (frame.shape[1] - 128, 145), 0.4, WHITE, 1, bg=BLACK)
            else:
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
                            writer.writerow(["timestamp", "tester", "condition", "intended", "predicted",
                                             "confidence", "uncertain", "correct", "second", "second_conf",
                                             "fps", "faces"])
                        writer.writerow([datetime.now().isoformat(timespec="seconds"), args.tester,
                                         args.condition, names[intended], names[top], round(conf, 3),
                                         uncertain, names[top] == names[intended], names[order[1]],
                                         round(float(results[0][2][order[1]]), 3), round(fps, 1), len(results)])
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
    args = parser.parse_args()
    settings = load_app_settings()
    sys.exit(run_check(args, settings) if args.check else run_app(args, settings))


if __name__ == "__main__":
    main()
