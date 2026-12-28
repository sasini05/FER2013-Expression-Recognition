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

PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import cv2
except ImportError:
    sys.exit('OpenCV is not installed..run-  pip install "opencv-python>=4.10,<5"')

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

except AttributeError:
    pass

from src.config import CONFIGS_DIR, IMAGE_SIZE, NORM_STATS_JSON, RESULTS_DIR
from src.deployment import (deployed_probs, load_deployment, load_ensemble, predict_probs_per_model, preprocess_gray, verify_checkpoints)

APP_CONFIG= CONFIGS_DIR/"app.yaml"
CASCADE_FILE= "haarcascade_frontalface_default.xml"
YUNET_FILE= "face_detection_yunet_2023mar.onnx"
YUNET_PAGE= ("https://huggingface.co/opencv/face_detection_yunet/tree/main (or "
              "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)")
WINDOW= "FER2013 - real-time expression recognition (q - quit)"
SPEED_CSV = RESULTS_DIR/"tables"/"app_speed.csv"
DEFAULT= {"uncertain_threshold":None, "crop_margin": 0.10, "smoothing_frames": 8, "min_face_size":60, "max_faces":3, "smoothing_seconds": 0.5, "detect_every":2, "detector":"haar", "threads":0}
LOG_HEADER=["timestamp", "tester", "condition", "intended", "predicted", "confidence", "uncertain", "correct", "second", "second_conf", "fps", "faces", "detector", "detect_every", "threads", "smoothing"]
WHITE, BLACK, GREEN, AMBER, GREY=(255, 255, 255), (0,0,0), (60,180,75),(0,170,255),(160,160,160)

def load_app_settings() -> dict:
    setting=dict(DEFAULT)
    if APP_CONFIG.exists():
        with open(APP_CONFIG, encoding="utf-8") as handle:
            setting.update({k:v for k,v in (yaml.safe_load(handle) or {}).items() if k in DEFAULT})
    return setting

def find_cascade()-> str:
    candi=[]
    if hasattr(cv2, "data"):
        candi.append(Path(cv2.data.haarcascades)/CASCADE_FILE)
    candi.append(PROJECT_ROOT/"app"/CASCADE_FILE)
    for path in candi:
        if path.exists():
            return str(path)
    raise FileNotFoundError(
        f"{CASCADE_FILE} not found. Run-pip install \"opencv-python>=4.10,<5\" "
    )


def camera_backend()-> list:
    sys= platform.system()
    if sys == "Windows":
        names=["CAP_DSHOW","CAP_MSMF","CAP_ANY"]
    elif sys=="Darwin":
        names=["CAP_AVFOUNDATION", "CAP_ANY"]
    else:
        names=["CAP_V4L2", "CAP_ANY"]

    return [(n, getattr(cv2,n)) for n in names if hasattr(cv2, n)]

def open_source(src, w:int=640, h:int=480 ):
    if isinstance(src, str) and not src.isdigit():
        cap=cv2.VideoCapture(src)
        if cap.isOpened() and cap.read()[0]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return cap, f"video file {src}"
        raise RuntimeError(f"Cannot read video file: {src}")
    idx=int(src)

    for n, be in camera_backend():
        cap=cv2.VideoCapture(idx, be)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            ok,_=cap.read()
            if ok:
                return cap, f"camera {idx} ({n})"
        cap.release()
    raise RuntimeError(
        f"Camera {idx} could not be opened"
    )


def load_norm_stats() -> tuple:
    stats=json.loads(Path(NORM_STATS_JSON).read_text())
    return float(stats["mean"]), float(stats["std"])

def find_yunet(path=None)-> Path:
    candi=Path(path) if path else PROJECT_ROOT/"models"/YUNET_FILE
    if not candi.is_absolute():
        candi=PROJECT_ROOT/candi
    if not candi.exists():
        raise FileNotFoundError(f"YuNet file not found: {candi} download {YUNET_FILE} from {YUNET_PAGE} and put in models/")
    return candi

def configure_threads(thr:int)->int:
    if thr and thr>0:
        torch.set_num_threads(int(thr))
    return torch.get_num_threads()

def should_detect(frm:int, e:int)-> bool:
    return e<=1 or (frm-1) % e ==0

def live_log_path(lg_dir: Path, day:str) -> Path:
    pth=lg_dir/f"live_test_{day}.csv"
    if pth.exists():
        with open(pth, encoding="utf-8") as handle:
            if handle.readline().strip().split(",") != LOG_HEADER:
                return lg_dir/f"live_test_{day}_b.csv"
    return pth



def crop_face(gry:np.ndarray, box, margin: float)->np.ndarray:
    x,y,w,h=[int(v) for v in box]
    side=int(round(max(w,h)*(1+2*margin)))
    cx, cy= x+w/2, y+h/2
    x0, y0= int(round(cx-side/2)), int(round(cy-side/2))
    x1,y1= x0+side, y0+side
    h,w=gry.shape[:2]
    pad=max(0, -x0, -y0, x1-w, y1-h)
    if pad:
        gry=cv2.copyMakeBorder(gry,pad,pad,pad,pad,cv2.BORDER_REPLICATE)
        x0,y0,x1,y1= x0+pad, y0+pad, x1+pad, y1+pad
    return gry[y0:y1, x0:x1]

def model_inp(face_gry:np.ndarray)-> np.ndarray:
    return cv2.resize(face_gry, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


class FaceTracker:
    MAX_HIST=120
    def __init__(self, frm:int=8, max_missing:int=10, wind_s:float=None):
        self.frames, self.max_missing= frm, max_missing
        self.wind_s = wind_s if wind_s else None
        self.tracks=[]

    def update(self, boxes, probs, now: float=None)-> list:
        now=time.perf_counter() if now is None else now
        for trk in self.tracks:
            trk["missing"] +=1
        smooth=[]
        for b,p in zip(boxes, probs):
            x,y,w,h=b
            centre=np.array([x+w/2, y+h/2])
            best, best_dist=None, 0.6 * max(w,h)
            for t in self.tracks:
                dist= float(np.linalg.norm(t["centre"]-centre))
                if t["missing"] > 0 and dist< best_dist:
                    best, best_dist = t, dist
            if best is None:
                size= self.MAX_HIST if self.wind_s else self.frames
                best= {"history": deque(maxlen=size)}
                self.tracks.append(best)

            best.update(centre=centre, missing=0)
            history= best["history"]
            history.append((now, np.asarray(p, dtype=np.float64)))
            if self.wind_s:
                while len(history) > 1 and now - history[0][0] > self.wind_s:
                    history.popleft()

            smooth.append(np.mean([q for _, q in history], axis=0))

        self.tracks=[y for y in self.tracks if y["missing"] <=self.max_missing]
        return smooth


class ExpressionRecognizer:
    def __init__(self, device: str="cpu"):
        self.device=torch.device(device)
        self.deployment=load_deployment()
        self.models= load_ensemble(self.deployment, self.device)
        self.class_names= self.deployment["class_names"]
        self.mean, self.std= load_norm_stats()

    def predict(self, f_48:list) -> np.ndarray:
        x= preprocess_gray(np.stack(f_48), self.mean, self.std)
        per_model= predict_probs_per_model(self.models, x, self.device)
        return deployed_probs(self.deployment, per_model, calibrated=True)

def detect_faces(detector, gray:np.ndarray, min_:int, max_:int):
    scale=min(1.0, 320 / gray.shape[1])
    small=cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale<1 else gray
    small=cv2.equalizeHist(small)
    min_side=max(20, int(min_*scale))
    found=detector.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
    boxes=[tuple(int(round(v/scale)) for v in b) for b in found]
    boxes.sort(key=lambda b:b[2]*b[3], reverse=True)
    return boxes[:max_]


def yunet_to_boxes(faces, scale:float, min_: int, max_:int)-> list:
    if faces is None or len(faces)==0:
        return []

    boxes=[]
    for r in np.asarray(faces, dtype=np.float32):
        x,y,w,h=(float(v)/scale for v in r[:4])
        if min(w,h)>= min_:
            boxes.append((int(round(x)), int(round(y)), int(round(w)), int(round(h))))
    boxes.sort(key=lambda b:b[2] * b[3], reverse=True)
    return boxes[:max_]



class HaarDetector:
    name= "haar"
    def __init__(self):
        self.cascade=cv2.CascadeClassifier(find_cascade())


    def detect(self, frame_bgr, gray, min_:int, max_:int):
        return detect_faces(self.cascade, gray, min_, max_)

class YuNetDetector:

    name="yunet"
    WIDTH=320
    def __init__(self, model_path=None, score_thresh:float=0.7):
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("No FaceDetectorYN..need 4.8 or above")
        self.path= find_yunet(model_path)
        self.net=cv2.FaceDetectorYN.create(str(self.path), "", (self.WIDTH, 240), score_thresh, 0.3, 5000)
        self.size=None

    def detect(self, frame_bgr, gry, min_:int, max_:int) -> list:
        scale= min(1.0, self.WIDTH/ frame_bgr.shape[1])
        small=(cv2.resize(frame_bgr,None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
               if scale <1 else frame_bgr)
        h,w=small.shape[:2]
        if self.size!= (w,h):
            self.net.setInputSize((w,h))
            self.size=(w,h)
        _, faces= self.net.detect(small)
        return yunet_to_boxes(faces, scale, min_, max_)
    

def build_detector(name:str, yunet_model=None):
    if name=="yunet":
        return YuNetDetector(yunet_model)
    if name == "haar":
        return HaarDetector()

    raise ValueError(f"Unknown detector {name}")




def put_text(img, txt, org, scale=0.6, clr=WHITE, thickness=1, bg=None):
    (tw, th),base= cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x,y=org
    if bg is not None:
        cv2.rectangle(img, (x-3, y-th-5), (x+tw+3, y+base+1), bg, -1)
    cv2.putText(img, txt, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, clr, thickness, cv2.LINE_AA)


def label_for(probs, class_name, thresh):
    top= int(np.argmax(probs))
    conf=float(probs[top])
    uncertain=thresh is not None and conf<thresh
    text=f"Uncertain({class_name[top]}? {conf:.0%})" if uncertain else f"{class_name[top].capitalize()} {conf:.0%}"
    return text, top, conf, uncertain

def draw_prob_bars(img, probs, class_names, x0=10, y0=40):
    for i, (name, p) in enumerate(zip(class_names, probs)):
        y=y0+i*20
        cv2.rectangle(img, (x0+75, y-11), (x0+75+int(120*p),y+3),GREEN,-1)
        cv2.rectangle(img, (x0+75, y-11), (x0+195,y+3),GREY,1)
        put_text(img, f"{name[:8]}", (x0,y),0.45, WHITE, 1, bg=BLACK)
        put_text(img, f"{p:.0%}", (x0+200,y),0.45, WHITE, 1, bg=BLACK)



def median_ms(fn, repeats:int=30, warmup:int=5)-> float:
    for _ in range(warmup):
        fn()
    times=[]
    for _ in range(repeats):
        start=time.perf_counter()
        fn()
        times.append((time.perf_counter()-start)*1000)
    return float(np.median(times))

def save_speed_rows(rs:list, args, detect_ms) -> None:
    SPEED_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_file= not SPEED_CSV.exists()
    with open (SPEED_CSV, "a", newline="", encoding="utf-8") as handle:
        writer=csv.writer(handle)
        if new_file:
            writer.writerow(["date","tester", "os", "cpu_cores", "torch", "opencv" ,"threads", "model_ms_per_face", "detector", "detect_ms_per_frame"])

        for r in rs:
            writer.writerow([datetime.now().date().isoformat(), args.tester or "(not given)", f"{platform.system()} {platform.release()}",
                             os.cpu_count(), torch.__version__, cv2.__version__, r["threads"], r["model_ms_per_face"], args.detector, "" if detect_ms is None else round(detect_ms,1)])

        print(f" Speed results added to {SPEED_CSV.relative_to(PROJECT_ROOT)}")



def run_check(args, settings)-> int:
    probs=[]
    print("Checking FER2013 webcam app..")
    print(f"    Operating system: {platform.system()} {platform.release()}")
    print (f"   Python: {platform.python_version()}")
    print (f"   PyTorch: {torch.__version__}")
    print (f"   OpenCV: {cv2.__version__}")

    if not cv2.__version__.startswith("4."):
        probs.append('OpenCV must be 4.x')

    try:
        print(f"    Haar cascade: found ({find_cascade()})")
    except FileNotFoundError as error:
        probs.append(str(error))

    try:
        deploy=load_deployment()
        for path, _, actual, ok in verify_checkpoints(deploy):
            print(f"    Checkpoint  : {'OK ' if ok else 'FAIL '}{path}" + ("" if actual else " (missing)"))
            if not ok:
                probs.append(f"{path} missing or different from frozen file - copy 3 .pt files from drive")

    except FileNotFoundError as err:
        probs.append(str(err))
    if settings["uncertain_threshold"] is None:
        print("No confidence warning threshold configured")

    else:
        print(f"Confidence warning threshold- {settings['uncertain_threshold']}")


    try:
        print(f"YuNet model found - {find_yunet(args.yunet_model)}")
    except FileNotFoundError:
        msg= "YuNet mode not installed"
        print(msg)
        if args.detector=="yunet":
            probs.append(f"--detector yunet chosen but models/{YUNET_FILE} missing")

    print(f"settings: detector {args.detector}, detect every {args.detect_every} frames, smoothing {args.smoothing_seconds or 0}" + ("" if args.smoothing_seconds else f"({settings['smoothing_frames']} frames)" ))

    speed_r=[]
    if not probs:
        recog= ExpressionRecognizer(args.device)
        face=np.random.default_rng(0).integers(0,256,(IMAGE_SIZE,IMAGE_SIZE), dtype=np.uint8)
        def_threads= torch.get_num_threads()
        opt= sorted({t for t in (1,2,4, def_threads) if t<=(os.cpu_count() or 1)})
        print(f" Model: {len(recog.models)}-model ensemble; CPU cores:{os.cpu_count()} (PyTorch default {def_threads} threads)")
        
        for t in opt:
            torch.set_num_threads(t)
            ms=median_ms(lambda: recog.predict([face]))
            speed_r.append({"threads": t, "model_ms_per_face": round(ms,1)})
            print(f"{t} threads: {ms:.1f} ms/face")

        best=min(speed_r, key=lambda r: r["model_ms_per_face"])
        torch.set_num_threads(def_threads)
        print(f"fastest: {best['threads']} threads -> start app with --threads {best['threads']}" + (" (same as default)" if best["threads"]== def_threads else "") )
        if best["model_ms_per_face"] > 50:
            print("Slow CPU, app will run at lower frame rate")



    print("Cameras: ")
    working, sample=[], None
    for idx in range(args.check_cameras):
        try:
            cap, description = open_source(str(idx))
            ok, frame = cap.read()
            cap.release()
            if ok:
                working.append(idx)
                sample= frame if sample is None else sample
                print(f"{description} : OK, {frame.shape[1]}X{frame.shape[0]}")
        except RuntimeError:
            print(f" camera {idx}: not available")
    if not working:
         probs.append("No working camera found")


    detect_ms= None
    if sample is not None:
        try:
            detector=build_detector(args.detector, args.yunet_model)
            gray= cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
            detect_ms= median_ms(lambda: detector.detect(sample, gray, settings["min_face_size"], settings["max_faces"]), repeats=20)
            print(f"Face detection: {detect_ms:.1f} ms/frame ({args.detector})")
        except (FileNotFoundError, RuntimeError, cv2.error) as e:
            probs.append(f"Face detector {args.detector} failed: {e}")


    if speed_r:
        save_speed_rows(speed_r, args, detect_ms)

    print("\nResults:"+("PASS-start app with - python app/realtime_fer.py" + (f" --camera {working[0]}" if working and working[0] != 0 else "")if not probs else "FAIL"))
    for p in probs:
        print(f" - {p}")
    return 0 if not probs else 1




def run_app(args, sett)-> int:
    thresh= sett["uncertain_threshold"] if args.uncertain_threshold is None else args.uncertain_threshold
    thr=configure_threads(args.threads)
    recog=ExpressionRecognizer(args.device)
    names= recog.class_names
    detector= build_detector(args.detector, args.yunet_model)
    src= str(args.source) if args.source is not None else str(args.camera)
    cap, descrip= open_source(src)
    is_cam= src.isdigit()
    window_s= args.smoothing_seconds if args.smoothing_seconds else None
    tracker= FaceTracker(frm=sett["smoothing_frames"], wind_s=window_s)
    smoothing_txt= f"{window_s} s" if window_s else f"{sett['smoothing_frames']} frames" 

    log_pth= None
    if is_cam and not args.no_display:
        lg_dir= RESULTS_DIR/"live_tests"
        lg_dir.mkdir(parents=True, exist_ok=True)
        log_pth=live_log_path(lg_dir, f"{datetime.now():%Y%m%d}")
    intend= None
    show_bars, show_crop=True, True
    fps, last = 0.0, time.perf_counter()
    misses, frame_no=0,0
    boxes=[]
    fps_lg, face_fps_lg, detect_lg, model_lg = [],[],[],[]

    print(f"Loaded {recog.deployment['experiment']} ({len(recog.models)} models) (hashes verified) | input: {descrip}")
    print(f"Confidence threshold: {thresh if thresh is not None else 'not set'} | smoothing: {smoothing_txt} | crop margin: {sett['crop_margin']}")
    print(f"Face detector: {detector.name} | detection interval: {args.detect_every} frames | threads: {thr}")
    if not args.no_display:
        print("Quit - q/Esc |   1-7 intended expressions    |   space -log rows |   p-bars  |   c-crop  |   s-screenshot")
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)


    try:
        while True:
            ok,frm = cap.read()
            if not ok:
                if not is_cam:
                    break
                misses+=1
                if misses >30:
                    print("Camera stopped sending frames")
                    return 1

                continue
            misses=0
            frame_no+=1
            if is_cam and not args.no_mirror:
                frm=cv2.flip(frm,1)
            gry=cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)

            if should_detect(frame_no, args.detect_every):
                start=time.perf_counter()
                boxes=detector.detect(frm, gry, sett["min_face_size"], sett["max_faces"])
                detect_lg.append((time.perf_counter()-start)*1000)

            results=[]
            if boxes:
                inp=[model_inp(crop_face(gry, b, sett["crop_margin"])) for b in boxes]
                start=time.perf_counter()
                prob=recog.predict(inp)
                model_lg.append((time.perf_counter()-start)*1000)
                smoothed= tracker.update(boxes, prob)
                results=list(zip(boxes, inp, smoothed))

            else:
                tracker.update([],[])

            now=time.perf_counter()
            fps=0.9*fps+0.1*(1.0/max(now-last, 1e-6))if fps else 1.0/max(now-last, 1e-6)
            last=now
            if frame_no>30:
                fps_lg.append(fps)
                if results:
                    face_fps_lg.append(fps)
            for l in (fps_lg, face_fps_lg, detect_lg, model_lg):
                if len(l)>5000:
                    del l[:1000]

            if args.no_display:
                if results and frame_no % args.print_every==0:
                    text, *_=label_for(results[0][2], names, thresh)
                    print(f"Frame {frame_no}: {text} | {len(results)} faces | {fps:.1f} FPS")
                if args.max_frames and frame_no>= args.max_frames:
                    break
                continue


            if results:
                if show_bars:
                    draw_prob_bars(frm, results[0][2], names)
                if show_crop:
                    prev= cv2.cvtColor(cv2.resize(results[0][1], (120,120), interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
                    frm[10:130, frm.shape[1] - 130:frm.shape[1]-10]=prev
                    put_text(frm, "model_input", (frm.shape[1]-128, 145),0.4, WHITE, 1, bg=BLACK)

            for b, f48, pro in results:
                x,y,w,h=b
                text, _, _, uncertain= label_for(pro, names, thresh)
                color= AMBER if uncertain else GREEN
                cv2.rectangle(frm, (x,y), (x+w, y+h), color, 2)
                put_text(frm, text, (x, max(y-8, 20)), 0.7, BLACK, 2, bg=color)
            if not results:
                put_text(frm, "No face detected..try facing the camera with good lighting", (10,30), 0.6, WHITE, 1, bg=BLACK)
            status= f"{fps:4.1f} FPS"
            if log_pth is not None:
                status+= f" | intended: {names[intend] if intend is not None else '-(press1-7)'}"
            put_text(frm, status, (10, frm.shape[0]-32),0.55, WHITE, 1, bg=BLACK)
            put_text(frm, "Visible expression, not emotion | q quit/1-7 space p c s", (10, frm.shape[0]-10),0.45, WHITE, 1, bg=BLACK)
            cv2.imshow(WINDOW, frm)

            key=cv2.waitKey(1) & 0XFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) <1:
                break
            if ord("1") <= key <= ord("7"):
                intend = key - ord("1")
                print(f"Intended label set to: {names[intend]}")
            elif key == ord("p"):
                show_bars = not show_bars
            elif key == ord("c"):
                show_crop= not show_crop
            elif key == ord("s"):
                shot_dir= RESULTS_DIR/ "app_screenshots"
                shot_dir.mkdir(parents=True, exist_ok=True)
                path= shot_dir/f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(str(path),frm)
                print(f"Screenshot saved: {path.relative_to(PROJECT_ROOT)}")

            elif key== ord(" ") and log_pth is not None:
                if not results:
                    print("No face detected; nothing was logged")
                elif intend is None:
                    print("Choose intended expression (1-7) before logging")
                else:
                    txt, top, conf, uncertain= label_for(results[0][2], names, thresh)
                    order=np.argsort(results[0][2])[::-1]
                    n_file= not log_pth.exists()
                    with open(log_pth,"a",newline="",encoding="utf-8") as handle:
                        writer=csv.writer(handle)
                        if n_file:
                            writer.writerow(LOG_HEADER)
                        writer.writerow([datetime.now().isoformat(timespec="seconds"), args.tester, args.condition, names[intend], names[top],
                                            round(conf,3), uncertain, names[top]==names[intend], names[order[1]], round(float(results[0][2][order[1]]),3), round(fps,1),len(results),
                                            detector.name, args.detect_every, thr, smoothing_txt])
                    print(f"Live test row saved: intended{names[intend]}, predicted{txt}")

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.no_display:
            try: 
                cv2.destroyAllWindows()

            except cv2.error:
                pass
    if fps_lg:
        face_text= (f"{np.mean(face_fps_lg):.1f} FPS with a face (min {np.min(face_fps_lg):.1f}), " if face_fps_lg else "no face seen, ")
        print(f"Session: {face_text}{np.mean(fps_lg):.1f} FPS Overall | detection {np.median(detect_lg) if detect_lg else 0:.1f} ms ({detector.name}), every {args.detect_every}) | model {np.median(model_lg) if model_lg else 0:.1f} ms| threads{thr}")
    if log_pth is not None and log_pth.exists():
        print(f"Live test data saved: {log_pth.relative_to(PROJECT_ROOT)}")

    return 0


def main() -> None:
    parser= argparse.ArgumentParser(description="Real-time facial expression recognition (Phase 7)")
    parser.add_argument("--check", action="store_true", help="setup check only (no window)")
    parser.add_argument("--check-cameras", type=int, default=3, help="camera indices tried by --check") 
    parser.add_argument("--camera", type=int, default=0, help="camera indices tried by --check")
    parser.add_argument("--source", default=None, help="camera index (0=built in web cam)")       
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--uncertain-threshold", type=float, default=None, help="override the threshold chosen on validation (configs/app.yaml)")
    parser.add_argument("--tester", default="", help="name recorded in the live test log")
    parser.add_argument("--condition", default="", help="e.g 'daylight', 'dim', 'glasses' (live test log)")            
    parser.add_argument("--no-mirror", action="store_true")     
    parser.add_argument("--no-display", action="store_true", help="no window(for vid files / tests)")     
    parser.add_argument("--max-frames", type=int, default=0 )     
    parser.add_argument("--print-every", type=int, default=10)     
    parser.add_argument("--detector", choices=["haar","yunet"], default=None, help="face detector(default haar; yunet need models/" +YUNET_FILE+")")
    parser.add_argument("--yunet-model", default=None, help="path of the YuNet .onnx file")
    parser.add_argument("--detect-every", type=int, default=None, help="detect faces every N frames(default 2)")
    parser.add_argument("--threads", type=int, default=None, help="PyTorch CPU threads (0=default)")
    parser.add_argument("--smoothing-seconds", type=float, default=None, help="smoothing window in seconds (default 0.5; 0=use smoothing_frames)")


    args=parser.parse_args()
    setting= load_app_settings()
    for k in ("detector", "detect_every", "threads", "smoothing_seconds"):
        if getattr(args, k) is None:
            setattr(args, k, setting[k])
    args.detect_every= max(1, int(args.detect_every))
    if args.check:
        sys.exit(run_check(args, setting))
    try:
        sys.exit(run_app(args, setting))
    except (FileNotFoundError, RuntimeError) as e:
        sys.exit(str(e))

if __name__ == "__main__":
    main()








                


