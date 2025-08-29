\
import cv2
import time
import math
import json
import random
import argparse
import numpy as np
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')

from collections import deque
from dataclasses import dataclass

# MediaPipe
import mediapipe as mp

# Optional texture helpers
from skimage.feature import local_binary_pattern

# ----------------------------
# Geometry helpers for FaceMesh
# ----------------------------

# Selected landmark indices (MediaPipe FaceMesh 468 landmarks)
# Eyes (a small robust subset for EAR):
LEFT_EYE = dict(
    outer=33, inner=133,
    up1=159, up2=160,
    dn1=145, dn2=144
)
RIGHT_EYE = dict(
    outer=362, inner=263,
    up1=386, up2=387,
    dn1=374, dn2=373
)

# Mouth central points + corners
MOUTH = dict(
    upper=13, lower=14, left=78, right=308
)

# Nose tip (approx) and face center proxy
NOSE_TIP = 1   # Works as a mid-upper reference; alternative: 4 or 2 depending on MP version
MID_FACE = 168 # Rough face center

# ----------------------------
# Config
# ----------------------------
@dataclass
class Config:
    ear_blink_thr: float = 0.21
    ear_blink_frames: int = 2          # frames below thr to count a blink
    ear_double_blink_gap_s: float = 1.5

    mar_open_thr: float = 0.55         # "mouth open" threshold (MAR)
    smile_widen_ratio: float = 1.06    # mouth width vs baseline for "smile/widen"

    pose_move_thr_px: float = 3.5      # motion threshold (nose/center drift, pixels)
    stability_window: int = 10         # frames to evaluate micro-movement

    texture_min_lap_var: float = 35.0  # Laplacian variance minimum inside face ROI

    # Pseudo-depth thresholds (MediaPipe FaceMesh z is relative; smaller/more negative ~ closer)
    pdepth_min_spread: float = 0.006   # min z range across key landmarks (nose/eyes/cheeks)
    pdepth_nose_protrusion: float = 0.010  # mean_cheek_z - nose_z must exceed this

    active_timeout_s: float = 7.0      # seconds allowed per challenge
    active_steps: int = 2              # number of random challenges per session

    # Scoring weights (sum to ~1.0)
    w_blink: float = 0.30
    w_mouth: float = 0.18
    w_motion: float = 0.17
    w_texture: float = 0.15
    w_pdepth: float = 0.20

# ----------------------------
# Utility functions
# ----------------------------
def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def eye_aspect_ratio(land, eye_idx, image_w, image_h):
    """EAR using 4 vertical points and 2 corners from MediaPipe indices."""
    try:
        p_outer = (land[eye_idx['outer']].x * image_w, land[eye_idx['outer']].y * image_h)
        p_inner = (land[eye_idx['inner']].x * image_w, land[eye_idx['inner']].y * image_h)
        p_up1   = (land[eye_idx['up1']].x   * image_w, land[eye_idx['up1']].y   * image_h)
        p_up2   = (land[eye_idx['up2']].x   * image_w, land[eye_idx['up2']].y   * image_h)
        p_dn1   = (land[eye_idx['dn1']].x   * image_w, land[eye_idx['dn1']].y   * image_h)
        p_dn2   = (land[eye_idx['dn2']].x   * image_w, land[eye_idx['dn2']].y   * image_h)

        # Vertical distances (two pairs), horizontal distance (corners)
        v1 = euclidean(p_up1, p_dn1)
        v2 = euclidean(p_up2, p_dn2)
        h  = euclidean(p_outer, p_inner)

        if h <= 1e-6:
            return 0.0
        return (v1 + v2) / (2.0 * h)
    except Exception:
        return 0.0

def mouth_aspect_ratio(land, image_w, image_h):
    """MAR using center upper/lower and left/right corners."""
    try:
        up   = (land[MOUTH['upper']].x * image_w, land[MOUTH['upper']].y * image_h)
        low  = (land[MOUTH['lower']].x * image_w, land[MOUTH['lower']].y * image_h)
        left = (land[MOUTH['left'] ].x * image_w, land[MOUTH['left'] ].y * image_h)
        right= (land[MOUTH['right']].x * image_w, land[MOUTH['right']].y * image_h)

        v = euclidean(up, low)
        h = euclidean(left, right)
        if h <= 1e-6:
            return 0.0
        return v / h
    except Exception:
        return 0.0

def mouth_width(land, image_w, image_h):
    try:
        left = (land[MOUTH['left'] ].x * image_w, land[MOUTH['left'] ].y * image_h)
        right= (land[MOUTH['right']].x * image_w, land[MOUTH['right']].y * image_h)
        return euclidean(left, right)
    except Exception:
        return 0.0

def nose_point(land, image_w, image_h):
    try:
        p = (land[NOSE_TIP].x * image_w, land[NOSE_TIP].y * image_h)
        return p
    except Exception:
        return None

def face_center(land, image_w, image_h):
    try:
        p = (land[MID_FACE].x * image_w, land[MID_FACE].y * image_h)
        return p
    except Exception:
        return None

def laplacian_var(gray_roi):
    return cv2.Laplacian(gray_roi, cv2.CV_64F).var()

def lbp_hist(gray_roi, P=8, R=1):
    lbp = local_binary_pattern(gray_roi, P, R, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, P+3), range=(0, P+2), density=True)
    return hist

# ----------------------------
# Scoring logic
# ----------------------------
def score_components(cfg: Config, blink_ok, mouth_move_ok, motion_ok, texture_ok, pdepth_ok):
    # Convert booleans to partial scores
    s_blink = 1.0 if blink_ok else 0.0
    s_mouth = 1.0 if mouth_move_ok else 0.0
    s_motion= 1.0 if motion_ok else 0.0
    s_text = 1.0 if texture_ok else 0.0
    s_pdepth = 1.0 if pdepth_ok else 0.0

    # Weighted sum to 0..1
    s = (cfg.w_blink * s_blink +
         cfg.w_mouth * s_mouth +
         cfg.w_motion * s_motion +
         cfg.w_texture * s_text +
         cfg.w_pdepth * s_pdepth)

    live_score = int(round(100.0 * s))
    if live_score >= 75:
        label = "live"
    elif live_score >= 50:
        label = "uncertain"
    else:
        label = "spoof"
    return live_score, label, dict(blink=s_blink, mouth=s_mouth, motion=s_motion, texture=s_text, pdepth=s_pdepth)

# ----------------------------
# Active challenge engine
# ----------------------------
CHALLENGES = ["BLINK", "OPEN_MOUTH", "TURN_LEFT", "TURN_RIGHT", "SMILE"]

@dataclass
class ChallengeState:
    steps: list = None
    idx: int = 0
    status: str = "idle"   # idle, running, passed, failed
    deadline: float = 0.0
    base_mouth_width: float = 0.0

    def start(self, steps, timeout_s):
        self.steps = steps
        self.idx = 0
        self.status = "running"
        self.deadline = time.time() + timeout_s
        self.base_mouth_width = 0.0

    def current(self):
        if self.steps and self.idx < len(self.steps):
            return self.steps[self.idx]
        return None

# ----------------------------
# Main application
# ----------------------------
def run(camera_index=0, width=960, height=540, use_pdepth=True, pdepth_debug=False):
    cfg = Config()

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # State
    ear_below = 0
    blinks = 0
    last_blink_time = 0

    ear_hist = deque(maxlen=15)
    mar_hist = deque(maxlen=15)
    mouth_width_baseline = None

    motion_hist = deque(maxlen=cfg.stability_window)  # holds nose positions
    texture_ok_hist = deque(maxlen=10)

    active = False
    ch = ChallengeState()

    session_start = time.time()
    last_save = {}
    window_name = "Liveness Detection (C=toggle passive/active, R=reset, S=save, Q=quit)"

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed.")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        res = face_mesh.process(rgb)

        face_found = res.multi_face_landmarks is not None

        blink_ok = False
        mouth_move_ok = False
        motion_ok = False
        texture_ok = False
        pdepth_ok = False
        pdepth_z_spread = None
        pdepth_nose_protrusion = None

        if face_found:
            land = res.multi_face_landmarks[0].landmark

            # ---------- EAR / Blink
            left_ear  = eye_aspect_ratio(land, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(land, RIGHT_EYE, w, h)
            ear = (left_ear + right_ear) / 2.0
            ear_hist.append(ear)

            if ear < cfg.ear_blink_thr:
                ear_below += 1
            else:
                if ear_below >= cfg.ear_blink_frames:
                    # blink event
                    now = time.time()
                    # Double-blink check window
                    if now - last_blink_time <= cfg.ear_double_blink_gap_s:
                        blinks += 1  # count as another blink
                    else:
                        blinks += 1
                    last_blink_time = now
                ear_below = 0

            blink_ok = blinks >= 1

            # ---------- MAR / Mouth
            mar = mouth_aspect_ratio(land, w, h)
            mar_hist.append(mar)

            # baseline mouth width
            mw = mouth_width(land, w, h)
            if mouth_width_baseline is None and mw > 1:
                mouth_width_baseline = mw
            widen_ratio = (mw / max(mouth_width_baseline, 1e-6)) if mouth_width_baseline else 1.0
            mouth_move_ok = (mar >= cfg.mar_open_thr) or (widen_ratio >= cfg.smile_widen_ratio)

            # ---------- Micro movement (nose / center drift over frames)
            nose = nose_point(land, w, h)
            center = face_center(land, w, h)
            ref_pt = nose if nose is not None else center
            if ref_pt is not None:
                motion_hist.append(ref_pt)
                if len(motion_hist) >= 3:
                    # Compute mean distance from the first
                    base = np.array(motion_hist[0])
                    dists = [np.linalg.norm(np.array(p) - base) for p in motion_hist]
                    motion_ok = (np.max(dists) >= cfg.pose_move_thr_px)

            # ---------- Texture (Laplacian + LBP) within a tight face ROI
            # ---------- Pseudo-depth (MediaPipe z)
            # Use a small set of stable landmarks: nose tip, eye corners, cheek points
            pdepth_ok = False
            try:
                z_nose = land[NOSE_TIP].z
                z_l_eye = land[LEFT_EYE['outer']].z
                z_r_eye = land[RIGHT_EYE['outer']].z
                # Cheek (approx): 234 (left), 454 (right) — if unavailable, fall back to eye inners
                idx_cheek_L, idx_cheek_R = 234, 454
                z_cheek_l = land[idx_cheek_L].z if idx_cheek_L < len(land) else land[LEFT_EYE['inner']].z
                z_cheek_r = land[idx_cheek_R].z if idx_cheek_R < len(land) else land[RIGHT_EYE['inner']].z

                zs = np.array([z_nose, z_l_eye, z_r_eye, z_cheek_l, z_cheek_r], dtype=float)
                z_spread = float(np.max(zs) - np.min(zs))  # range; larger if truly 3D face
                mean_cheeks = (z_cheek_l + z_cheek_r) / 2.0
                nose_protrusion = float(mean_cheeks - z_nose)  # > 0 if nose closer (more negative)

                pdepth_z_spread = z_spread
                pdepth_nose_protrusion = nose_protrusion

                # Two simple rules for 3D-ness
                cond_spread = z_spread >= cfg.pdepth_min_spread
                cond_nose = nose_protrusion >= cfg.pdepth_nose_protrusion
                pdepth_ok = bool(cond_spread and cond_nose) if use_pdepth else False
            except Exception:
                pdepth_ok = False

            # Build a ROI around facial bounds (use eyes + mouth + nose extents)
            xs = [int(land[i].x * w) for i in [LEFT_EYE['outer'], LEFT_EYE['inner'], RIGHT_EYE['outer'], RIGHT_EYE['inner'], MOUTH['left'], MOUTH['right'], NOSE_TIP, MID_FACE]]
            ys = [int(land[i].y * h) for i in [LEFT_EYE['outer'], LEFT_EYE['inner'], RIGHT_EYE['outer'], RIGHT_EYE['inner'], MOUTH['left'], MOUTH['right'], NOSE_TIP, MID_FACE]]
            x1, x2 = max(0, min(xs)-20), min(w, max(xs)+20)
            y1, y2 = max(0, min(ys)-40), min(h, max(ys)+40)
            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                lapv = laplacian_var(gray)
                texture_ok = lapv >= cfg.texture_min_lap_var
                texture_ok_hist.append(1 if texture_ok else 0)

            # ---------- Active challenge engine
            if active:
                if ch.status == "idle":
                    steps = random.sample(CHALLENGES, k=cfg.active_steps)
                    ch.start(steps, cfg.active_timeout_s)
                    mouth_width_baseline = mw  # refresh baseline for smile
                elif ch.status == "running":
                    current = ch.current()
                    remain = ch.deadline - time.time()

                    satisfied = False
                    if current == "BLINK":
                        # Require a NEW blink during the step window
                        satisfied = (ear < cfg.ear_blink_thr) or (time.time() - last_blink_time < 0.7)
                    elif current == "OPEN_MOUTH":
                        satisfied = mar >= cfg.mar_open_thr
                    elif current == "TURN_LEFT":
                        # nose x < face center x by small margin
                        if nose and center:
                            satisfied = (nose[0] < center[0] - 6)
                    elif current == "TURN_RIGHT":
                        if nose and center:
                            satisfied = (nose[0] > center[0] + 6)
                    elif current == "SMILE":
                        if mouth_width_baseline and mw > 0:
                            satisfied = (mw / mouth_width_baseline) >= cfg.smile_widen_ratio

                    if satisfied:
                        ch.idx += 1
                        if ch.idx >= len(ch.steps):
                            ch.status = "passed"
                        else:
                            ch.deadline = time.time() + cfg.active_timeout_s
                    else:
                        if remain <= 0:
                            ch.status = "failed"

        # ----------------------
        # Score (passive only)
        # ----------------------
        cfg_local = Config()
        if not use_pdepth:
            cfg_local.w_pdepth = 0.0
        live_score, label, parts = score_components(cfg_local, blink_ok, mouth_move_ok, motion_ok, texture_ok, pdepth_ok)

        # ----------------------
        # HUD / Drawing
        # ----------------------
        hud = frame.copy()
        cv2.rectangle(hud, (0, 0), (w, 90), (16, 16, 16), -1)
        cv2.putText(hud, f"Liveness: {live_score:3d}  [{label}]", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0) if label=="live" else (0,165,255) if label=="uncertain" else (0,0,255), 2)

        cv2.putText(hud, f"EAR~blink: {parts['blink']:.0f}  MAR/mouth: {parts['mouth']:.0f}  Motion: {parts['motion']:.0f}  Texture: {parts['texture']:.0f}  PDepth: {parts['pdepth']:.0f}", (12, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        mode_txt = "ACTIVE" if active else "PASSIVE"
        cv2.putText(hud, f"Mode: {mode_txt}   [Q=quit  C=toggle  R=reset  S=save]", (12, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)


        # Pseudo-depth debug overlay
        if pdepth_debug:
            dbg = f"z_spread: {pdepth_z_spread:.4f}  nose_protrusion: {pdepth_nose_protrusion:.4f}" if (pdepth_z_spread is not None and pdepth_nose_protrusion is not None) else "z_spread: -  nose_protrusion: -"
            cv2.putText(hud, dbg, (12, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,255,255), 1)

                # Active challenge overlay
        if active:
            cv2.rectangle(hud, (0, h-100), (w, h), (16, 16, 48), -1)
            if ch.status in ("idle", "running"):
                current = ch.current() if ch.steps else None
                steps_str = " -> ".join(ch.steps) if ch.steps else "-"
                remain = max(0.0, ch.deadline - time.time()) if ch.status == "running" else 0.0
                cv2.putText(hud, f"Challenge [{ch.idx+1}/{len(ch.steps)}]: {current}   (time left: {remain:0.1f}s)", (12, h-64),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                cv2.putText(hud, f"Sequence: {steps_str}", (12, h-28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 1)
            elif ch.status == "passed":
                cv2.putText(hud, "ACTIVE CHALLENGE PASSED", (12, h-48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
            elif ch.status == "failed":
                cv2.putText(hud, "ACTIVE CHALLENGE FAILED (press C to retry)", (12, h-48), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        cv2.imshow("Liveness Detection (C=toggle passive/active, R=reset, S=save, Q=quit)", hud)

        # ----------------------
        # Keys
        # ----------------------
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q')):
            break
        elif key in (ord('c'), ord('C')):
            active = not active
            ch = ChallengeState()  # reset state
        elif key in (ord('r'), ord('R')):
            ear_below = 0
            blinks = 0
            last_blink_time = 0
            ear_hist.clear(); mar_hist.clear()
            motion_hist.clear(); texture_ok_hist.clear()
            mouth_width_baseline = None
            ch = ChallengeState()
        elif key in (ord('s'), ord('S')):
            # Save a minimal report
            now = time.strftime("%Y%m%d-%H%M%S")
            report = {
                "timestamp": now,
                "mode": "active" if active else "passive",
                "score": live_score,
                "label": label,
                "parts": parts,
                "active_status": ch.status if active else None,
                "active_steps": ch.steps if active else None,
            }
            with open(f"liveness_report_{now}.json", "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            last_save = report
            print("Saved:", f"liveness_report_{now}.json")

    cap.release()
    cv2.destroyAllWindows()

    # Print a short session summary
    dur = time.time() - session_start
    summary = {
        "duration_s": round(dur, 1),
        "last_score": last_save.get("score") if last_save else None,
        "last_label": last_save.get("label") if last_save else None,
    }
    print("Session summary:", json.dumps(summary))

# ----------------------------
# Entrypoint
# ----------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--no-pdepth", action="store_true", help="Disable pseudo-depth factor")
    ap.add_argument("--pdepth-debug", action="store_true", help="Show live pseudo-depth metrics")
    args = ap.parse_args()
    run(camera_index=args.camera, width=args.width, height=args.height,
        use_pdepth=(not args.no_pdepth), pdepth_debug=args.pdepth_debug)
