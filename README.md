# Liveness Detection App (OpenCV + MediaPipe, no dlib)

A simple but **production‑ready starter** for face liveness detection using only **OpenCV** and **MediaPipe**.
It supports **passive liveness** (blink, mouth movement, micro‑pose change, texture checks) and **active challenges**
(e.g., blink, open mouth, turn head left/right, smile). No dlib, no heavyweight deep models.

> ✅ Designed for Windows/macOS/Linux.  
> ✅ Works with laptop/web cameras.  
> ✅ Good baseline to extend for anti‑spoofing (print/video replay) use‑cases.

---

## 1) Quick Start

```bash
# 1) Create & activate a virtual env (Windows PowerShell)
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate

# 2) Install deps
pip install -r requirements.txt

# 3) Run
python liveness_app.py
```

If you have multiple cameras, change `--camera 1` (or another index).

---

## 2) Features

- **Passive checks** (no user prompt):
  - **Blink detection** via Eye Aspect Ratio (EAR) using MediaPipe FaceMesh.
  - **Mouth movement** via Mouth Aspect Ratio (MAR).
  - **Micro head pose/motion**: subtle movement of nose/eyes across frames.
  - **Texture signal** using Laplacian variance & LBP histogram on face ROI.

- **Active challenges** (randomised 2-step):
  - **Blink** (once or twice).
  - **Open mouth**.
  - **Turn head LEFT/RIGHT** (yaw estimate from eye/nose geometry).
  - **Smile / widen mouth** (mouth width increases vs baseline).

- **Final liveness score** (0–100) with labels: `spoof`, `uncertain`, `live`.

- **Keyboard controls**:  
  `Q` quit · `R` reset session · `C` toggle passive/active mode · `S` save JSON report

- **On‑screen HUD** shows metrics and challenge status.

---

## 3) Tuning (important)

Open `liveness_app.py` and look at `Config`:

- `EAR_BLINK_THR` — lower = easier to count blink (typical 0.18–0.24).
- `MAR_OPEN_THR` — higher = require wider mouth to count as open.
- `POSE_MOVE_THR` — how much nose/eye center must move (in pixels) to count as "not static".
- `TEXTURE_MIN` — minimum texture (Laplacian variance) to avoid flat/printed look.
- `ACTIVE_TIMEOUT_S` — seconds allowed per challenge.
- Scoring weights in `score_components(...)`.

Start conservative, then adapt to your camera & lighting.

---

## 4) Notes & Limitations

- This is a **strong baseline**, not a silver bullet against sophisticated attacks (e.g., high‑quality 4K replay).
- Add **IR depth**, **dot‑pattern**, or a **CNN anti‑spoof model** for higher assurance if needed.
- Landmark indices follow **MediaPipe FaceMesh** (468 pts). They may change in future versions; pin `mediapipe` if needed.

---

## 5) License

MIT. Use at your own risk. Please test thoroughly before production.

---

---

## Changelog

- **v1.0.1**: Fix deque init bug; suppress TensorFlow log noise.


### 6) Pseudo‑Depth (MediaPipe z)
This version adds a **pseudo‑depth** liveness factor using MediaPipe FaceMesh z‑coordinates (no special camera).
We verify:
- **Depth spread** across nose/eyes/cheeks (min range `pdepth_min_spread`).
- **Nose protrusion** vs cheeks (threshold `pdepth_nose_protrusion`, where lower/more negative z ≈ closer).
Tunables live in `Config`. Score weight: `w_pdepth`.


### 7) CLI flags for pseudo‑depth
- Disable pseudo‑depth:  
  `python liveness_app.py --no-pdepth`
- Show live z‑metrics overlay:  
  `python liveness_app.py --pdepth-debug`
- Combine both to compare scores A/B (separate runs).
