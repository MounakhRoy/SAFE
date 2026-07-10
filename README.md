# S.A.F.E. — Secure Attendance with Facial Enforcement

An anti-spoofing facial-recognition attendance system built as an end-semester thesis project
at ISI (Jan–May 2024), under Dr. D. Sampagni Raman. This is a cleaned-up, bug-fixed version of
that thesis prototype, reorganized to be a standalone runnable repo.

Pipeline: webcam frame → Haar-cascade face detection → (optional) CNN liveness/anti-spoof gate
→ KNN recognition against enrolled face crops → per-day CSV attendance log, with a Streamlit
dashboard for browsing logs.

## Repository structure

```
attendance_system/
  add_faces.py                    Enrollment: capture 100 face crops per person
  take_attendance.py               Live attendance loop (no liveness check)
  take_attendance_with_liveness.py Live attendance loop gated by the anti-spoof model
  dashboard.py                     Streamlit dashboard for browsing attendance CSVs
  data/                            Haar cascade XML (+ your own faces_data.pkl/names.pkl, gitignored)
  Attendance/                      Per-day attendance CSVs (gitignored)
  background.png                   Kiosk-style UI frame used by take_attendance*.py

anti_spoofing/
  common.py                        Shared face-crop capture helper
  capture_genuine.py                Capture real-person face crops
  capture_spoof.py                  Capture printed-photo/screen-replay face crops
  train_spoof_model.py              Train + save the genuine-vs-spoof CNN
  detect_spoof_webcam.py            Standalone live demo of the trained model
  data/                              Haar cascade XML

docs/
  PGDSMA_Project_SAFE_Final_Report.pdf
```

## Setup

```
pip install -r requirements.txt
```

Requires a webcam. `pyttsx3` (used for the spoken "attendance taken" confirmation) needs a
platform TTS backend available (works out of the box on Windows/macOS; on Linux install
`espeak` or `espeak-ng`) — if it's missing, the scripts print to the console instead of
crashing. `opencv-python` is pinned below 5.0 in `requirements.txt`: OpenCV 5.0 removed
`cv2.CascadeClassifier` from the top-level module, which would break every Haar-cascade call
in this repo if left unpinned.

## Running it

1. **Enroll people:** `python attendance_system/add_faces.py` (run once per person; prompts for
   a name, captures 100 face crops).
2. **Take attendance:** `python attendance_system/take_attendance.py` — press `o` to mark the
   currently-recognized face present, `q` to quit.
3. **Browse logs:** `streamlit run attendance_system/dashboard.py`

### With liveness/anti-spoof checking

4. **Capture training data:** `python anti_spoofing/capture_genuine.py` (your own face, a few
   sessions with different lighting/angles) and `python anti_spoofing/capture_spoof.py` (hold up
   a printed photo or a phone/screen replay instead).
5. **Train the anti-spoof model:** `python anti_spoofing/train_spoof_model.py` — produces
   `anti_spoofing/anti_spoofing_model.h5`.
6. **Take attendance with the liveness gate:** `python attendance_system/take_attendance_with_liveness.py`
   — same as `take_attendance.py`, but a face has to pass the anti-spoof check before it's matched
   against enrolled faces.

You can also run `python anti_spoofing/detect_spoof_webcam.py` on its own to see the anti-spoof
model's genuine/spoof calls without the attendance logic.

## Data & privacy

Nothing biometric ships in this repo: `.gitignore` excludes `attendance_system/data/*.pkl`
(enrolled face crops), `attendance_system/Attendance/*.csv` (attendance logs), and the
`anti_spoofing/genuine/` `anti_spoofing/spoof/` capture folders. Regenerate all of it locally by
running the capture/enrollment scripts above — don't commit real people's face data.

## What was fixed vs. the original thesis code

The original prototype had the anti-spoof gate never actually wired into the attendance loop
(the integration drafts either imported a module that didn't exist or pointed at a placeholder
model path that was never trained), no rejection of unrecognized faces, a crash if you pressed
`o` before any face had ever been detected, unlimited repeat check-ins for the same person per
day, a Windows-only text-to-speech dependency, and a spoof-detection CNN trained on whole video
frames (including background) rather than cropped faces, using a naive random train/test split
that leaked near-duplicate frames across the split. All of that is fixed here; see git history /
commit message for the itemized list.

## Known limitations (still true after the fixes)

This is still a thesis-scale prototype, not a production system:

- **Recognition** is KNN over raw 50×50 pixel crops, not learned face embeddings — sensitive to
  lighting/pose and doesn't scale past a small enrolled population.
- **Detection** is a Haar cascade — less robust to angle/lighting than a modern deep detector.
- **Storage** is pickle + flat CSV files, unencrypted, on local disk — pickle also means loading
  `faces_data.pkl`/`names.pkl` executes arbitrary code if that file isn't trusted.
- The anti-spoof CNN is a from-scratch 3-conv model trained on a small self-collected dataset;
  it will not generalize the way a model like MiniFASNetV2 trained on CelebA-Spoof would.
- No encryption at rest, no audit-log immutability, no rate limiting beyond the per-person
  per-day cooldown baked into the attendance scripts.

A fuller redesign addressing these (YOLOv5-face detection, ArcFace/InsightFace embeddings,
MiniFASNetV2 liveness, encrypted DB storage, server-side inference) is tracked separately and is
not part of this repo.

## License

Released under the [MIT License](LICENSE). The bundled `docs/` PDF is the original thesis
report, included with the authors' consent.
