"""Shared helpers for the anti-spoofing capture/train/detect scripts."""
import re
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parent
FACE_CASCADE_PATH = BASE_DIR / "data" / "haarcascade_frontalface_default.xml"


def create_directories(base_dir: Path):
    genuine_dir = base_dir / "genuine"
    spoof_dir = base_dir / "spoof"
    genuine_dir.mkdir(parents=True, exist_ok=True)
    spoof_dir.mkdir(parents=True, exist_ok=True)
    return genuine_dir, spoof_dir


def next_session_id(save_dir: Path, label: str) -> int:
    """Each capture run gets its own session id embedded in filenames
    (label_sessionN_i.jpg), so train_spoof_model.py can split train/test by
    session instead of by individual frame: adjacent frames from the same
    sitting are near-duplicates, so a naive random per-frame split leaks
    near-identical images across the split and inflates validation accuracy.
    """
    pattern = re.compile(rf"^{re.escape(label)}_session(\d+)_\d+\.jpg$")
    existing = [
        int(m.group(1))
        for f in save_dir.glob(f"{label}_session*_*.jpg")
        if (m := pattern.match(f.name))
    ]
    return max(existing, default=0) + 1


def capture_face_crops(label: str, save_dir: Path, num_images: int = 100, capture_every_n_frames: int = 5):
    """Show a live preview and save cropped-face images (not whole frames)
    for either the genuine or spoof dataset. Press 'q' to stop early.
    """
    facedetect = cv2.CascadeClassifier(str(FACE_CASCADE_PATH))
    session_id = next_session_id(save_dir, label)
    cap = cv2.VideoCapture(0)
    count = 0
    frame_count = 0

    try:
        while count < num_images:
            ret, frame = cap.read()
            if not ret:
                print("Camera read failed, stopping capture.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = facedetect.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                if frame_count % capture_every_n_frames == 0 and count < num_images:
                    crop = frame[y:y + h, x:x + w]
                    image_path = save_dir / f"{label}_session{session_id}_{count}.jpg"
                    cv2.imwrite(str(image_path), crop)
                    count += 1
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            frame_count += 1
            cv2.putText(frame, f"Captured {count}/{num_images}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(f"Capturing {label} (session {session_id}) - press q to stop", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass  # no GUI backend available (e.g. a headless environment)

    print(f"Captured {count}/{num_images} '{label}' face crops into {save_dir} (session {session_id}).")
