"""Real-time genuine-vs-spoof demo using the model trained by
train_spoof_model.py. Crops each detected face with the Haar cascade before
classifying it (the model was trained on face crops, not whole frames) and
shows a live annotated preview. Press 'q' to quit.

Consolidates and fixes what used to be three separate scripts:
  - real_time_detect.py referenced a `model` variable that was never loaded
    (NameError on the first frame);
  - prepso_2.py classified face crops correctly but wrote every frame to
    disk instead of showing a live preview;
  - prespo_3.py / prepso_2 copy.py classified the whole frame instead of a
    face crop, so the model partly learned background/bezel artifacts.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Make `common` importable both when this file is run directly (python
# detect_spoof_webcam.py) and when it's imported from elsewhere (e.g.
# attendance_system/take_attendance_with_liveness.py), where this
# directory would otherwise not be on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FACE_CASCADE_PATH  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "anti_spoofing_model.h5"
IMAGE_SIZE = (128, 128)


def predict_spoof(model, face_crop):
    resized = cv2.resize(face_crop, IMAGE_SIZE)
    normalized = resized / 255.0
    batch = np.expand_dims(normalized, axis=0)
    prediction = model.predict(batch, verbose=0)[0]
    label = int(np.argmax(prediction))
    confidence = float(prediction[label]) * 100
    return label, confidence


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit(f"No trained model at {MODEL_PATH}. Run train_spoof_model.py first.")

    model = load_model(MODEL_PATH)
    facedetect = cv2.CascadeClassifier(str(FACE_CASCADE_PATH))
    video = cv2.VideoCapture(0)

    try:
        while True:
            ret, frame = video.read()
            if not ret:
                print("Camera read failed, stopping.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = facedetect.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                crop = frame[y:y + h, x:x + w]
                label, confidence = predict_spoof(model, crop)
                label_text = f"Genuine: {confidence:.1f}%" if label == 0 else f"Spoof: {confidence:.1f}%"
                color = (0, 255, 0) if label == 0 else (0, 0, 255)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            cv2.imshow("Anti-Spoofing", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        video.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass  # no GUI backend available (e.g. a headless environment)


if __name__ == "__main__":
    main()
