"""Webcam enrollment: capture face crops for one person and append them to
data/faces_data.pkl / data/names.pkl for later KNN recognition in
take_attendance.py.
"""
import cv2
import pickle
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

VIDEO_SOURCE = 0
FACE_CASCADE_PATH = BASE_DIR / "data" / "haarcascade_frontalface_default.xml"
FACE_SIZE = (50, 50)
MAX_SAMPLES = 100
SAMPLE_INTERVAL = 10
DATA_DIR = BASE_DIR / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)

video = cv2.VideoCapture(VIDEO_SOURCE)
facedetect = cv2.CascadeClassifier(str(FACE_CASCADE_PATH))

faces_data = []
frame_count = 0

name = input("Enter Your Name: ")

try:
    while True:
        ret, frame = video.read()
        if not ret:
            print("Camera read failed, stopping capture.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = facedetect.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            crop_img = frame[y:y + h, x:x + w]
            resized_img = cv2.resize(crop_img, FACE_SIZE)
            if len(faces_data) < MAX_SAMPLES and frame_count % SAMPLE_INTERVAL == 0:
                faces_data.append(resized_img)
            cv2.putText(frame, str(len(faces_data)), (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (50, 50, 255), 1)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 50, 255), 1)

        # Incremented once per frame (not per detected face) so the "every
        # SAMPLE_INTERVAL-th frame" sampling rate is independent of how many
        # faces are in view.
        frame_count += 1

        cv2.imshow("Frame", frame)

        key = cv2.waitKey(1)
        if key == ord('q') or len(faces_data) == MAX_SAMPLES:
            break
finally:
    video.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass  # no GUI backend available (e.g. a headless environment)

num_captured = len(faces_data)
if num_captured == 0:
    print("No samples captured, nothing saved.")
    raise SystemExit(0)

faces_data = np.asarray(faces_data)
faces_data = faces_data.reshape(num_captured, -1)

names_file = DATA_DIR / "names.pkl"
faces_file = DATA_DIR / "faces_data.pkl"

if names_file.exists():
    with open(names_file, "rb") as f:
        names = pickle.load(f)
else:
    names = []

# Extend by the number of samples actually captured, not MAX_SAMPLES, so
# names.pkl and faces_data.pkl never desync when a capture is cut short.
names.extend([name] * num_captured)

with open(names_file, "wb") as f:
    pickle.dump(names, f)

if faces_file.exists():
    with open(faces_file, "rb") as f:
        faces = pickle.load(f)
    faces = np.append(faces, faces_data, axis=0)
else:
    faces = faces_data

with open(faces_file, "wb") as f:
    pickle.dump(faces, f)

print(f"Saved {num_captured} samples for '{name}'. Total dataset size: {len(faces)}.")
