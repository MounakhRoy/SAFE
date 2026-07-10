"""Live webcam attendance loop: Haar-cascade face detection -> KNN recognition
(trained on data/faces_data.pkl + data/names.pkl) -> per-day CSV log.

Press 'o' to mark attendance for the face currently in frame, 'q' to quit.
"""
import csv
from datetime import datetime
from pathlib import Path

import cv2
import pickle
from sklearn.neighbors import KNeighborsClassifier

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

BASE_DIR = Path(__file__).resolve().parent

VIDEO_SOURCE = 0
FACE_CASCADE_PATH = BASE_DIR / "data" / "haarcascade_frontalface_default.xml"
FACE_SIZE = (50, 50)
DATA_DIR = BASE_DIR / "data"
ATTENDANCE_DIR = BASE_DIR / "Attendance"
BACKGROUND_IMAGE_PATH = BASE_DIR / "background.png"
CSV_COL_NAMES = ["NAME", "DATE", "TIME"]
KNN_NEIGHBORS = 5
# Nearest-neighbor pixel distance beyond which a face is treated as unknown
# rather than assigned to the closest enrolled person. Tuned empirically for
# 50x50 BGR crops; re-tune if FACE_SIZE or lighting conditions change.
UNKNOWN_DISTANCE_THRESHOLD = 4500
# Minimum seconds between two attendance marks for the same person, so a
# held-down/repeated 'o' press can't spam the log while still keeping the
# UI responsive (no blocking time.sleep).
MARK_COOLDOWN_SECONDS = 15


def build_speaker():
    if pyttsx3 is None:
        return None
    try:
        engine = pyttsx3.init()
        for voice in engine.getProperty("voices"):
            if "female" in voice.name.lower():
                engine.setProperty("voice", voice.id)
                break
        return engine
    except Exception as exc:
        # No native TTS backend available (e.g. eSpeak/eSpeak-ng not
        # installed on Linux, or no audio device at all) -- TTS is a
        # convenience, not core to marking attendance, so fall back to
        # printing instead of crashing the whole attendance loop.
        print(f"Text-to-speech unavailable ({exc}); falling back to console output.")
        return None


speaker = build_speaker()


def speak(text):
    if speaker is None:
        print(f"[TTS unavailable] {text}")
        return
    speaker.say(text)
    speaker.runAndWait()


def already_marked_today(attendance_file: Path, name: str) -> bool:
    if not attendance_file.is_file():
        return False
    with open(attendance_file, newline="") as f:
        return any(row and row[0] == name for row in csv.reader(f))


DATA_DIR.mkdir(parents=True, exist_ok=True)
ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)

facedetect = cv2.CascadeClassifier(str(FACE_CASCADE_PATH))

if not (DATA_DIR / "names.pkl").is_file() or not (DATA_DIR / "faces_data.pkl").is_file():
    raise SystemExit(f"No enrolled faces found in {DATA_DIR}. Run add_faces.py first.")

with open(DATA_DIR / "names.pkl", "rb") as name_file:
    labels = pickle.load(name_file)
with open(DATA_DIR / "faces_data.pkl", "rb") as face_file:
    faces = pickle.load(face_file)

print("Shape of Faces matrix --> ", faces.shape)

if len(faces) != len(labels):
    raise ValueError("Inconsistent number of samples between faces and labels")

knn = KNeighborsClassifier(n_neighbors=KNN_NEIGHBORS)
knn.fit(faces, labels)

img_background = cv2.imread(str(BACKGROUND_IMAGE_PATH))

video = cv2.VideoCapture(VIDEO_SOURCE)
last_marked_at = {}

try:
    while True:
        ret, frame = video.read()
        if not ret:
            print("Camera read failed, stopping.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces_detected = facedetect.detectMultiScale(gray, 1.3, 5)

        # Rebuilt every frame so a stale prediction from a previous frame
        # (or no prediction at all) can never be used when 'o' is pressed.
        current_detections = []

        for (x, y, w, h) in faces_detected:
            cropped_img = frame[y:y + h, x:x + w]
            resized_img = cv2.resize(cropped_img, FACE_SIZE).flatten().reshape(1, -1)

            distances, indices = knn.kneighbors(resized_img, n_neighbors=1)
            if distances[0][0] > UNKNOWN_DISTANCE_THRESHOLD:
                name = "Unknown"
            else:
                name = str(knn.predict(resized_img)[0])

            current_detections.append(name)

            box_color = (0, 165, 255) if name == "Unknown" else (50, 50, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
            cv2.rectangle(frame, (x, y - 40), (x + w, y), box_color, -1)
            cv2.putText(frame, name, (x, y - 15), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 1)

        if img_background is not None:
            display_frame = img_background.copy()
            display_frame[162:162 + 480, 55:55 + 640] = frame
        else:
            display_frame = frame
        cv2.imshow("Frame", display_frame)

        key = cv2.waitKey(1)
        if key == ord('o'):
            if not current_detections:
                print("No face detected, nothing to mark.")
            else:
                name = current_detections[0]
                now = datetime.now()
                date = now.strftime("%d-%m-%Y")
                timestamp = now.strftime("%H:%M:%S")
                attendance_file = ATTENDANCE_DIR / f"Attendance_{date}.csv"

                if name == "Unknown":
                    print("Unrecognized face, attendance not marked.")
                elif name in last_marked_at and (now - last_marked_at[name]).total_seconds() < MARK_COOLDOWN_SECONDS:
                    print(f"{name} was just marked, ignoring repeat press.")
                elif already_marked_today(attendance_file, name):
                    print(f"{name} is already marked present today.")
                else:
                    file_exists = attendance_file.is_file()
                    with open(attendance_file, "a", newline="") as csvfile:
                        writer = csv.writer(csvfile)
                        if not file_exists:
                            writer.writerow(CSV_COL_NAMES)
                        writer.writerow([name, date, timestamp])
                    last_marked_at[name] = now
                    speak(f"Attendance taken for {name}")

        if key == ord('q'):
            break

finally:
    video.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass  # no GUI backend available (e.g. a headless environment)
