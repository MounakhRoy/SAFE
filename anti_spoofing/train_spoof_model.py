"""Train the genuine-vs-spoof CNN on face crops captured by capture_genuine.py
/ capture_spoof.py, and save the result to anti_spoofing_model.h5 so
detect_spoof_webcam.py (and attendance_system/take_attendance_with_liveness.py)
can load it.

Consolidates what used to be three near-duplicate scripts
(preprocessing_model_training.py, prepso_2.py, prespo_3.py) into one, and
fixes two real bugs along the way:
  - the model was never written to disk (model.save(...) was missing), so
    nothing downstream could ever load a trained model;
  - the train/test split was a random per-frame split, which puts
    near-identical adjacent frames from the same sitting on both sides of
    the split and inflates validation accuracy. This version splits by
    capture session (see common.next_session_id) instead.
"""
import re
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from tensorflow.keras.callbacks import Callback
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

BASE_DIR = Path(__file__).resolve().parent
IMAGE_SIZE = (128, 128)
MODEL_PATH = BASE_DIR / "anti_spoofing_model.h5"
PLOTS_DIR = BASE_DIR / "training_plots"

SESSION_PATTERN = re.compile(r"^(genuine|spoof)_session(\d+)_\d+\.jpg$")


def load_data(data_dir: Path):
    images, labels, groups = [], [], []
    for label, subdir in enumerate(["genuine", "spoof"]):
        subdir_path = data_dir / subdir
        if not subdir_path.is_dir():
            continue
        for img_path in subdir_path.glob("*.jpg"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.resize(img, IMAGE_SIZE)
            images.append(img)
            labels.append(label)

            match = SESSION_PATTERN.match(img_path.name)
            # Group id combines class + session so a "genuine session 1" and
            # a "spoof session 1" are never treated as the same group.
            groups.append(f"{match.group(1)}_{match.group(2)}" if match else img_path.name)
    return np.array(images), np.array(labels), np.array(groups)


def build_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", input_shape=(*IMAGE_SIZE, 3)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(2, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


class PrintValAccuracyCallback(Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"Epoch {epoch + 1}, Validation Accuracy: {logs['val_accuracy']:.4f}")


def save_history_plots(history):
    import matplotlib
    matplotlib.use("Agg")  # headless-safe: never blocks on plt.show()
    import matplotlib.pyplot as plt

    PLOTS_DIR.mkdir(exist_ok=True)

    plt.figure()
    plt.plot(history.history["accuracy"])
    plt.plot(history.history["val_accuracy"])
    plt.title("Model accuracy")
    plt.ylabel("Accuracy")
    plt.xlabel("Epoch")
    plt.legend(["Train", "Validation"], loc="upper left")
    plt.savefig(PLOTS_DIR / "accuracy.png")
    plt.close()

    plt.figure()
    plt.plot(history.history["loss"])
    plt.plot(history.history["val_loss"])
    plt.title("Model loss")
    plt.ylabel("Loss")
    plt.xlabel("Epoch")
    plt.legend(["Train", "Validation"], loc="upper left")
    plt.savefig(PLOTS_DIR / "loss.png")
    plt.close()

    print(f"Saved training plots to {PLOTS_DIR}/")


def main():
    images, labels, groups = load_data(BASE_DIR)
    if len(images) == 0:
        raise SystemExit(
            f"No training images found under {BASE_DIR}/genuine or {BASE_DIR}/spoof. "
            "Run capture_genuine.py and capture_spoof.py first."
        )

    images = images / 255.0

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(images, labels, groups))
    X_train, X_test = images[train_idx], images[test_idx]
    y_train = to_categorical(labels[train_idx], 2)
    y_test = to_categorical(labels[test_idx], 2)

    model = build_model()
    model.summary()

    history = model.fit(
        X_train, y_train,
        epochs=10,
        validation_data=(X_test, y_test),
        callbacks=[PrintValAccuracyCallback()],
    )

    save_history_plots(history)

    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Loss: {loss}")
    print(f"Test Accuracy: {accuracy}")

    model.save(MODEL_PATH)
    print(f"Saved trained model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
