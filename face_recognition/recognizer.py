import cv2
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
FACE_MODEL = BASE / "models" / "face_model.yml"
CASCADE = BASE / "models" / "haarcascade_frontalface_default.xml"
LABELS = BASE / "models" / "labels.txt"


def load_labels():
    labels = {}
    if LABELS.exists():
        for line in LABELS.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                labels[int(key)] = value.strip()
    return labels


def create_recognizer():
    if not FACE_MODEL.exists():
        raise FileNotFoundError(f"Face model not found: {FACE_MODEL}")
    if not CASCADE.exists():
        raise FileNotFoundError(f"Haar cascade not found: {CASCADE}")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(FACE_MODEL))
    cascade = cv2.CascadeClassifier(str(CASCADE))
    if cascade.empty():
        raise RuntimeError("Could not load the Haar cascade classifier.")
    return recognizer, cascade, load_labels()


def recognize_image(image, threshold=70):
    """Recognize all visible faces in a BGR image.

    Returns a list of dictionaries containing name, confidence, and face box.
    Lower LBPH distance means a closer match.
    """
    recognizer, cascade, labels = create_recognizer()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    results = []
    for x, y, w, h in faces:
        face = gray[y:y + h, x:x + w]
        label, distance = recognizer.predict(face)
        name = labels.get(label, "Unknown") if distance < threshold else "Unknown"
        confidence = max(0.0, min(100.0, 100.0 - float(distance)))
        results.append({
            "name": name,
            "confidence": confidence,
            "distance": float(distance),
            "box": (int(x), int(y), int(w), int(h)),
        })
    return results
