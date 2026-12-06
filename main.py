import time
from pathlib import Path
import cv2
from detection.yolo_detector import PersonDetector
from attendance.database import init_db, mark_attendance
from face_recognition.recognizer import create_recognizer


BASE = Path(__file__).resolve().parent

FACE_MODEL = BASE / "models" / "face_model.yml"
CASCADE = BASE / "models" / "haarcascade_frontalface_default.xml"
YOLO_MODEL = BASE / "models" / "yolo11n.pt"

LBPH_THRESHOLD = 70
CAMERA_INDEX = 0
GREETING_COOLDOWN = 8

last_greeting = {}
last_unknown_saved = {}


def load_labels():
    labels_path = BASE / "models" / "labels.txt"
    labels = {}

    if not labels_path.exists():
        return labels

    for line in labels_path.read_text(
        encoding="utf-8"
    ).splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            labels[int(key.strip())] = value.strip()

    return labels


def save_unknown_face(face_image, track_id):
    """Save an occasional unknown-face snapshot."""

    unknown_dir = BASE / "captured" / "unknown"
    unknown_dir.mkdir(parents=True, exist_ok=True)

    key = track_id if track_id is not None else "untracked"
    now = time.time()

    if now - last_unknown_saved.get(key, 0) < 10:
        return

    filename = (
        f"unknown_{int(now)}_{key}.jpg"
    )

    output_path = unknown_dir / filename

    if cv2.imwrite(str(output_path), face_image):
        last_unknown_saved[key] = now


def main():
    # Validate required model files.
    for path in (FACE_MODEL, CASCADE, YOLO_MODEL):
        if not path.exists():
            raise SystemExit(
                f"Required file not found: {path}"
            )

    # Initialize face recognition and attendance.
    recognizer, cascade, labels = create_recognizer()
    init_db()

    # Initialize the YOLO detector.
    detector = PersonDetector(str(YOLO_MODEL))

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise SystemExit(
            "Camera could not be opened. Check CAMERA_INDEX."
        )

    print("SmartVision started.")
    print("Press Q or ESC to stop.")

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                print("Could not read a camera frame.")
                break

            detections = detector.detect(frame)

            cv2.putText(
                frame,
                f"People detected: {len(detections)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

            for person in detections:
                x1 = max(0, person["x1"])
                y1 = max(0, person["y1"])
                x2 = min(frame.shape[1], person["x2"])
                y2 = min(frame.shape[0], person["y2"])

                track_id = person["track_id"]
                person_conf = person["confidence"]

                roi = frame[y1:y2, x1:x2]

                if roi.size == 0:
                    continue

                gray_roi = cv2.cvtColor(
                    roi, cv2.COLOR_BGR2GRAY
                )

                faces = cascade.detectMultiScale(
                    gray_roi,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(35, 35),
                )

                # Process all detected faces, not just faces[:1].
                for fx, fy, fw, fh in faces:
                    face = gray_roi[
                        fy:fy + fh,
                        fx:fx + fw
                    ]

                    if face.size == 0:
                        continue

                    label, distance = recognizer.predict(face)

                    name = (
                        labels.get(label, "Unknown")
                        if distance < LBPH_THRESHOLD
                        else "Unknown"
                    )

                    # This is a heuristic score, not a calibrated
                    # probability of identity.
                    score = max(
                        0.0,
                        min(100.0, 100.0 - float(distance))
                    )

                    # Convert coordinates from the person crop
                    # back to the original camera frame.
                    fx1 = x1 + fx
                    fy1 = y1 + fy
                    fx2 = fx1 + fw
                    fy2 = fy1 + fh

                    if name != "Unknown":
                        mark_attendance(name, score)

                        # Avoid repeated greetings for the same
                        # tracked person during the cooldown.
                        key = (
                            track_id
                            if track_id is not None
                            else name
                        )

                        now = time.time()

                        if (
                            name.strip().lower() == "harsh raj"
                            and now - last_greeting.get(key, 0)
                            >= GREETING_COOLDOWN
                        ):
                            print("Hi Harsh Raj!")
                            last_greeting[key] = now

                    else:
                        save_unknown_face(face, track_id)

                    cv2.rectangle(
                        frame,
                        (fx1, fy1),
                        (fx2, fy2),
                        (255, 180, 0),
                        2,
                    )

                    cv2.putText(
                        frame,
                        f"{name} | Score: {score:.0f}",
                        (fx1, max(20, fy1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0) if name != "Unknown"
                        else (0, 0, 255),
                        2,
                    )

                # Draw the outer person bounding box.
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2,
                )

                id_text = (
                    f"ID: {track_id}"
                    if track_id is not None
                    else "ID: --"
                )

                cv2.putText(
                    frame,
                    id_text,
                    (x1, min(frame.shape[0] - 5, y2 + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2,
                )

            cv2.imshow("SmartVision AI", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("SmartVision stopped.")


if __name__ == "__main__":
    main()
