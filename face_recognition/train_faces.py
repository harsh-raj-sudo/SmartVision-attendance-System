import cv2
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATASET = BASE / "dataset"
MODEL = BASE / "models" / "face_model.yml"
MAP = BASE / "models" / "labels.txt"

recognizer = cv2.face.LBPHFaceRecognizer_create() 
faces, labels, label_map = [], [], {}
label_id = 0

for person_dir in sorted(DATASET.iterdir()):
    if not person_dir.is_dir():
        continue

    label_map[label_id] = person_dir.name
    for img_path in person_dir.glob("*.jpg"):
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            faces.append(img)
            labels.append(label_id)
    label_id += 1

if not faces:
    raise SystemExit("No training images found. Run collect_faces.py first.")

recognizer.train(faces, np.array(labels))
recognizer.save(str(MODEL))
MAP.write_text("\n".join(f"{k}={v}" for k,v in label_map.items()), encoding="utf-8")
print("Training complete.")
print(label_map)
